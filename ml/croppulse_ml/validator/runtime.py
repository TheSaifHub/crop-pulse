"""The input validator used by the server, and by its own evaluation (same code path).

Stages, in order; the first failure decides the state and no disease score is computed:

1. quality    - sharpness, contrast and brightness of the 224 px view the models see
2. leaf       - is there a plant leaf at all?
3. crop       - is it a tomato leaf?
4. domain     - does it resemble the photos the disease model was trained on?
5. uncertainty - if the evidence is not strong enough either way: unable to verify

Everything is learned or tuned from data (see ``validator.train``); no image,
filename or hash is special-cased.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision.models import mobilenet_v3_small

from ..transforms import TransformSpec, _normalize, model_view
from .data import ROLES

FORMAT_VERSION = 1
FILE_NAME = "input_validator.pt"
KNN_K = 5
STATES = ("supported", "unsupported_crop", "invalid_image", "poor_quality", "unable_to_verify")
TOMATO = [i for i, r in enumerate(ROLES) if r.startswith("tomato")]
SUPPORTED, OTHER_LEAF, NOT_LEAF = (ROLES.index(r) for r in ("tomato_supported", "other_leaf", "not_leaf"))


class IncompatibleValidator(RuntimeError):
    pass


# ------------------------------------------------------------------ measurements
def quality_measures(view: Image.Image) -> dict[str, float]:
    g = np.asarray(view.convert("L"), dtype=np.float32)
    lap = -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return {"sharpness": float(lap.var()), "contrast": float(g.std()), "brightness": float(g.mean())}


def quality_problems(q: dict[str, float], limits: dict[str, float]) -> list[str]:
    out = []
    if q["brightness"] < limits["brightness_min"]:
        out.append("The photo is too dark.")
    elif q["brightness"] > limits["brightness_max"]:
        out.append("The photo is overexposed.")
    if q["contrast"] < limits["contrast_min"]:
        out.append("The photo has too little contrast to show leaf detail.")
    if q["sharpness"] < limits["sharpness_min"]:
        out.append("The photo is blurred or out of focus.")
    return out


def new_backbone() -> nn.Module:
    m = mobilenet_v3_small(weights=None)
    return nn.Sequential(m.features, m.avgpool, nn.Flatten(1)).eval()


def head_probs(f: np.ndarray, head: dict[str, np.ndarray]) -> np.ndarray:
    z = ((f - head["mean"]) / head["scale"]) @ head["weights"].T + head["bias"]
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def unit(f: np.ndarray) -> np.ndarray:
    return f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-12)


def knn_distance(f: np.ndarray, reference: np.ndarray, k: int = KNN_K) -> np.ndarray:
    """Mean cosine distance to the k nearest supported training photos (reference rows are unit length)."""
    sims = unit(f) @ reference.T
    k = min(k, reference.shape[0])
    return 1.0 - np.partition(sims, -k, axis=1)[:, -k:].mean(axis=1)


def mahalanobis_distance(f: np.ndarray, means: np.ndarray, precision: np.ndarray) -> np.ndarray:
    """Distance to the closest supported-class mean under a shared shrunk covariance."""
    u = unit(f)
    d = np.stack([np.einsum("ij,jk,ik->i", u - m, precision, u - m) for m in means])
    return np.sqrt(np.maximum(d.min(axis=0), 0))


# ------------------------------------------------------------------ decision
@dataclass
class ValidationResult:
    state: str
    stage: str  # the stage that decided
    reasons: list[str]
    measurements: dict = field(default_factory=dict)
    ms: float = 0.0
    version: str = ""

    @property
    def accepted(self) -> bool:
        return self.state == "supported"


def decide(probs: np.ndarray, distance: float, problems: list[str], t: dict) -> tuple[str, str, list[str]]:
    if problems:
        return "poor_quality", "quality", problems
    if probs[NOT_LEAF] >= t["not_leaf"]:
        return "invalid_image", "leaf", ["No plant leaf could be identified in the photo."]
    if probs[OTHER_LEAF] >= t["other_leaf"]:
        return "unsupported_crop", "crop", ["The leaf appears to belong to a crop other than tomato."]
    if probs[SUPPORTED] >= t["supported"] and distance <= t["distance"]:
        return "supported", "complete", []
    tomato = float(probs[TOMATO].sum())
    if distance > t["distance"]:
        why = "The photo does not resemble the plain-background tomato leaf photos the disease model was validated on."
        return "unable_to_verify", "domain", (["This may be a tomato leaf."] if tomato >= 0.5 else []) + [why]
    if tomato >= 0.5:
        return "unable_to_verify", "domain", ["This may be a tomato leaf, but its appearance does not match the four supported "
                                              "conditions closely enough. It could show another disease."]
    return "unable_to_verify", "uncertainty", ["The evidence for a tomato leaf is not strong enough."]


class InputValidator:
    """Thread-safe; loaded once per process from one local file. CPU only, no network."""

    def __init__(self, payload: dict):
        self.meta = payload["meta"]
        self.thresholds = payload["thresholds"]
        self.quality = payload["quality_limits"]
        self.method = payload["distance_method"]
        self.head = {k: payload["head"][k].numpy().astype(np.float64) for k in ("weights", "bias", "mean", "scale")}
        self.reference = payload["reference"].numpy().astype(np.float64)
        self.maha = {k: v.numpy().astype(np.float64) for k, v in payload["mahalanobis"].items()}
        self.backbone = new_backbone()
        self.backbone.load_state_dict(payload["backbone"], strict=True)
        self._norm = _normalize(TransformSpec())
        self._lock = threading.Lock()

    @property
    def version(self) -> str:
        return self.meta["version"]

    @classmethod
    def load(cls, path: Path) -> "InputValidator":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Input validator not found: {path}")
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
            if payload["format_version"] != FORMAT_VERSION or tuple(payload["roles"]) != ROLES:
                raise ValueError("format or class order differs from this code")
            return cls(payload)
        except Exception as exc:  # noqa: BLE001
            raise IncompatibleValidator(f"{path.name}: {exc}") from exc

    def embed(self, view: Image.Image) -> np.ndarray:
        with self._lock, torch.inference_mode():
            return self.backbone(self._norm(view).unsqueeze(0)).numpy().astype(np.float64)

    def distance(self, f: np.ndarray) -> np.ndarray:
        if self.method == "mahalanobis":
            return mahalanobis_distance(f, self.maha["means"], self.maha["precision"])
        return knn_distance(f, self.reference)

    def validate(self, img: Image.Image) -> ValidationResult:
        """``img`` must already be EXIF-corrected RGB, exactly what the disease model would receive."""
        t0 = time.perf_counter()
        view = model_view(img)
        q = quality_measures(view)
        problems = quality_problems(q, self.quality)
        meas: dict = {"quality": {k: round(v, 2) for k, v in q.items()}}
        if problems:
            state, stage, reasons = "poor_quality", "quality", problems
        else:
            f = self.embed(view)
            p = head_probs(f, self.head)[0]
            d = float(self.distance(f)[0])
            state, stage, reasons = decide(p, d, problems, self.thresholds)
            meas.update(leaf=round(float(1 - p[NOT_LEAF]), 4), tomato=round(float(p[TOMATO].sum()), 4),
                        supported=round(float(p[SUPPORTED]), 4), distance=round(d, 4),
                        distance_limit=round(float(self.thresholds["distance"]), 4), distance_method=self.method)
        return ValidationResult(state, stage, reasons, meas, (time.perf_counter() - t0) * 1000, self.version)


def save_validator(path: Path, *, backbone: nn.Module, head: dict, reference: np.ndarray, mahalanobis: dict, distance_method: str,
                   thresholds: dict, quality_limits: dict, meta: dict) -> None:
    def t(a):
        return torch.tensor(np.asarray(a), dtype=torch.float32)

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"format_version": FORMAT_VERSION, "roles": list(ROLES), "backbone": backbone.state_dict(),
                "head": {k: t(v) for k, v in head.items()}, "reference": t(reference),
                "mahalanobis": {k: t(v) for k, v in mahalanobis.items()}, "distance_method": distance_method,
                "thresholds": {k: float(v) for k, v in thresholds.items()},
                "quality_limits": {k: float(v) for k, v in quality_limits.items()}, "meta": meta}, tmp)
    tmp.replace(path)
