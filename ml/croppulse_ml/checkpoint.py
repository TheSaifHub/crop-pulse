"""Checkpoint format and the single loader used by evaluation and serving.

A checkpoint is a plain ``dict`` saved with ``torch.save`` and loaded with
``weights_only=True`` (no arbitrary pickled code). Loading fails clearly when the
format, architecture, label order or transform settings are incompatible.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from .labels import SOURCE_LABELS, check_label_order
from .models import ARCHITECTURES, GRADCAM_LAYERS, build_model
from .transforms import TransformSpec

FORMAT_VERSION = 1


class IncompatibleCheckpoint(RuntimeError):
    pass


@dataclass
class LoadedModel:
    model: nn.Module
    meta: dict
    spec: TransformSpec
    path: Path

    @property
    def architecture(self) -> str:
        return self.meta["architecture"]

    @property
    def run_id(self) -> str:
        return self.meta["run_id"]

    @property
    def version(self) -> str:
        return f"{self.meta['architecture']}/{self.meta['profile']}/{self.meta['run_id']}"

    @property
    def review_threshold(self) -> float:
        return float(self.meta["review"]["threshold"])


def save_checkpoint(path: Path, model: nn.Module, meta: dict) -> None:
    required = {"run_id", "architecture", "profile", "seed", "dataset_fingerprint", "transform", "validation", "review"}
    missing = required - set(meta)
    if missing:
        raise ValueError(f"checkpoint metadata missing {sorted(missing)}")
    payload = {
        "format_version": FORMAT_VERSION,
        "labels": list(SOURCE_LABELS),
        "gradcam_layer": GRADCAM_LAYERS[meta["architecture"]],
        "torch_version": str(torch.__version__),
        **meta,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
    # Human-readable sidecar (no weights) for reports and the UI.
    sidecar = {k: v for k, v in payload.items() if k != "state_dict"}
    path.with_suffix(".json").write_text(json.dumps(sidecar, indent=2, default=str), encoding="utf-8")


def load_checkpoint(path: Path) -> LoadedModel:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001
        raise IncompatibleCheckpoint(f"Could not read checkpoint {path.name}: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("format_version") != FORMAT_VERSION:
        raise IncompatibleCheckpoint(
            f"{path.name}: unsupported checkpoint format {payload.get('format_version') if isinstance(payload, dict) else type(payload)}"
        )
    arch = payload.get("architecture")
    if arch not in ARCHITECTURES:
        raise IncompatibleCheckpoint(f"{path.name}: unknown architecture {arch!r}")
    try:
        check_label_order(payload["labels"])
    except ValueError as exc:
        raise IncompatibleCheckpoint(str(exc)) from exc
    spec = TransformSpec.from_dict(payload["transform"])
    if spec != TransformSpec():
        raise IncompatibleCheckpoint(f"{path.name}: transform settings differ from this code ({payload['transform']})")
    model = build_model(arch, pretrained=False)
    try:
        model.load_state_dict(payload["state_dict"], strict=True)
    except RuntimeError as exc:
        raise IncompatibleCheckpoint(f"{path.name}: weights do not match architecture {arch}: {exc}") from exc
    model.eval()
    meta = {k: v for k, v in payload.items() if k != "state_dict"}
    return LoadedModel(model=model, meta=meta, spec=spec, path=path)
