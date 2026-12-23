"""Tiny synthetic artifacts for fixture-based tests (no real training, no data)."""
from __future__ import annotations

import io
import json
from pathlib import Path

import torch
from PIL import Image

from croppulse_ml.checkpoint import save_checkpoint
from croppulse_ml.labels import SOURCE_LABELS
from croppulse_ml.models import build_model
from croppulse_ml.transforms import TransformSpec


def make_model_artifacts(artifacts: Path, arch: str = "simple_cnn", threshold: float = 0.3) -> Path:
    torch.manual_seed(0)
    model = build_model(arch)
    models_dir = artifacts / "models"
    meta = {
        "run_id": "fixture-run-0001",
        "architecture": arch,
        "profile": "quick",
        "seed": 42,
        "dataset_fingerprint": "fixture",
        "transform": TransformSpec().to_dict(),
        "validation": {"macro_f1": 0.5, "accuracy": 0.5},
        "review": {"threshold": threshold, "rule": "fixture rule"},
        "counts": {"train": 0, "val": 0},
        "parameters": 1,
    }
    save_checkpoint(models_dir / f"{arch}.pt", model, meta)
    (models_dir / "selected.json").write_text(json.dumps({"architecture": arch, "checkpoint": f"{arch}.pt",
                                                          "run_id": "fixture-run-0001"}), encoding="utf-8")
    make_validator(models_dir)
    return models_dir


def leafish_image(size=(256, 256), color=(60, 140, 60), spot=(120, 90, 30)) -> Image.Image:
    img = Image.new("RGB", size, (235, 235, 230))
    from PIL import ImageDraw

    d = ImageDraw.Draw(img)
    w, h = size
    d.ellipse([w * 0.15, h * 0.2, w * 0.85, h * 0.8], fill=color)
    d.ellipse([w * 0.45, h * 0.4, w * 0.6, h * 0.55], fill=spot)
    return img


def jpeg_bytes(img: Image.Image, **kw) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=92, **kw)
    return buf.getvalue()


def png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def make_tray(artifacts: Path) -> list[dict]:
    tray_dir = artifacts / "demo_tray"
    tray_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for i, src in enumerate(SOURCE_LABELS[:2]):
        sid = f"tray-fixture{i:02d}"
        (tray_dir / f"{sid}.jpg").write_bytes(jpeg_bytes(leafish_image(color=(60 + 40 * i, 140, 60))))
        entries.append({"sample_id": sid, "file": f"{sid}.jpg", "source_label": src, "display_label": src,
                        "leaf_group": f"g{i}", "manifest_sample_id": f"pv-{i}", "sha256": "x"})
    (tray_dir / "tray.json").write_text(json.dumps(entries), encoding="utf-8")
    return entries


def make_validator(models_dir: Path, role: str = "tomato_supported", *, distance: float = 1e9, brightness_min: float = 0.0,
                   version: str = "fixture-validator") -> Path:
    """A validator that assigns every photo to ``role`` (untrained backbone, constant classifier)."""
    import numpy as np

    from croppulse_ml.validator.data import ROLES
    from croppulse_ml.validator.runtime import FILE_NAME, new_backbone, save_validator

    torch.manual_seed(0)
    bias = np.zeros(len(ROLES))
    bias[ROLES.index(role)] = 10.0
    reference = np.eye(8, 576)
    path = models_dir / FILE_NAME
    save_validator(path, backbone=new_backbone(), reference=reference, distance_method="knn",
                   head={"weights": np.zeros((len(ROLES), 576)), "bias": bias, "mean": np.zeros(576), "scale": np.ones(576)},
                   mahalanobis={"means": reference[:4], "precision": np.eye(576)},
                   thresholds={"supported": 0.5, "distance": distance, "other_leaf": 0.5, "not_leaf": 0.5},
                   quality_limits={"sharpness_min": 0, "contrast_min": 0, "brightness_min": brightness_min, "brightness_max": 256},
                   meta={"version": version, "method": "fixture", "created_at": "", "profile": "quick"})
    return path
