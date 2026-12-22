"""Artifact locations. Quick and full profiles never share files."""
from __future__ import annotations

import os
from pathlib import Path


def repo_root() -> Path:
    return Path(os.environ.get("CROPPULSE_ROOT", Path(__file__).resolve().parents[2])).resolve()


def image_cache() -> Path:
    return Path(os.environ.get("CROPPULSE_IMAGE_CACHE", repo_root() / "data" / "raw" / "plantvillage" / "images"))


class ProfilePaths:
    def __init__(self, profile: str, base: Path | None = None):
        if profile not in ("quick", "full"):
            raise ValueError(profile)
        self.profile = profile
        self.base = Path(base) if base else Path(os.environ.get("CROPPULSE_ARTIFACTS", repo_root() / "artifacts" / profile))

    @property
    def data_dir(self) -> Path:
        return self.base / "data"

    @property
    def manifest(self) -> Path:
        return self.data_dir / "manifest.csv"

    @property
    def data_report(self) -> Path:
        return self.data_dir / "data_report.json"

    @property
    def tray_dir(self) -> Path:
        return self.base / "demo_tray"

    @property
    def models_dir(self) -> Path:
        return self.base / "models"

    @property
    def features_dir(self) -> Path:
        return self.base / "features"

    @property
    def eval_dir(self) -> Path:
        return self.base / "eval"

    def checkpoint(self, arch: str) -> Path:
        return self.models_dir / f"{arch}.pt"

    @property
    def selected(self) -> Path:
        return self.models_dir / "selected.json"
