"""Demonstration tray: held-out leaves reserved before training.

The browser only ever sees opaque sample IDs. Reference labels stay on the server
until the presenter asks to reveal them for a specific scan.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=4)
def _load(tray_dir: str, mtime: float) -> list[dict]:
    return json.loads((Path(tray_dir) / "tray.json").read_text(encoding="utf-8"))


def entries(tray_dir: Path) -> list[dict]:
    path = tray_dir / "tray.json"
    if not path.exists():
        return []
    return sorted(_load(str(tray_dir), path.stat().st_mtime), key=lambda e: e["sample_id"])


def get(tray_dir: Path, sample_id: str) -> dict | None:
    return next((e for e in entries(tray_dir) if e["sample_id"] == sample_id), None)
