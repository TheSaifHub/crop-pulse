"""Model evaluation results, read from machine-readable files (never hard-coded)."""
from __future__ import annotations

import csv
import json
from functools import lru_cache
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse

from croppulse_ml.paths import image_cache

from ..deps import get_state
from ..state import AppState

router = APIRouter(tags=["evaluation"])


def _eval_dir(state: AppState) -> Path:
    return state.settings.artifacts_dir / "eval"


@router.get("/evaluation")
def evaluation(state: AppState = Depends(get_state)) -> dict:
    p = _eval_dir(state) / "results.json"
    profile = state.settings.profile
    if not p.exists():
        return {"status": "missing", "profile": profile,
                "command": f".\\prepare.ps1 -Profile {profile}",
                "alt_command": f".venv\\Scripts\\python -m croppulse_ml.evaluate --profile {profile}"}
    out = {"status": "ready", **json.loads(p.read_text(encoding="utf-8"))}
    r = _eval_dir(state) / "research.json"
    if r.exists():
        research = json.loads(r.read_text(encoding="utf-8"))
        research.get("attention", {}).pop("per_image", None)  # large; not needed by the UI
        out["research"] = research
    v = state.settings.artifacts_dir / "validator" / "results.json"
    if v.exists():
        out["validator"] = json.loads(v.read_text(encoding="utf-8"))
    for arch in out.get("models", {}):
        h = state.settings.artifacts_dir / "models" / f"{arch}_history.json"
        if h.exists():
            out["models"][arch]["history"] = json.loads(h.read_text(encoding="utf-8"))
    return out


@lru_cache(maxsize=4)
def _manifest(path: str, mtime: float) -> dict[str, str]:
    with open(path, encoding="utf-8") as fh:
        return {r["sample_id"]: r["relpath"] for r in csv.DictReader(fh) if r["split"] in ("pilot_test", "official_test")}


def _eval_images(state: AppState) -> dict[str, str]:
    p = state.settings.artifacts_dir / "data" / "manifest.csv"
    return _manifest(str(p), p.stat().st_mtime) if p.exists() else {}


@router.get("/evaluation/examples")
def examples(arch: str, reference: str, predicted: str, split: str | None = None, limit: int = 24,
             state: AppState = Depends(get_state)) -> dict:
    res = evaluation(state)
    if res["status"] != "ready" or arch not in res["models"]:
        raise HTTPException(404, "No evaluation results for this model")
    split = split or res["primary_split"]
    f = _eval_dir(state) / f"predictions_{arch}_{split}.jsonl"
    if not f.exists():
        raise HTTPException(404, "Prediction file missing")
    rows = [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]
    hits = [r for r in rows if r["reference"] == reference and r["predicted"] == predicted]
    hits.sort(key=lambda r: r["top_score"], reverse=reference != predicted)
    return {
        "total": len(hits),
        "examples": [{**{k: r[k] for k in ("sample_id", "reference", "predicted", "top_score", "accepted", "probs")},
                      "image_url": f"/api/evaluation/images/{r['sample_id']}"} for r in hits[:max(1, min(limit, 60))]],
    }


@router.get("/evaluation/images/{sample_id}")
def eval_image(sample_id: str, state: AppState = Depends(get_state)):
    rel = _eval_images(state).get(sample_id)
    if not rel:
        raise HTTPException(404, "Unknown evaluation image")
    path = image_cache() / rel
    if not path.exists():
        raise HTTPException(404, "Image not in local cache")
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "max-age=86400"})


FIGURES = {"attention-masks.png", "attention-mask-check.png", "risk-coverage.png", "reliability.png", "robustness.png"}


@router.get("/evaluation/figures/{name}")
def figure(name: str, state: AppState = Depends(get_state)):
    if name not in FIGURES:
        raise HTTPException(404, "Unknown figure")
    p = state.settings.root / "docs" / "figures" / state.settings.profile / name
    if not p.exists():
        raise HTTPException(404, "Figure not generated yet")
    return FileResponse(p, media_type="image/png", headers={"Cache-Control": "no-cache"})
