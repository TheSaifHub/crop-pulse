from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse

from .. import tray
from ..deps import get_state
from ..state import AppState

router = APIRouter(tags=["samples"])


@router.get("/samples")
def list_samples(state: AppState = Depends(get_state)) -> dict:
    """Held-out demonstration leaves. Labels are deliberately not included."""
    items = tray.entries(state.settings.demo_tray_dir)
    return {
        "samples": [{"sample_id": e["sample_id"], "image_url": f"/api/samples/{e['sample_id']}/image"} for e in items],
        "note": "Leaves reserved from the training partition before fitting; not used for training, validation or results.",
    }


@router.get("/samples/{sample_id}/image")
def sample_image(sample_id: str, state: AppState = Depends(get_state)):
    entry = tray.get(state.settings.demo_tray_dir, sample_id)
    if not entry:
        raise HTTPException(404, "Unknown sample")
    return FileResponse(state.settings.demo_tray_dir / entry["file"], headers={"Cache-Control": "max-age=3600"})
