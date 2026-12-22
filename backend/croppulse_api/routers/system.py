from __future__ import annotations

from fastapi import APIRouter, Request

from .. import __version__

router = APIRouter(tags=["system"])


@router.get("/health")
def health(request: Request) -> dict:
    s = request.app.state.cp.settings
    return {
        "status": "ok",
        "version": __version__,
        "profile": s.profile,
        "sensor_source": s.sensor_source,
    }
