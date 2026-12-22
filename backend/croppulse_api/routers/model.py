from __future__ import annotations

from fastapi import APIRouter, Depends

from ..deps import get_state
from ..state import AppState

router = APIRouter(tags=["model"])


@router.get("/model")
def model_status(state: AppState = Depends(get_state)) -> dict:
    return state.extensions["model"].status()
