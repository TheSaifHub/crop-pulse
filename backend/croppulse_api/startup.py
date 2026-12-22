"""Start-up hooks: load the locked model (no training, no downloads)."""
from __future__ import annotations

import asyncio

from .model_service import ModelService
from .state import AppState, on_start


@on_start
async def load_model(state: AppState) -> None:
    svc = ModelService(state.settings)
    state.extensions["model"] = svc
    await asyncio.to_thread(svc.load)
