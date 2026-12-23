"""Start-up hooks: load the locked model, prepare plots, start the simulator.

Nothing here trains a model, downloads anything or calls an external service.
"""
from __future__ import annotations

import asyncio

from . import scans as scan_svc
from . import sensors, simulator, validation
from .model_service import ModelService
from .state import AppState, on_start


@on_start
async def bind_hub(state: AppState) -> None:
    state.hub.bind_loop()


@on_start
async def load_model(state: AppState) -> None:
    svc = ModelService(state.settings)
    state.extensions["model"] = svc
    await asyncio.to_thread(svc.load)


@on_start
async def check_stored_scans(state: AppState) -> None:
    await asyncio.to_thread(validation.revalidate_scans, state)


@on_start
async def start_sensors(state: AppState) -> None:
    simulator.ensure_plots(state)
    scan_svc.snapshot_hook = sensors.take_snapshot
    if state.settings.simulator_enabled and state.settings.sensor_source == "simulated":
        state.spawn(simulator.run(state))
