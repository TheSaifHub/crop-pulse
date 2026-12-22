"""Deterministic sensor simulator owned by the backend process.

One background task advances every simulated plot every ``sim_interval_s``
seconds, so opening more browser tabs never adds readings. Values depend only on
(plot, scenario, readings since the scenario changed): the same scenario always
replays the same sequence. Readings go through the same validation and ingestion
path as a real device. All simulated data is labelled ``source = simulated``.
"""
from __future__ import annotations

import asyncio
import logging
import math
import random

from sqlalchemy import select

from .db import SimPlot, utcnow
from .plots import PLOTS
from .sensors import TelemetryIn, ingest, take_snapshot  # noqa: F401  (snapshot hook import side effect)
from .state import AppState

log = logging.getLogger("croppulse.sim")

SCENARIOS = {
    "normal": "Normal",
    "high_humidity": "High humidity",
    "low_soil_moisture": "Low soil moisture",
    "disconnected": "Disconnected",
}

# Illustrative demonstration levels (not agronomic recommendations).
BASE = {
    "normal": {"t": 24.0, "rh": 65.0, "soil": 42.0},
    "high_humidity": {"t": 23.2, "rh": 90.0, "soil": 43.0},
    "low_soil_moisture": {"t": 26.5, "rh": 60.0, "soil": 21.5},
}


def simulated_values(plot_id: str, scenario: str, k: int) -> dict | None:
    """Values for the k-th reading (0-based) since the scenario started. None when disconnected."""
    if scenario == "disconnected":
        return None
    rng = random.Random(f"{plot_id}|{scenario}|{k}")
    b = BASE[scenario]
    offset = 0.4 if plot_id == "gh-b" else 0.0
    t = b["t"] + offset + 0.5 * math.sin(k / 6.0) + rng.uniform(-0.15, 0.15)
    rh = b["rh"] - 2 * offset + 1.6 * math.sin(k / 9.0) + rng.uniform(-0.5, 0.5)
    soil = b["soil"] - offset + 0.6 * math.sin(k / 11.0) + rng.uniform(-0.3, 0.3)
    if scenario == "high_humidity":
        # Rises over the first readings: 1 of 3, 2 of 3, then the third confirms the condition.
        rh = [87.6, 89.4, 90.8][k] if k < 3 else max(86.5, rh)
    if scenario == "low_soil_moisture" and k < 3:
        soil = [24.6, 23.4, 22.5][k]
    return {"temperature_c": round(t, 2), "humidity_pct": round(min(rh, 100.0), 2), "soil_moisture_pct": round(soil, 2)}


def ensure_plots(state: AppState) -> None:
    with state.Session() as s:
        for p in PLOTS:
            if s.get(SimPlot, p["id"]) is None:
                s.add(SimPlot(plot_id=p["id"], scenario="normal", step=0, scenario_step=0, session=1))
        s.commit()


def tick(state: AppState) -> int:
    """Advance all simulated plots by one reading. Returns readings written."""
    written = 0
    with state.Session() as s:
        plots = list(s.scalars(select(SimPlot)))
        for sp in plots:
            values = simulated_values(sp.plot_id, sp.scenario, sp.scenario_step)
            sp.scenario_step += 1
            if values is None:
                continue
            sp.step += 1
            data = TelemetryIn(plot_id=sp.plot_id, device_id=f"sim-{sp.plot_id}-node", timestamp=utcnow(),
                               event_id=f"sim-{sp.plot_id}-s{sp.session}-{sp.step}", **values)
            s.commit()
            ingest(state, s, data, source="simulated", scenario=sp.scenario)
            written += 1
        s.commit()
    return written


def set_scenario(state: AppState, plot_id: str, scenario: str) -> dict:
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}")
    with state.Session() as s:
        sp = s.get(SimPlot, plot_id)
        if sp is None:
            raise KeyError(plot_id)
        if sp.scenario != scenario:
            sp.scenario, sp.scenario_step, sp.scenario_changed_at = scenario, 0, utcnow()
        s.commit()
        out = {"plot_id": plot_id, "scenario": scenario, "changed_at": sp.scenario_changed_at.isoformat()}
    state.hub.publish("scenario", out)
    return out


async def run(state: AppState) -> None:
    interval = state.settings.sim_interval_s
    log.info("Simulator running every %.1fs", interval)
    while not state.shutting_down.is_set():
        try:
            await asyncio.to_thread(tick, state)
        except Exception:  # noqa: BLE001 - keep the demo alive; log and continue
            log.exception("simulator tick failed")
        try:
            await asyncio.wait_for(state.shutting_down.wait(), timeout=interval)
        except asyncio.TimeoutError:
            pass
