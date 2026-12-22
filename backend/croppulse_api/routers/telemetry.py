from __future__ import annotations

import asyncio
import json

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import sensors, simulator
from ..db import AlertEvent, utcnow
from ..deps import get_session, get_state
from ..plots import PLOT_IDS
from ..state import AppState

router = APIRouter(tags=["telemetry"])


@router.post("/telemetry", status_code=201)
def post_telemetry(data: sensors.TelemetryIn, state: AppState = Depends(get_state),
                   session: Session = Depends(get_session)):
    """Ingest one reading from a field device (source = device)."""
    try:
        reading, duplicate = sensors.ingest(state, session, data, source="device")
    except sensors.IngestRejected as exc:
        raise HTTPException(exc.status, exc.message) from None
    body = {"status": "duplicate" if duplicate else "stored", "duplicate": duplicate, "reading": reading}
    return JSONResponse(body, status_code=200 if duplicate else 201)


@router.get("/plots")
def plots(state: AppState = Depends(get_state), session: Session = Depends(get_session)) -> dict:
    s = state.settings
    return {
        "source": s.sensor_source,
        "server_time": utcnow().isoformat(),
        "stale_after_s": s.stale_after_s,
        "interval_s": s.sim_interval_s,
        "scenarios": simulator.SCENARIOS,
        "rules_note": "Thresholds are illustrative software settings that require local agronomic validation.",
        "plots": sensors.plot_summaries(state, session),
    }


@router.get("/plots/{plot_id}/readings")
def plot_readings(plot_id: str, limit: int = 150, state: AppState = Depends(get_state),
                  session: Session = Depends(get_session)) -> dict:
    if plot_id not in PLOT_IDS:
        raise HTTPException(404, "Unknown plot")
    src = state.settings.sensor_source
    rows = sensors.recent_readings(session, plot_id, src, max(1, min(limit, 600)))
    return {"plot_id": plot_id, "source": src, "readings": [sensors.reading_dict(r) for r in rows]}


@router.get("/plots/{plot_id}/state")
def plot_state(plot_id: str, state: AppState = Depends(get_state), session: Session = Depends(get_session)) -> dict:
    if plot_id not in PLOT_IDS:
        raise HTTPException(404, "Unknown plot")
    return sensors.sensor_state(state, session, plot_id)


class ScenarioIn(BaseModel):
    plot_id: str = "gh-a"
    scenario: str


@router.post("/simulator/scenario")
def set_scenario(req: ScenarioIn, state: AppState = Depends(get_state)) -> dict:
    if state.settings.sensor_source != "simulated":
        raise HTTPException(409, "The simulator is off because the app shows device sensors.")
    try:
        return simulator.set_scenario(state, req.plot_id, req.scenario)
    except (ValueError, KeyError) as exc:
        raise HTTPException(422, str(exc)) from None


@router.post("/simulator/reset")
def reset(state: AppState = Depends(get_state), session: Session = Depends(get_session)) -> dict:
    out = sensors.reset_simulated(session)
    state.hub.publish("reset", out)
    return out


@router.get("/alerts")
def alerts(status: str | None = None, plot_id: str | None = None, state: AppState = Depends(get_state),
           session: Session = Depends(get_session)) -> dict:
    q = select(AlertEvent).where(AlertEvent.source == state.settings.sensor_source).order_by(AlertEvent.raised_at.desc()).limit(100)
    if status:
        q = q.where(AlertEvent.status == status)
    if plot_id:
        q = q.where(AlertEvent.plot_id == plot_id)
    return {"alerts": [sensors.alert_dict(a) for a in session.scalars(q)]}


@router.post("/alerts/{alert_id}/ack")
def acknowledge(alert_id: int, state: AppState = Depends(get_state), session: Session = Depends(get_session)) -> dict:
    """Acknowledge = a person has seen it. It does not resolve the condition."""
    a = session.get(AlertEvent, alert_id)
    if not a:
        raise HTTPException(404, "Alert not found")
    if a.acknowledged_at is None:
        a.acknowledged_at = utcnow()
        session.commit()
    out = sensors.alert_dict(a)
    state.hub.publish("alert_ack", out)
    return out


@router.get("/stream")
async def stream(request: Request, state: AppState = Depends(get_state)):
    q = state.hub.subscribe()

    async def gen():
        try:
            yield "retry: 3000\nevent: hello\ndata: {}\n\n"
            while not state.shutting_down.is_set():
                try:
                    event, data = await asyncio.wait_for(q.get(), timeout=10)
                except asyncio.TimeoutError:
                    if await request.is_disconnected():
                        break
                    yield ": keepalive\n\n"
                    continue
                if event == "__close__":
                    break
                yield f"event: {event}\ndata: {data}\n\n"
        finally:
            state.hub.unsubscribe(q)

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.get("/settings")
def settings_view(state: AppState = Depends(get_state)) -> dict:
    s = state.settings
    return {"profile": s.profile, "sensor_source": s.sensor_source, "stale_after_s": s.stale_after_s,
            "sim_interval_s": s.sim_interval_s, "rules": json.loads(json.dumps(s.rules.__dict__))}
