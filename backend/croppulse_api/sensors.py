"""Telemetry ingestion, rule evaluation, plot summaries and frozen snapshots.

Simulated and device streams are isolated by ``source``: rules, charts, alerts and
snapshots are always computed for one source at a time, and the UI shows which.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

from pydantic import AwareDatetime, BaseModel, Field, field_validator, model_validator
from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .db import AlertEvent, Device, Reading, RuleState, Scan, SimPlot, Snapshot, utcnow
from .plots import PLOT_IDS, PLOTS, plot_name
from .recommend import recommend
from .rules import RuleDef, RuleRuntime, rule_defs, step
from .state import AppState

SIM_PREFIX = "sim-"


class TelemetryIn(BaseModel):
    """One reading from a field device (or the simulator, through the same path)."""

    plot_id: str = Field(..., examples=["gh-a"])
    device_id: str = Field(..., min_length=3, max_length=64, pattern=r"^[A-Za-z0-9._:-]+$", examples=["esp32-gh-a-01"])
    event_id: str = Field(..., min_length=1, max_length=128, examples=["2026-12-22T10:00:00Z-0001"])
    timestamp: AwareDatetime = Field(..., description="ISO 8601 with timezone, e.g. 2026-12-22T10:00:00Z")
    temperature_c: float | None = Field(None, ge=-30, le=60)
    humidity_pct: float | None = Field(None, ge=0, le=100)
    soil_moisture_pct: float | None = Field(None, ge=0, le=100)

    @field_validator("plot_id")
    @classmethod
    def known_plot(cls, v: str) -> str:
        if v not in PLOT_IDS:
            raise ValueError(f"unknown plot {v!r}; expected one of {sorted(PLOT_IDS)}")
        return v

    @field_validator("timestamp")
    @classmethod
    def not_in_future(cls, v: datetime) -> datetime:
        if v.astimezone(timezone.utc) > utcnow() + timedelta(minutes=5):
            raise ValueError("timestamp is more than 5 minutes in the future; check the device clock")
        return v.astimezone(timezone.utc)

    @model_validator(mode="after")
    def has_measurement(self):
        if self.temperature_c is None and self.humidity_pct is None and self.soil_moisture_pct is None:
            raise ValueError("at least one measurement is required (missing values are sent as null, never 0)")
        return self


class IngestRejected(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status, self.message = status, message


def reading_dict(r: Reading) -> dict:
    return {"id": r.id, "ts": r.ts.isoformat(), "event_id": r.event_id, "device_id": r.device_id, "source": r.source,
            "temperature_c": r.temperature_c, "humidity_pct": r.humidity_pct, "soil_moisture_pct": r.soil_moisture_pct,
            "scenario": r.scenario}


def alert_dict(a: AlertEvent) -> dict:
    return {
        "id": a.id, "plot_id": a.plot_id, "plot_name": plot_name(a.plot_id), "source": a.source, "rule": a.rule,
        "title": "High humidity" if a.rule == "high_humidity" else "Low soil moisture",
        "status": a.status, "raised_at": a.raised_at.isoformat(),
        "resolved_at": a.resolved_at.isoformat() if a.resolved_at else None,
        "acknowledged_at": a.acknowledged_at.isoformat() if a.acknowledged_at else None,
        "metric": a.metric, "threshold": a.threshold, "comparator": a.comparator, "unit": a.unit,
        "consecutive_required": a.consecutive_required, "trigger_values": a.trigger_values, "message": a.message,
    }


def _runtime(session: Session, plot_id: str, source: str, rule: str) -> RuleState:
    rs = session.get(RuleState, (plot_id, source, rule))
    if rs is None:
        rs = RuleState(plot_id=plot_id, source=source, rule=rule, count_trigger=0, count_clear=0, recent_trigger_ids=[])
        session.add(rs)
    return rs


def ingest(state: AppState, session: Session, data: TelemetryIn, *, source: str, scenario: str | None = None) -> tuple[dict, bool]:
    """Store one reading and evaluate rules. Returns (reading dict, duplicate?)."""
    dev = session.get(Device, data.device_id)
    if source == "device" and data.device_id.startswith(SIM_PREFIX):
        raise IngestRejected(409, f"device ids starting with '{SIM_PREFIX}' are reserved for the simulator")
    if dev is None:
        dev = Device(id=data.device_id, plot_id=data.plot_id, source=source,
                     label="Simulated sensor node" if source == "simulated" else "Field device")
        session.add(dev)
        session.flush()
    elif dev.source != source or dev.plot_id != data.plot_id:
        raise IngestRejected(409, f"device {data.device_id} is registered to {dev.plot_id} ({dev.source}); "
                                  "streams are kept separate")
    existing = session.scalar(select(Reading).where(Reading.device_id == data.device_id, Reading.event_id == data.event_id))
    if existing is not None:
        return reading_dict(existing), True
    r = Reading(plot_id=data.plot_id, device_id=data.device_id, source=source, event_id=data.event_id, ts=data.timestamp,
                temperature_c=data.temperature_c, humidity_pct=data.humidity_pct, soil_moisture_pct=data.soil_moisture_pct,
                scenario=scenario)
    session.add(r)
    try:
        session.flush()
    except IntegrityError:  # concurrent duplicate
        session.rollback()
        existing = session.scalar(select(Reading).where(Reading.device_id == data.device_id, Reading.event_id == data.event_id))
        return reading_dict(existing), True

    events: list[tuple[str, dict]] = []
    for rule in rule_defs(state.settings.rules):
        rs = _runtime(session, data.plot_id, source, rule.rule)
        rt = RuleRuntime(rs.count_trigger, rs.count_clear, rs.active_alert_id is not None, list(rs.recent_trigger_ids or []))
        new, ev = step(rule, rt, getattr(r, rule.metric), r.id, r.ts.isoformat())
        rs.count_trigger, rs.count_clear, rs.recent_trigger_ids = new.count_trigger, new.count_clear, new.recent
        if ev == "raise":
            values_txt = ", ".join(f"{t['value']:.1f}{rule.unit}" for t in new.recent)
            alert = AlertEvent(
                plot_id=data.plot_id, source=source, rule=rule.rule, status="active", raised_at=utcnow(),
                metric=rule.metric, threshold=rule.threshold, comparator=rule.comparator, unit=rule.unit,
                consecutive_required=rule.raise_n, trigger_reading_ids=[t["reading_id"] for t in new.recent],
                trigger_values=new.recent,
                message=f"{rule.title} in {plot_name(data.plot_id)}: {rule.describe()} ({values_txt}). Illustrative threshold.",
            )
            session.add(alert)
            session.flush()
            rs.active_alert_id = alert.id
            events.append(("alert", alert_dict(alert)))
        elif ev == "clear" and rs.active_alert_id:
            alert = session.get(AlertEvent, rs.active_alert_id)
            if alert:
                alert.status = "resolved"
                alert.resolved_at = utcnow()
                events.append(("alert_resolved", alert_dict(alert)))
            rs.active_alert_id = None
    session.commit()
    rd = reading_dict(r)
    state.hub.publish("reading", {"plot_id": data.plot_id, "source": source, "reading": rd})
    for name, payload in events:
        state.hub.publish(name, payload)
    return rd, False


# ------------------------------------------------------------------ read models
def latest_reading(session: Session, plot_id: str, source: str) -> Reading | None:
    return session.scalar(select(Reading).where(Reading.plot_id == plot_id, Reading.source == source)
                          .order_by(Reading.ts.desc(), Reading.id.desc()).limit(1))


def recent_readings(session: Session, plot_id: str, source: str, limit: int = 150) -> list[Reading]:
    rows = session.scalars(select(Reading).where(Reading.plot_id == plot_id, Reading.source == source)
                           .order_by(Reading.ts.desc(), Reading.id.desc()).limit(limit))
    return list(reversed(list(rows)))


def rule_status(state: AppState, session: Session, plot_id: str, source: str, latest: Reading | None) -> list[dict]:
    out = []
    for rule in rule_defs(state.settings.rules):
        rs = session.get(RuleState, (plot_id, source, rule.rule))
        out.append({
            "rule": rule.rule, "title": rule.title, "metric": rule.metric, "comparator": rule.comparator,
            "threshold": rule.threshold, "unit": rule.unit, "required": rule.raise_n, "clear_required": rule.clear_n,
            "count": rs.count_trigger if rs else 0, "clear_count": rs.count_clear if rs else 0,
            "active": bool(rs and rs.active_alert_id), "alert_id": rs.active_alert_id if rs else None,
            "last_value": getattr(latest, rule.metric) if latest else None,
            "description": rule.describe(),
        })
    return out


def active_alerts(session: Session, plot_id: str | None, source: str) -> list[AlertEvent]:
    q = select(AlertEvent).where(AlertEvent.status == "active", AlertEvent.source == source).order_by(AlertEvent.raised_at.desc())
    if plot_id:
        q = q.where(AlertEvent.plot_id == plot_id)
    return list(session.scalars(q))


def sensor_state(state: AppState, session: Session, plot_id: str, *, recent_n: int = 12) -> dict:
    source = state.settings.sensor_source
    latest = latest_reading(session, plot_id, source)
    now = utcnow()
    age = (now - latest.ts).total_seconds() if latest else None
    freshness = "none" if latest is None else ("live" if age <= state.settings.stale_after_s else "stale")
    sim = session.get(SimPlot, plot_id) if source == "simulated" else None
    return {
        "plot_id": plot_id,
        "plot_name": plot_name(plot_id),
        "source": source,
        "scenario": sim.scenario if sim else None,
        "freshness": freshness,
        "age_s": age,
        "stale_after_s": state.settings.stale_after_s,
        "latest": reading_dict(latest) if latest else None,
        "rules": rule_status(state, session, plot_id, source, latest),
        "active_alerts": [alert_dict(a) for a in active_alerts(session, plot_id, source)],
        "recent": [reading_dict(r) for r in recent_readings(session, plot_id, source, recent_n)],
    }


def scan_brief(scan: Scan | None) -> dict | None:
    if not scan:
        return None
    return {"id": scan.id, "predicted_label": scan.predicted_label, "review_status": scan.review_status,
            "top_score": scan.top_score, "review_threshold": scan.review_threshold, "created_at": scan.created_at.isoformat()}


def latest_scan(session: Session, plot_id: str) -> Scan | None:
    """Newest scan whose photo passed input validation; rejected photos never drive recommendations."""
    from .validation import is_supported

    rows = session.scalars(select(Scan).where(Scan.plot_id == plot_id).order_by(Scan.created_at.desc()))
    return next((s for s in rows if is_supported(session, s)), None)


def plot_summaries(state: AppState, session: Session) -> list[dict]:
    out = []
    for p in PLOTS:
        ss = sensor_state(state, session, p["id"], recent_n=0)
        ss.pop("recent")
        sb = scan_brief(latest_scan(session, p["id"]))
        out.append({"id": p["id"], "name": p["name"], "crop": p["crop"], **ss, "latest_scan": sb,
                    "recommendation": recommend(sb, ss, p["name"])})
    ranked = sorted(out, key=lambda x: (-x["recommendation"]["priority"], x["name"]))
    for i, item in enumerate(ranked, 1):
        item["queue_rank"] = i
    return out


def take_snapshot(state: AppState, session: Session, plot_id: str) -> Snapshot:
    """Freeze the plot's current sensor state. Never updated afterwards."""
    payload = sensor_state(state, session, plot_id)
    snap = Snapshot(id=str(uuid.uuid4()), plot_id=plot_id, source=payload["source"], taken_at=utcnow(), payload=payload)
    session.add(snap)
    session.flush()
    return snap


def reset_simulated(session: Session) -> dict:
    """Repeatable reset: drop simulated readings/alerts/rule state; keep scans, snapshots, devices and models."""
    n_read = session.execute(delete(Reading).where(Reading.source == "simulated")).rowcount
    n_alert = session.execute(delete(AlertEvent).where(AlertEvent.source == "simulated")).rowcount
    session.execute(delete(RuleState).where(RuleState.source == "simulated"))
    for sp in session.scalars(select(SimPlot)):
        sp.scenario, sp.step, sp.scenario_step, sp.session = "normal", 0, 0, sp.session + 1
        sp.scenario_changed_at = utcnow()
    session.commit()
    return {"readings_removed": n_read, "alerts_removed": n_alert}
