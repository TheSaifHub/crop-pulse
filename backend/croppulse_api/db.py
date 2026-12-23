"""SQLite persistence.

All timestamps are stored as timezone-aware UTC. Scan records, sensor snapshots
and comparisons are written once and never updated, so the evidence shown in a
saved comparison or report is exactly what was observed at the time.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    event,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker
from sqlalchemy.types import TypeDecorator

from .migrations import migrate


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class UTCDateTime(TypeDecorator):
    """Store naive UTC in SQLite, always return aware UTC datetimes."""

    impl = DateTime
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect):
        if value is None:
            return None
        if value.tzinfo is None:
            raise ValueError("Naive datetimes are not allowed; use UTC-aware values")
        return value.astimezone(timezone.utc).replace(tzinfo=None)

    def process_result_value(self, value: datetime | None, dialect):
        if value is None:
            return None
        return value.replace(tzinfo=timezone.utc)


class JSONText(TypeDecorator):
    impl = Text
    cache_ok = True

    def process_bind_param(self, value: Any, dialect):
        return None if value is None else json.dumps(value, separators=(",", ":"))

    def process_result_value(self, value: str | None, dialect):
        return None if value is None else json.loads(value)


class Base(DeclarativeBase):
    pass


class Device(Base):
    __tablename__ = "devices"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    plot_id: Mapped[str] = mapped_column(String(32), index=True)
    source: Mapped[str] = mapped_column(String(16))  # simulated | device
    label: Mapped[str] = mapped_column(String(120), default="")
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)


class Reading(Base):
    __tablename__ = "readings"
    __table_args__ = (UniqueConstraint("device_id", "event_id", name="uq_device_event"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    plot_id: Mapped[str] = mapped_column(String(32), index=True)
    device_id: Mapped[str] = mapped_column(String(64), ForeignKey("devices.id"))
    source: Mapped[str] = mapped_column(String(16), index=True)
    event_id: Mapped[str] = mapped_column(String(128))
    ts: Mapped[datetime] = mapped_column(UTCDateTime, index=True)
    received_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)
    temperature_c: Mapped[float | None] = mapped_column(Float, nullable=True)
    humidity_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    soil_moisture_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    scenario: Mapped[str | None] = mapped_column(String(32), nullable=True)


class RuleState(Base):
    __tablename__ = "rule_states"
    plot_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    source: Mapped[str] = mapped_column(String(16), primary_key=True)
    rule: Mapped[str] = mapped_column(String(32), primary_key=True)
    count_trigger: Mapped[int] = mapped_column(Integer, default=0)
    count_clear: Mapped[int] = mapped_column(Integer, default=0)
    recent_trigger_ids: Mapped[list | None] = mapped_column(JSONText, default=list)
    active_alert_id: Mapped[int | None] = mapped_column(Integer, nullable=True)


class AlertEvent(Base):
    __tablename__ = "alert_events"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    plot_id: Mapped[str] = mapped_column(String(32), index=True)
    source: Mapped[str] = mapped_column(String(16))
    rule: Mapped[str] = mapped_column(String(32))
    status: Mapped[str] = mapped_column(String(16), default="active")  # active | resolved
    raised_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)
    resolved_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    acknowledged_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    metric: Mapped[str] = mapped_column(String(32))
    threshold: Mapped[float] = mapped_column(Float)
    comparator: Mapped[str] = mapped_column(String(4))  # ">=" or "<="
    unit: Mapped[str] = mapped_column(String(8))
    consecutive_required: Mapped[int] = mapped_column(Integer)
    trigger_reading_ids: Mapped[list] = mapped_column(JSONText, default=list)
    trigger_values: Mapped[list] = mapped_column(JSONText, default=list)
    message: Mapped[str] = mapped_column(Text, default="")


class SimPlot(Base):
    __tablename__ = "sim_plots"
    plot_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    scenario: Mapped[str] = mapped_column(String(32), default="normal")
    step: Mapped[int] = mapped_column(Integer, default=0)  # monotonic per session (event ids)
    scenario_step: Mapped[int] = mapped_column(Integer, default=0)  # readings since the scenario changed
    session: Mapped[int] = mapped_column(Integer, default=1)
    scenario_changed_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)


class Snapshot(Base):
    """Frozen copy of a plot's sensor state at one instant."""

    __tablename__ = "snapshots"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    plot_id: Mapped[str] = mapped_column(String(32))
    source: Mapped[str] = mapped_column(String(16))
    taken_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)
    payload: Mapped[dict] = mapped_column(JSONText)


class Scan(Base):
    __tablename__ = "scans"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow, index=True)
    plot_id: Mapped[str] = mapped_column(String(32), index=True)
    origin: Mapped[str] = mapped_column(String(16))  # upload | sample | camera
    sample_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    label_revealed: Mapped[bool] = mapped_column(Boolean, default=False)
    image_file: Mapped[str] = mapped_column(String(80))
    image_sha256: Mapped[str] = mapped_column(String(64))
    width: Mapped[int] = mapped_column(Integer)
    height: Mapped[int] = mapped_column(Integer)
    crop_box: Mapped[list] = mapped_column(JSONText)
    model_run_id: Mapped[str] = mapped_column(String(64))
    model_version: Mapped[str] = mapped_column(String(80))
    architecture: Mapped[str] = mapped_column(String(40))
    profile: Mapped[str] = mapped_column(String(8))
    labels: Mapped[list] = mapped_column(JSONText)
    scores: Mapped[list] = mapped_column(JSONText)
    predicted_label: Mapped[str] = mapped_column(String(40))
    top_score: Mapped[float] = mapped_column(Float)
    review_status: Mapped[str] = mapped_column(String(16))  # accepted | needs_review
    review_threshold: Mapped[float] = mapped_column(Float)
    inference_ms: Mapped[float] = mapped_column(Float)
    gradcam_file: Mapped[str | None] = mapped_column(String(80), nullable=True)
    gradcam_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    gradcam_meta: Mapped[dict | None] = mapped_column(JSONText, nullable=True)
    snapshot_id: Mapped[str | None] = mapped_column(String(36), ForeignKey("snapshots.id"), nullable=True)


class ImageCheck(Base):
    """One input-validation outcome. Separate from ``Scan`` so model results are never altered by it.

    ``scan_id`` is empty for rejected uploads (no disease result was computed). A scan
    can have several checks, one per validator version; the latest one counts.
    """

    __tablename__ = "image_checks"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow, index=True)
    plot_id: Mapped[str] = mapped_column(String(32), index=True)
    origin: Mapped[str] = mapped_column(String(16))
    sample_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    scan_id: Mapped[str | None] = mapped_column(String(36), ForeignKey("scans.id"), nullable=True, index=True)
    image_file: Mapped[str | None] = mapped_column(String(80), nullable=True)  # empty if the file was unreadable
    width: Mapped[int | None] = mapped_column(Integer, nullable=True)
    height: Mapped[int | None] = mapped_column(Integer, nullable=True)
    state: Mapped[str] = mapped_column(String(24))
    stage: Mapped[str] = mapped_column(String(24))
    reasons: Mapped[list] = mapped_column(JSONText)
    measurements: Mapped[dict] = mapped_column(JSONText)
    validator_version: Mapped[str] = mapped_column(String(120))
    validation_ms: Mapped[float] = mapped_column(Float, default=0.0)


class Comparison(Base):
    __tablename__ = "comparisons"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)
    scan_id: Mapped[str] = mapped_column(String(36), ForeignKey("scans.id"), index=True)
    before_snapshot_id: Mapped[str] = mapped_column(String(36), ForeignKey("snapshots.id"))
    after_snapshot_id: Mapped[str] = mapped_column(String(36), ForeignKey("snapshots.id"))
    before_recommendation: Mapped[dict] = mapped_column(JSONText)
    after_recommendation: Mapped[dict] = mapped_column(JSONText)


def make_engine(db_path: Path) -> Engine:
    """Open the database, creating or upgrading its schema first (see ``migrations``)."""
    migrate(db_path, Base.metadata)
    engine = create_engine(
        f"sqlite:///{db_path.as_posix()}",
        connect_args={"check_same_thread": False, "timeout": 15},
        future=True,
    )

    @event.listens_for(engine, "connect")
    def _pragmas(dbapi_conn, _):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL")
        cur.execute("PRAGMA foreign_keys=ON")
        cur.execute("PRAGMA synchronous=NORMAL")
        cur.close()

    return engine


def make_session_factory(engine: Engine):
    return sessionmaker(bind=engine, expire_on_commit=False, future=True)
