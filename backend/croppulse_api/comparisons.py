"""'Same leaf, different conditions': one pinned scan, two timestamped snapshots.

The scan's image scores are read, never recomputed or adjusted. The 'before'
snapshot is the one frozen when the scan was made; the 'after' snapshot is frozen
when the comparison is saved. Both recommendations are stored as computed then.
"""
from __future__ import annotations

import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from .db import Comparison, Scan, Snapshot, utcnow
from .plots import plot_name
from .recommend import recommend
from .sensors import scan_brief, sensor_state, take_snapshot
from .scans import NotValidated, require_supported
from .state import AppState
from .validation import is_supported


class CompareError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status, self.message = status, message


def _snap_view(snap: Snapshot) -> dict:
    return {"id": snap.id, "taken_at": snap.taken_at.isoformat(), **snap.payload}


def _require_supported(session: Session, scan: Scan) -> None:
    try:
        require_supported(session, scan)
    except NotValidated as exc:
        raise CompareError(409, str(exc)) from None


def live_view(state: AppState, session: Session, scan: Scan) -> dict:
    _require_supported(session, scan)
    if not scan.snapshot_id:
        raise CompareError(409, "This scan has no sensor snapshot to compare against.")
    before = session.get(Snapshot, scan.snapshot_id)
    current = sensor_state(state, session, scan.plot_id)
    sb = scan_brief(scan)
    name = plot_name(scan.plot_id)
    return {
        "scan_id": scan.id,
        "before": {**_snap_view(before), "recommendation": recommend(sb, before.payload, name)},
        "current": {**current, "taken_at": utcnow().isoformat(), "recommendation": recommend(sb, current, name)},
    }


def save(state: AppState, session: Session, scan: Scan) -> Comparison:
    _require_supported(session, scan)
    if not scan.snapshot_id:
        raise CompareError(409, "This scan has no sensor snapshot to compare against.")
    before = session.get(Snapshot, scan.snapshot_id)
    after = take_snapshot(state, session, scan.plot_id)
    sb = scan_brief(scan)
    name = plot_name(scan.plot_id)
    cmp = Comparison(id=str(uuid.uuid4()), scan_id=scan.id, before_snapshot_id=before.id, after_snapshot_id=after.id,
                     before_recommendation=recommend(sb, before.payload, name),
                     after_recommendation=recommend(sb, after.payload, name))
    session.add(cmp)
    session.commit()
    return cmp


def serialize(session: Session, cmp: Comparison) -> dict:
    before = session.get(Snapshot, cmp.before_snapshot_id)
    after = session.get(Snapshot, cmp.after_snapshot_id)
    before_rec, after_rec = cmp.before_recommendation, cmp.after_recommendation
    withheld = not is_supported(session, session.get(Scan, cmp.scan_id))
    if withheld:  # the stored advice quotes a disease result that failed validation: show sensor evidence only
        name = plot_name(before.plot_id)
        before_rec, after_rec = recommend(None, before.payload, name), recommend(None, after.payload, name)
    return {
        "id": cmp.id,
        "created_at": cmp.created_at.isoformat(),
        "scan_id": cmp.scan_id,
        "before": {**_snap_view(before), "recommendation": before_rec},
        "after": {**_snap_view(after), "recommendation": after_rec},
        "withheld": withheld,
        "report_url": f"/api/comparisons/{cmp.id}/report.pdf",
    }


def for_scan(session: Session, scan_id: str) -> list[Comparison]:
    return list(session.scalars(select(Comparison).where(Comparison.scan_id == scan_id).order_by(Comparison.created_at.desc())))


def recent(session: Session, limit: int = 100) -> list[Comparison]:
    return list(session.scalars(select(Comparison).order_by(Comparison.created_at.desc()).limit(limit)))


def counts_by_scan(session: Session, scan_ids: list[str]) -> dict[str, int]:
    from sqlalchemy import func

    if not scan_ids:
        return {}
    q = select(Comparison.scan_id, func.count()).where(Comparison.scan_id.in_(scan_ids)).group_by(Comparison.scan_id)
    return dict(session.execute(q).all())
