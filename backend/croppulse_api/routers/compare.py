from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from .. import comparisons as cmp_svc
from .. import scans as scan_svc
from ..db import Comparison
from ..deps import get_session, get_state
from ..state import AppState

router = APIRouter(tags=["compare"])


def _scan(session: Session, scan_id: str):
    scan = scan_svc.get_scan(session, scan_id)
    if not scan:
        raise HTTPException(404, "Scan not found")
    return scan


@router.get("/compare/live")
def live(scan_id: str, state: AppState = Depends(get_state), session: Session = Depends(get_session)) -> dict:
    """Unsaved preview: frozen scan-time snapshot vs current readings, with both recommendations."""
    try:
        return cmp_svc.live_view(state, session, _scan(session, scan_id))
    except cmp_svc.CompareError as exc:
        raise HTTPException(exc.status, exc.message) from None


class SaveIn(BaseModel):
    scan_id: str


@router.post("/comparisons", status_code=201)
def save(req: SaveIn, state: AppState = Depends(get_state), session: Session = Depends(get_session)) -> dict:
    try:
        cmp = cmp_svc.save(state, session, _scan(session, req.scan_id))
    except cmp_svc.CompareError as exc:
        raise HTTPException(exc.status, exc.message) from None
    return cmp_svc.serialize(session, cmp)


@router.get("/comparisons")
def list_comparisons(scan_id: str, session: Session = Depends(get_session)) -> dict:
    return {"comparisons": [cmp_svc.serialize(session, c) for c in cmp_svc.for_scan(session, scan_id)]}


@router.get("/comparisons/{comparison_id}")
def get_comparison(comparison_id: str, session: Session = Depends(get_session)) -> dict:
    c = session.get(Comparison, comparison_id)
    if not c:
        raise HTTPException(404, "Comparison not found")
    return cmp_svc.serialize(session, c)
