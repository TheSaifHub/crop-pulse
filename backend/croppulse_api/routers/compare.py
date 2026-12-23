from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel
from sqlalchemy.orm import Session

from .. import comparisons as cmp_svc
from .. import scans as scan_svc
from ..db import Comparison
from ..report_pdf import build_pdf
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
def list_comparisons(scan_id: str | None = None, state: AppState = Depends(get_state),
                     session: Session = Depends(get_session)) -> dict:
    rows = cmp_svc.for_scan(session, scan_id) if scan_id else cmp_svc.recent(session)
    out = []
    for c in rows:
        d = cmp_svc.serialize(session, c)
        if not scan_id:
            scan = scan_svc.get_scan(session, c.scan_id)
            d["scan"] = scan_svc.serialize_scan(state, session, scan, include_snapshot=False) if scan else None
        out.append(d)
    return {"comparisons": out}


@router.get("/comparisons/{comparison_id}/report.pdf")
def comparison_report(comparison_id: str, download: bool = False, state: AppState = Depends(get_state),
                      session: Session = Depends(get_session)):
    c = session.get(Comparison, comparison_id)
    if not c:
        raise HTTPException(404, "Comparison not found")
    scan = _scan(session, c.scan_id)
    try:
        scan_svc.require_supported(session, scan)
    except scan_svc.NotValidated as exc:
        raise HTTPException(409, str(exc)) from None
    data = scan_svc.serialize_scan(state, session, scan)
    cmp = cmp_svc.serialize(session, c)
    pdf = build_pdf(data, state.settings.uploads_dir, cmp, c.after_recommendation)
    disp = "attachment" if download else "inline"
    name = f"croppulse-comparison-{c.created_at.strftime('%Y%m%d-%H%M')}-{c.id[:8]}.pdf"
    return Response(pdf, media_type="application/pdf",
                    headers={"Content-Disposition": f'{disp}; filename="{name}"', "Cache-Control": "no-store"})


@router.get("/comparisons/{comparison_id}")
def get_comparison(comparison_id: str, session: Session = Depends(get_session)) -> dict:
    c = session.get(Comparison, comparison_id)
    if not c:
        raise HTTPException(404, "Comparison not found")
    return cmp_svc.serialize(session, c)
