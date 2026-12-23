from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from .. import scans as scan_svc
from .. import tray, validation
from ..deps import get_session, get_state
from ..images import ImageRejected
from ..plots import PLOT_IDS, plot_name
from ..recommend import recommend
from ..report_pdf import build_pdf, build_validation_pdf
from ..sensors import scan_brief
from ..state import AppState

router = APIRouter(tags=["scans"])


def _check_plot(plot_id: str) -> None:
    if plot_id not in PLOT_IDS:
        raise HTTPException(422, f"Unknown plot {plot_id!r}")


def _create(state: AppState, session: Session, data: bytes, plot_id: str, origin: str, sample_id: str | None = None):
    try:
        scan = scan_svc.create_scan(state, session, data, plot_id=plot_id, origin=origin, sample_id=sample_id)
    except ImageRejected as exc:
        title = validation.STATES["poor_quality" if exc.status == 422 else "invalid_image"][0]
        return JSONResponse({"detail": exc.message, "title": title}, status_code=exc.status)
    except scan_svc.ModelUnavailable as exc:
        raise HTTPException(503, f"Model setup required: {exc}") from None
    out = scan_svc.serialize_any(state, session, scan)
    return JSONResponse(out, status_code=201 if out["kind"] == "scan" else 200)  # 200: checked, no scan created


@router.post("/scans", status_code=201)
def upload_scan(
    file: UploadFile = File(...),
    plot_id: str = Form("gh-a"),
    origin: str = Form("upload"),
    state: AppState = Depends(get_state),
    session: Session = Depends(get_session),
):
    _check_plot(plot_id)
    if origin not in ("upload", "camera"):
        raise HTTPException(422, "origin must be 'upload' or 'camera'")
    data = file.file.read(state.settings.max_upload_bytes + 1)
    return _create(state, session, data, plot_id, origin)


class SampleScanRequest(BaseModel):
    sample_id: str
    plot_id: str = "gh-a"


@router.post("/scans/sample", status_code=201)
def scan_sample(req: SampleScanRequest, state: AppState = Depends(get_state), session: Session = Depends(get_session)):
    _check_plot(req.plot_id)
    entry = tray.get(state.settings.demo_tray_dir, req.sample_id)
    if not entry:
        raise HTTPException(404, "Unknown sample")
    # Same path as a user upload: raw bytes only. The label and dataset filename stay behind.
    data = (state.settings.demo_tray_dir / entry["file"]).read_bytes()
    return _create(state, session, data, req.plot_id, "sample", sample_id=req.sample_id)


@router.get("/scans")
def list_scans(plot_id: str | None = None, label: str | None = None, status: str | None = None, origin: str | None = None,
               check: str | None = None, state: AppState = Depends(get_state), session: Session = Depends(get_session)) -> dict:
    from ..comparisons import counts_by_scan

    rows = scan_svc.list_scans(session, plot_id=plot_id, label=label, status=status, origin=origin, check=check)
    counts = counts_by_scan(session, [r.id for r in rows])
    out = []
    for r in rows:
        d = scan_svc.serialize_any(state, session, r)
        d["comparison_count"] = counts.get(r.id, 0)
        out.append(d)
    return {"scans": out}


def _scan_or_404(session: Session, scan_id: str):
    scan = scan_svc.get_scan(session, scan_id)
    if not scan:
        raise HTTPException(404, "Scan not found")
    return scan


def _supported_or_409(session: Session, scan_id: str):
    if scan_svc.get_rejected(session, scan_id):
        raise HTTPException(409, "This photo did not pass input validation, so it has no disease result.")
    scan = _scan_or_404(session, scan_id)
    try:
        scan_svc.require_supported(session, scan)
    except scan_svc.NotValidated as exc:
        raise HTTPException(409, str(exc)) from None
    return scan


def _any_or_404(session: Session, scan_id: str):
    return scan_svc.get_rejected(session, scan_id) or _scan_or_404(session, scan_id)


@router.get("/scans/{scan_id}")
def get_scan(scan_id: str, state: AppState = Depends(get_state), session: Session = Depends(get_session)) -> dict:
    return scan_svc.serialize_any(state, session, _any_or_404(session, scan_id))


@router.get("/scans/{scan_id}/image")
def scan_image(scan_id: str, state: AppState = Depends(get_state), session: Session = Depends(get_session)):
    scan = _any_or_404(session, scan_id)
    if not scan.image_file:
        raise HTTPException(404, "The file was not a readable image, so nothing was stored")
    return FileResponse(state.settings.uploads_dir / scan.image_file, media_type="image/png",
                        headers={"Cache-Control": "private, max-age=86400"})


@router.post("/scans/{scan_id}/reveal")
def reveal(scan_id: str, state: AppState = Depends(get_state), session: Session = Depends(get_session)) -> dict:
    scan = _supported_or_409(session, scan_id)
    if not scan.sample_id:
        raise HTTPException(409, "Uploaded photos have no reference label.")
    label = scan_svc.reference_label(state, scan)
    if label is None:
        raise HTTPException(404, "Reference label unavailable for this sample.")
    if not scan.label_revealed:
        scan.label_revealed = True  # display flag only; the stored result is unchanged
        session.commit()
    return {"reference_label": label, "predicted_label": scan.predicted_label, "match": label == scan.predicted_label}


@router.post("/scans/{scan_id}/gradcam")
def gradcam(scan_id: str, state: AppState = Depends(get_state), session: Session = Depends(get_session)) -> dict:
    scan = _supported_or_409(session, scan_id)
    try:
        scan = scan_svc.ensure_gradcam(state, session, scan)
    except scan_svc.ModelUnavailable as exc:
        raise HTTPException(503, f"Model setup required: {exc}") from None
    except scan_svc.GradcamMismatch as exc:
        raise HTTPException(409, str(exc)) from None
    return scan_svc.serialize_scan(state, session, scan)


def _pdf_response(pdf: bytes, name: str, download: bool) -> Response:
    disp = "attachment" if download else "inline"
    return Response(pdf, media_type="application/pdf",
                    headers={"Content-Disposition": f'{disp}; filename="{name}"', "Cache-Control": "no-store"})


@router.get("/scans/{scan_id}/report.pdf")
def scan_report(scan_id: str, download: bool = False, state: AppState = Depends(get_state),
                session: Session = Depends(get_session)):
    scan = _any_or_404(session, scan_id)
    data = scan_svc.serialize_any(state, session, scan)
    if data["kind"] == "rejected":
        photo = state.settings.uploads_dir / scan.image_file if scan.image_file else None
        stamp = scan.created_at.strftime("%Y%m%d-%H%M")
        return _pdf_response(build_validation_pdf(data, photo), f"croppulse-validation-{stamp}-{scan.id[:8]}.pdf", download)
    snap = data.get("snapshot")
    rec = recommend(scan_brief(scan), snap, plot_name(scan.plot_id))
    pdf = build_pdf(data, state.settings.uploads_dir, None, rec)
    stamp = scan.created_at.strftime("%Y%m%d-%H%M")
    return _pdf_response(pdf, f"croppulse-scan-{stamp}-{scan.id[:8]}.pdf", download)


_CAM_FILES = {"gradcam.png": "_cam.png", "crop.png": "_crop.png", "overlay.png": "_overlay.png"}


@router.get("/scans/{scan_id}/{kind}")
def scan_cam_file(scan_id: str, kind: str, state: AppState = Depends(get_state), session: Session = Depends(get_session)):
    if kind not in _CAM_FILES:
        raise HTTPException(404, "Not found")
    scan = _supported_or_409(session, scan_id)
    path = state.settings.uploads_dir / f"{scan.id}{_CAM_FILES[kind]}"
    if not scan.gradcam_file or not path.exists():
        raise HTTPException(404, "Grad-CAM has not been computed for this scan")
    return FileResponse(path, media_type="image/png", headers={"Cache-Control": "private, max-age=86400"})
