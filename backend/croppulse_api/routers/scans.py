from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from .. import scans as scan_svc
from .. import tray
from ..deps import get_session, get_state
from ..images import ImageRejected
from ..plots import PLOT_IDS
from ..state import AppState

router = APIRouter(tags=["scans"])


def _check_plot(plot_id: str) -> None:
    if plot_id not in PLOT_IDS:
        raise HTTPException(422, f"Unknown plot {plot_id!r}")


def _create(state: AppState, session: Session, data: bytes, plot_id: str, origin: str, sample_id: str | None = None) -> dict:
    try:
        scan = scan_svc.create_scan(state, session, data, plot_id=plot_id, origin=origin, sample_id=sample_id)
    except ImageRejected as exc:
        raise HTTPException(exc.status, exc.message) from None
    except scan_svc.ModelUnavailable as exc:
        raise HTTPException(503, f"Model setup required: {exc}") from None
    return scan_svc.serialize_scan(state, session, scan)


@router.post("/scans", status_code=201)
def upload_scan(
    file: UploadFile = File(...),
    plot_id: str = Form("gh-a"),
    origin: str = Form("upload"),
    state: AppState = Depends(get_state),
    session: Session = Depends(get_session),
) -> dict:
    _check_plot(plot_id)
    if origin not in ("upload", "camera"):
        raise HTTPException(422, "origin must be 'upload' or 'camera'")
    data = file.file.read(state.settings.max_upload_bytes + 1)
    return _create(state, session, data, plot_id, origin)


class SampleScanRequest(BaseModel):
    sample_id: str
    plot_id: str = "gh-a"


@router.post("/scans/sample", status_code=201)
def scan_sample(req: SampleScanRequest, state: AppState = Depends(get_state), session: Session = Depends(get_session)) -> dict:
    _check_plot(req.plot_id)
    entry = tray.get(state.settings.demo_tray_dir, req.sample_id)
    if not entry:
        raise HTTPException(404, "Unknown sample")
    # Same path as a user upload: raw bytes only. The label and dataset filename stay behind.
    data = (state.settings.demo_tray_dir / entry["file"]).read_bytes()
    return _create(state, session, data, req.plot_id, "sample", sample_id=req.sample_id)


@router.get("/scans")
def list_scans(plot_id: str | None = None, label: str | None = None, status: str | None = None, origin: str | None = None,
               state: AppState = Depends(get_state), session: Session = Depends(get_session)) -> dict:
    rows = scan_svc.list_scans(session, plot_id=plot_id, label=label, status=status, origin=origin)
    return {"scans": [scan_svc.serialize_scan(state, session, s) for s in rows]}


def _scan_or_404(session: Session, scan_id: str):
    scan = scan_svc.get_scan(session, scan_id)
    if not scan:
        raise HTTPException(404, "Scan not found")
    return scan


@router.get("/scans/{scan_id}")
def get_scan(scan_id: str, state: AppState = Depends(get_state), session: Session = Depends(get_session)) -> dict:
    return scan_svc.serialize_scan(state, session, _scan_or_404(session, scan_id))


@router.get("/scans/{scan_id}/image")
def scan_image(scan_id: str, state: AppState = Depends(get_state), session: Session = Depends(get_session)):
    scan = _scan_or_404(session, scan_id)
    return FileResponse(state.settings.uploads_dir / scan.image_file, media_type="image/png",
                        headers={"Cache-Control": "private, max-age=86400"})


@router.post("/scans/{scan_id}/reveal")
def reveal(scan_id: str, state: AppState = Depends(get_state), session: Session = Depends(get_session)) -> dict:
    scan = _scan_or_404(session, scan_id)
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
    scan = _scan_or_404(session, scan_id)
    try:
        scan = scan_svc.ensure_gradcam(state, session, scan)
    except scan_svc.ModelUnavailable as exc:
        raise HTTPException(503, f"Model setup required: {exc}") from None
    except scan_svc.GradcamMismatch as exc:
        raise HTTPException(409, str(exc)) from None
    return scan_svc.serialize_scan(state, session, scan)


_CAM_FILES = {"gradcam.png": "_cam.png", "crop.png": "_crop.png", "overlay.png": "_overlay.png"}


@router.get("/scans/{scan_id}/{kind}")
def scan_cam_file(scan_id: str, kind: str, state: AppState = Depends(get_state), session: Session = Depends(get_session)):
    if kind not in _CAM_FILES:
        raise HTTPException(404, "Not found")
    scan = _scan_or_404(session, scan_id)
    path = state.settings.uploads_dir / f"{scan.id}{_CAM_FILES[kind]}"
    if not scan.gradcam_file or not path.exists():
        raise HTTPException(404, "Grad-CAM has not been computed for this scan")
    return FileResponse(path, media_type="image/png", headers={"Cache-Control": "private, max-age=86400"})
