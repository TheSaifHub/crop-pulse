"""Leaf scans: one stored photo, one locked model result, one frozen sensor snapshot.

A photo is validated first (``validation``); only a supported tomato leaf is scored.
"""
from __future__ import annotations

import uuid
from typing import Callable

from sqlalchemy import select
from sqlalchemy.orm import Session

from croppulse_ml.labels import DISPLAY_LABELS, SOURCE_TO_DISPLAY
from croppulse_ml.models import DISPLAY_NAMES

from . import validation
from .db import ImageCheck, Scan, Snapshot
from .images import ImageRejected, intake
from .model_service import LIMITATIONS, ModelService
from .state import AppState

# Hook installed by the sensor module at start-up: (state, session, plot_id) -> Snapshot
snapshot_hook: Callable[[AppState, Session, str], Snapshot | None] | None = None


class ModelUnavailable(Exception):
    pass


class NotValidated(Exception):
    """The photo did not pass input validation, so nothing derived from disease scores may be shown."""

    def __init__(self, check: dict):
        super().__init__(f"{check['title']}: no disease result is available for this photo. {check['message']}")


def create_scan(state: AppState, session: Session, data: bytes, *, plot_id: str, origin: str,
                sample_id: str | None = None) -> Scan | ImageCheck:
    svc: ModelService = state.extensions["model"]
    if not svc.ready:
        raise ModelUnavailable(svc.status()["message"])
    s = state.settings
    scan_id = str(uuid.uuid4())
    try:
        stored = intake(data, s.uploads_dir, scan_id, max_bytes=s.max_upload_bytes,
                        min_side=s.min_image_side, max_side=s.max_image_side)
    except ImageRejected as exc:
        validation.record(session, plot_id=plot_id, origin=origin, sample_id=sample_id, stage="file", reasons=[exc.message],
                          state="poor_quality" if exc.status == 422 else "invalid_image")
        session.commit()
        raise
    # Same pixels the disease model would get. Rejected photos stop here: no scores exist to leak.
    r = svc.validator.validate(stored.image)
    checked = dict(plot_id=plot_id, origin=origin, sample_id=sample_id, state=r.state, stage=r.stage, reasons=r.reasons,
                   measurements=r.measurements, ms=r.ms, version=r.version, image=stored)
    if not r.accepted:
        check = validation.record(session, check_id=scan_id, **checked)
        session.commit()
        return check
    # The predictor receives pixels only: no filename, no label, no sample id.
    pred = svc.predictor.predict(stored.image)
    loaded = svc.predictor.loaded
    snap = snapshot_hook(state, session, plot_id) if snapshot_hook else None
    scan = Scan(
        id=scan_id,
        plot_id=plot_id,
        origin=origin,
        sample_id=sample_id,
        image_file=stored.file_name,
        image_sha256=stored.sha256,
        width=stored.width,
        height=stored.height,
        crop_box=list(pred.crop_box),
        model_run_id=loaded.run_id,
        model_version=loaded.version,
        architecture=loaded.architecture,
        profile=loaded.meta["profile"],
        labels=list(DISPLAY_LABELS),
        scores=pred.probs,
        predicted_label=pred.predicted_display,
        top_score=pred.top_score,
        review_status=pred.review_status,
        review_threshold=pred.review_threshold,
        inference_ms=round(pred.inference_ms, 2),
        snapshot_id=snap.id if snap else None,
    )
    session.add(scan)
    session.flush()
    validation.record(session, scan=scan, **checked)
    session.commit()
    return scan


def get_scan(session: Session, scan_id: str) -> Scan | None:
    return session.get(Scan, scan_id)


def list_scans(session: Session, *, plot_id: str | None = None, label: str | None = None, status: str | None = None,
               origin: str | None = None, check: str | None = None, limit: int = 200) -> list[Scan | ImageCheck]:
    """Scans plus rejected uploads, newest first. ``label``/``status`` filter disease results, so they match supported scans only."""
    q = select(Scan).order_by(Scan.created_at.desc()).limit(limit)
    if plot_id:
        q = q.where(Scan.plot_id == plot_id)
    if label:
        q = q.where(Scan.predicted_label == label)
    if status:
        q = q.where(Scan.review_status == status)
    if origin:
        q = q.where(Scan.origin == origin)
    rows: list[Scan | ImageCheck] = list(session.scalars(q))
    if label or status:
        return [r for r in rows if validation.is_supported(session, r)] if check in (None, "supported") else []
    r_q = select(ImageCheck).where(ImageCheck.scan_id.is_(None)).order_by(ImageCheck.created_at.desc()).limit(limit)
    if plot_id:
        r_q = r_q.where(ImageCheck.plot_id == plot_id)
    if origin:
        r_q = r_q.where(ImageCheck.origin == origin)
    rows += list(session.scalars(r_q))
    if check:
        def state_of(r):
            c = r if isinstance(r, ImageCheck) else validation.latest_check(session, r.id)
            return c.state if c else "unable_to_verify"

        rows = [r for r in rows if (state_of(r) == "supported") == (check == "supported") and check in ("supported", "rejected", state_of(r))]
    return sorted(rows, key=lambda r: r.created_at, reverse=True)[:limit]


def get_rejected(session: Session, check_id: str) -> ImageCheck | None:
    c = session.get(ImageCheck, check_id)
    return c if c is not None and c.scan_id is None else None


def require_supported(session: Session, scan: Scan) -> None:
    if not validation.is_supported(session, scan):
        raise NotValidated(validation.serialize(validation.latest_check(session, scan.id), scan))


def serialize_rejected(record: Scan | ImageCheck, check: dict) -> dict:
    """A photo without a disease result. Deliberately has no score, label, model or heat-map fields."""
    return {
        "id": record.id, "kind": "rejected", "created_at": record.created_at.isoformat(), "plot_id": record.plot_id,
        "origin": record.origin, "image_url": f"/api/scans/{record.id}/image" if record.image_file else None,
        "width": record.width, "height": record.height, "validation": check, "report_url": f"/api/scans/{record.id}/report.pdf",
    }


def serialize_any(state: AppState, session: Session, record: Scan | ImageCheck, *, include_snapshot: bool = True) -> dict:
    if isinstance(record, ImageCheck):
        return serialize_rejected(record, validation.serialize(record))
    return serialize_scan(state, session, record, include_snapshot=include_snapshot)


def reference_label(state: AppState, scan: Scan) -> str | None:
    from . import tray

    if not scan.sample_id:
        return None
    entry = tray.get(state.settings.demo_tray_dir, scan.sample_id)
    return SOURCE_TO_DISPLAY.get(entry["source_label"]) if entry else None


def serialize_scan(state: AppState, session: Session, scan: Scan, *, include_snapshot: bool = True) -> dict:
    check = validation.serialize(validation.latest_check(session, scan.id), scan)
    if not check["accepted"]:
        return serialize_rejected(scan, check)
    ranked = sorted(
        ({"label": lbl, "score": float(sc)} for lbl, sc in zip(scan.labels, scan.scores)),
        key=lambda d: d["score"], reverse=True,
    )
    out = {
        "id": scan.id,
        "kind": "scan",
        "validation": check,
        "created_at": scan.created_at.isoformat(),
        "plot_id": scan.plot_id,
        "origin": scan.origin,
        "has_reference": scan.sample_id is not None,
        "reference_label": reference_label(state, scan) if scan.label_revealed else None,
        "image_url": f"/api/scans/{scan.id}/image",
        "width": scan.width,
        "height": scan.height,
        "crop_box": scan.crop_box,
        "model": {
            "run_id": scan.model_run_id,
            "version": scan.model_version,
            "architecture": scan.architecture,
            "display_name": DISPLAY_NAMES.get(scan.architecture, scan.architecture),
            "profile": scan.profile,
            "pilot": scan.profile == "quick",
        },
        "scores": ranked,
        "predicted_label": scan.predicted_label,
        "top_score": scan.top_score,
        "review_status": scan.review_status,
        "review_threshold": scan.review_threshold,
        "inference_ms": scan.inference_ms,
        "gradcam": None,
        "snapshot": None,
        "limitations": LIMITATIONS,
        "report_url": f"/api/scans/{scan.id}/report.pdf",
    }
    if scan.gradcam_file:
        out["gradcam"] = {
            "heatmap_url": f"/api/scans/{scan.id}/gradcam.png",
            "crop_url": f"/api/scans/{scan.id}/crop.png",
            "ms": scan.gradcam_ms,
            **(scan.gradcam_meta or {}),
        }
    if include_snapshot and scan.snapshot_id:
        snap = session.get(Snapshot, scan.snapshot_id)
        if snap:
            out["snapshot"] = {"id": snap.id, "taken_at": snap.taken_at.isoformat(), **snap.payload}
    return out


class GradcamMismatch(Exception):
    pass


def ensure_gradcam(state: AppState, session: Session, scan: Scan) -> Scan:
    """Compute and attach Grad-CAM for the scan's predicted class (once).

    The scan's stored scores are never modified; only the explanation files are added.
    """
    require_supported(session, scan)
    if scan.gradcam_file:
        return scan
    from PIL import Image

    from croppulse_ml.gradcam import GradCAM, crop_view, explanation, heatmap_rgba, overlay
    from croppulse_ml.labels import DISPLAY_LABELS as LBL

    svc: ModelService = state.extensions["model"]
    if not svc.ready:
        raise ModelUnavailable(svc.status()["message"])
    loaded = svc.predictor.loaded
    if loaded.run_id != scan.model_run_id:
        raise GradcamMismatch(
            f"This scan was scored by model run {scan.model_run_id}, but run {loaded.run_id} is loaded. "
            "Grad-CAM is only drawn with the model that produced the scores."
        )
    if svc.gradcam is None:
        svc.gradcam = GradCAM(loaded)
    with Image.open(state.settings.uploads_dir / scan.image_file) as im:
        img = im.convert("RGB")
    target = LBL.index(scan.predicted_label)
    with svc.predictor._lock:
        res = svc.gradcam.compute(img, target_index=target)
    d = state.settings.uploads_dir
    heatmap_rgba(res).save(d / f"{scan.id}_cam.png")
    crop_view(img, res.crop_box).save(d / f"{scan.id}_crop.png")
    overlay(img, res).save(d / f"{scan.id}_overlay.png")
    scan.gradcam_file = f"{scan.id}_cam.png"
    scan.gradcam_ms = round(res.ms, 2)
    scan.gradcam_meta = {
        "layer": res.layer,
        "grid": list(res.grid),
        "flat": res.flat,
        "peak": res.raw_max,
        "target_label": LBL[res.target_index],
        "explanation": explanation(res),
        "crop_box": list(res.crop_box),
    }
    session.commit()
    return scan
