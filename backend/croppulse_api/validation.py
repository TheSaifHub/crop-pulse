"""Input validation records: kept apart from, and never written into, disease results.

Every submitted photo gets a row in ``image_checks``. A ``Scan`` (disease scores)
exists only if the check passed. Scans made before validation existed, or checked by
an older validator, are re-checked at start-up; their stored scores are not changed,
but a scan whose latest check failed no longer exposes them.
"""
from __future__ import annotations

import logging
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from .db import ImageCheck, Scan
from .state import AppState

log = logging.getLogger("croppulse.validation")

RETAKE = [
    "Photograph one tomato leaf, filling most of the frame.",
    "Lay it on a plain, uncluttered background.",
    "Use even daylight, without harsh shadows or flash glare.",
    "Hold the camera steady so the veins are sharp.",
]
UNVERIFIED = ("Unable to verify a tomato leaf. CropPulse currently supports tomato leaves only. "
              "Please upload a clear photograph of a single tomato leaf.")
STATES = {
    "supported": ("Supported tomato leaf", "The photo passed every input check."),
    "unsupported_crop": ("Unsupported crop", UNVERIFIED),
    "invalid_image": ("Invalid image", UNVERIFIED),
    "poor_quality": ("Poor image quality", "The photo is not clear enough to analyse. Please retake it and try again."),
    "unable_to_verify": ("Unable to verify", UNVERIFIED),
}
REASON_NOT_CHECKED = "This scan has not been checked by the input validator."


def record(session: Session, *, plot_id: str, origin: str, state: str, stage: str, reasons: list[str], measurements: dict | None = None,
           ms: float = 0.0, version: str = "file-check", check_id: str | None = None, sample_id: str | None = None,
           scan: Scan | None = None, image=None) -> ImageCheck:
    c = ImageCheck(id=check_id or str(uuid.uuid4()), plot_id=plot_id, origin=origin, sample_id=sample_id, scan_id=scan.id if scan else None,
                   image_file=image.file_name if image else (scan.image_file if scan else None),
                   width=image.width if image else (scan.width if scan else None),
                   height=image.height if image else (scan.height if scan else None),
                   state=state, stage=stage, reasons=reasons, measurements=measurements or {}, validator_version=version,
                   validation_ms=round(ms, 2))
    session.add(c)
    return c


def latest_check(session: Session, scan_id: str) -> ImageCheck | None:
    return session.scalar(select(ImageCheck).where(ImageCheck.scan_id == scan_id).order_by(ImageCheck.created_at.desc()).limit(1))


def is_supported(session: Session, scan: Scan) -> bool:
    """Unchecked scans count as unsupported: disease output is shown only after a passed check."""
    c = latest_check(session, scan.id)
    return c is not None and c.state == "supported"


def serialize(check: ImageCheck | None, scan: Scan | None = None) -> dict:
    state = check.state if check else "unable_to_verify"
    title, message = STATES[state]
    return {
        "state": state, "title": title, "message": message, "accepted": state == "supported",
        "stage": check.stage if check else "not_checked",
        "reasons": check.reasons if check else [REASON_NOT_CHECKED],
        "instructions": [] if state == "supported" else RETAKE,
        "measurements": check.measurements if check else {},
        "validator_version": check.validator_version if check else None,
        "validation_ms": check.validation_ms if check else None,
        "checked_at": check.created_at.isoformat() if check else None,
        "original_result_preserved": bool(scan) and state != "supported",
    }


def revalidate_scans(state: AppState) -> dict[str, int]:
    """Check every stored scan the current validator has not seen yet. Adds rows; never edits a scan."""
    from PIL import Image

    validator = state.extensions["model"].validator
    counts: dict[str, int] = {}
    if validator is None:
        return counts
    with state.Session() as s:
        for scan in list(s.scalars(select(Scan))):
            c = latest_check(s, scan.id)
            if c is not None and c.validator_version == validator.version:
                continue
            try:
                with Image.open(state.settings.uploads_dir / scan.image_file) as im:
                    r = validator.validate(im.convert("RGB"))
                record(s, plot_id=scan.plot_id, origin=scan.origin, sample_id=scan.sample_id, scan=scan, state=r.state, stage=r.stage,
                       reasons=r.reasons, measurements=r.measurements, ms=r.ms, version=r.version)
                counts[r.state] = counts.get(r.state, 0) + 1
            except OSError as exc:
                record(s, plot_id=scan.plot_id, origin=scan.origin, sample_id=scan.sample_id, scan=scan, state="unable_to_verify",
                       stage="file", reasons=["The stored photo could not be read."], version=validator.version)
                log.warning("scan %s: stored photo unreadable: %s", scan.id, exc)
                counts["unable_to_verify"] = counts.get("unable_to_verify", 0) + 1
        s.commit()
    if counts:
        log.info("Re-checked stored scans: %s", counts)
    return counts
