"""Upload validation and storage.

* Only JPEG and PNG are accepted, detected from the decoded content (never the
  filename or the browser-supplied content type).
* Size, decoded dimensions and decompression bombs are checked before analysis.
* EXIF orientation is applied, alpha is flattened onto white, and the image is
  re-encoded as PNG without any metadata under a generated ID, outside the web root.
* Photos whose longest side exceeds ``MAX_STORED_SIDE`` are downscaled *before*
  analysis, so scores, Grad-CAM and reports all use exactly the stored pixels.
"""
from __future__ import annotations

import hashlib
import io
import warnings
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

MAX_STORED_SIDE = 2048
ALLOWED_FORMATS = {"JPEG": "JPG", "PNG": "PNG"}


class ImageRejected(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


@dataclass
class StoredImage:
    image: Image.Image  # normalised RGB actually analysed
    file_name: str
    sha256: str  # of the stored (normalised) PNG bytes
    width: int
    height: int
    original_format: str
    downscaled: bool


def validate_and_normalize(data: bytes, *, max_bytes: int, min_side: int, max_side: int) -> tuple[Image.Image, str, bool]:
    if not data:
        raise ImageRejected(400, "The file is empty. Choose a JPG or PNG photo of a single tomato leaf.")
    if len(data) > max_bytes:
        raise ImageRejected(413, f"The file is {len(data) / 1e6:.1f} MB; the limit is {max_bytes / 1e6:.0f} MB. "
                                 "Use a smaller photo or the phone's standard (not RAW) setting.")
    Image.MAX_IMAGE_PIXELS = max_side * max_side
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            probe = Image.open(io.BytesIO(data))
            fmt = probe.format
            if fmt not in ALLOWED_FORMATS:
                raise ImageRejected(415, f"Unsupported image type ({fmt or 'unknown'}). Only JPG and PNG photos are accepted.")
            probe.verify()
            img = Image.open(io.BytesIO(data))
            img.load()
    except ImageRejected:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise ImageRejected(413, f"The image has too many pixels. Keep both sides at or below {max_side} px.") from None
    except UnidentifiedImageError:
        raise ImageRejected(415, "This file is not a readable image. Only JPG and PNG photos are accepted.") from None
    except Exception:  # noqa: BLE001 - truncated or corrupt data
        raise ImageRejected(400, "The image appears corrupt or incomplete. Re-export or retake the photo and try again.") from None

    img = ImageOps.exif_transpose(img)
    w, h = img.size
    if min(w, h) < min_side:
        raise ImageRejected(422, f"The photo is only {w}×{h} px. Use at least {min_side} px on the shorter side.")
    if max(w, h) > max_side:
        raise ImageRejected(413, f"The photo is {w}×{h} px. Keep both sides at or below {max_side} px.")
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[-1])
        img = bg
    else:
        img = img.convert("RGB")
    downscaled = False
    if max(img.size) > MAX_STORED_SIDE:
        scale = MAX_STORED_SIDE / max(img.size)
        img = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))), Image.LANCZOS)
        downscaled = True
    clean = Image.new("RGB", img.size)  # fresh image: no EXIF/ICC/text chunks carried over
    clean.paste(img)
    return clean, ALLOWED_FORMATS[fmt], downscaled


def store_image(img: Image.Image, directory: Path, stem: str) -> tuple[str, str]:
    directory.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=False)
    payload = buf.getvalue()
    name = f"{stem}.png"
    (directory / name).write_bytes(payload)
    return name, hashlib.sha256(payload).hexdigest()


def intake(data: bytes, directory: Path, stem: str, *, max_bytes: int, min_side: int, max_side: int) -> StoredImage:
    img, fmt, downscaled = validate_and_normalize(data, max_bytes=max_bytes, min_side=min_side, max_side=max_side)
    name, sha = store_image(img, directory, stem)
    return StoredImage(img, name, sha, img.width, img.height, fmt, downscaled)
