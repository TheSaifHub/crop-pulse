"""Fetch only the selected image files, with caching, bounded retries and resume.

Files land at ``<cache>/<relpath>`` (mirroring the original repository layout).
A file is considered present only if Pillow can fully decode it, so an
interrupted download (``*.part``) is simply fetched again on the next run.
"""
from __future__ import annotations

import io
import shutil
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Iterable

from PIL import Image

from .plantvillage import github_image_url, http_get


def is_valid_image(path: Path) -> bool:
    try:
        with Image.open(path) as im:
            im.load()
        return True
    except Exception:  # noqa: BLE001
        return False


def _verify_bytes(data: bytes) -> None:
    with Image.open(io.BytesIO(data)) as im:
        im.load()


def _write_atomic(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    tmp.write_bytes(data)
    tmp.replace(dest)


def fetch_from_github(
    relpaths: list[str],
    cache: Path,
    revisions: dict,
    *,
    workers: int = 8,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, str]:
    """Download missing files. Returns relpath -> error for failures (empty on success)."""
    todo = [p for p in relpaths if not (cache / p).exists() or not is_valid_image(cache / p)]
    errors: dict[str, str] = {}
    if not todo:
        return errors
    # Verify one sample before starting the batch so a bad URL scheme fails fast.
    first = todo[0]
    data = http_get(github_image_url(revisions, first), timeout=30)
    _verify_bytes(data)
    _write_atomic(cache / first, data)
    done = 1
    if progress:
        progress(done, len(todo))

    def job(rel: str) -> tuple[str, str | None]:
        try:
            payload = http_get(github_image_url(revisions, rel), timeout=30, retries=4)
            _verify_bytes(payload)
            _write_atomic(cache / rel, payload)
            return rel, None
        except Exception as exc:  # noqa: BLE001
            return rel, f"{type(exc).__name__}: {exc}"

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(job, rel) for rel in todo[1:]]
        for fut in as_completed(futures):
            rel, err = fut.result()
            if err:
                errors[rel] = err
            done += 1
            if progress and (done % 50 == 0 or done == len(todo)):
                progress(done, len(todo))
    return errors


def _candidates(root: Path, relpath: str) -> Iterable[Path]:
    parts = relpath.split("/")  # raw/color/<class>/<file>
    yield root / relpath
    yield root / "/".join(parts[1:])  # color/<class>/<file>
    yield root / "/".join(parts[2:])  # <class>/<file>
    yield root / "plantvillage dataset" / "/".join(parts[1:])


def import_from_directory(relpaths: list[str], cache: Path, local_root: Path) -> dict[str, str]:
    """Copy selected files from an extracted local dataset into the cache."""
    errors: dict[str, str] = {}
    for rel in relpaths:
        dest = cache / rel
        if dest.exists() and is_valid_image(dest):
            continue
        src = next((c for c in _candidates(local_root, rel) if c.is_file()), None)
        if src is None:
            errors[rel] = "not found under local directory"
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
        if not is_valid_image(dest):
            errors[rel] = "copied file is not a decodable image"
    return errors


def import_from_zip(relpaths: list[str], cache: Path, zip_path: Path) -> dict[str, str]:
    """Extract only the selected members from the official data.zip."""
    errors: dict[str, str] = {}
    wanted = {rel: rel for rel in relpaths if not ((cache / rel).exists() and is_valid_image(cache / rel))}
    if not wanted:
        return errors
    with zipfile.ZipFile(zip_path) as zf:
        index: dict[str, str] = {}
        for name in zf.namelist():
            norm = name.replace("\\", "/")
            pos = norm.find("raw/color/")
            if pos >= 0:
                index[norm[pos:]] = name
        for rel in wanted:
            member = index.get(rel)
            if member is None:
                errors[rel] = "not in zip"
                continue
            _write_atomic(cache / rel, zf.read(member))
    return errors
