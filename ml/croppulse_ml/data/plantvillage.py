"""PlantVillage metadata: pinned revisions, published splits and leaf grouping.

Sources
-------
* Hugging Face dataset ``mohanty/PlantVillage`` — split lists ``splits/color_*.txt``
  and leaf grouping ``leaf_grouping/leaf-map.json``. The repository also holds the
  complete ``data.zip`` (~2.2 GB) which is accepted as an offline alternative.
* GitHub ``spMohanty/PlantVillage-Dataset`` — the original image files, fetched one
  by one for small runs.

Both revisions are resolved once and recorded in ``revisions.json`` so every later
step (and every report) refers to exactly the same files.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from ..labels import SOURCE_LABELS

HF_REPO = "mohanty/PlantVillage"
GH_REPO = "spMohanty/PlantVillage-Dataset"
HF_API = f"https://huggingface.co/api/datasets/{HF_REPO}"
GH_API = f"https://api.github.com/repos/{GH_REPO}/commits/master"
USER_AGENT = "CropPulse-data-prep/0.1 (academic project; python-urllib)"
META_FILES = ("splits/color_train.txt", "splits/color_test.txt", "leaf_grouping/leaf-map.json")


def http_get(url: str, *, timeout: float = 30.0, retries: int = 4, backoff: float = 1.5) -> bytes:
    """GET with bounded retries and exponential backoff. Raises the last error."""
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            last = exc
            transient = exc.code in (408, 429) or exc.code >= 500
            if not transient:  # 4xx such as 404: retrying cannot help
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            last = exc
        if attempt < retries:
            time.sleep(backoff ** attempt)
    assert last is not None
    raise last


def resolve_revisions(meta_dir: Path, *, offline: bool = False) -> dict:
    """Return pinned revisions, resolving and recording them on first use."""
    path = meta_dir / "revisions.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    if offline:
        raise FileNotFoundError(f"{path} missing and offline mode requested")
    hf = json.loads(http_get(HF_API))
    revisions = {
        "huggingface": {"repo": HF_REPO, "sha": hf["sha"], "last_modified": hf.get("lastModified")},
        "github": {"repo": GH_REPO, "sha": None},
        "resolved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    try:
        gh = json.loads(http_get(GH_API, retries=1))
        revisions["github"]["sha"] = gh["sha"]
    except Exception as exc:  # noqa: BLE001 - API rate limit is not fatal; record it
        revisions["github"]["sha"] = "master"
        revisions["github"]["note"] = f"commit lookup failed ({exc}); using branch 'master'"
    meta_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(revisions, indent=2), encoding="utf-8")
    return revisions


def fetch_metadata(meta_dir: Path, revisions: dict) -> dict[str, Path]:
    """Download (or reuse) split lists and the leaf map at the pinned HF revision."""
    sha = revisions["huggingface"]["sha"]
    out: dict[str, Path] = {}
    for rel in META_FILES:
        dest = meta_dir / Path(rel).name
        if not dest.exists() or dest.stat().st_size == 0:
            url = f"https://huggingface.co/datasets/{HF_REPO}/resolve/{sha}/{rel}"
            data = http_get(url, timeout=60)
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(data)
            tmp.replace(dest)
        out[Path(rel).name] = dest
    return out


def github_image_url(revisions: dict, relpath: str) -> str:
    sha = revisions["github"]["sha"] or "master"
    return f"https://raw.githubusercontent.com/{GH_REPO}/{sha}/{urllib.parse.quote(relpath)}"


@dataclass(frozen=True)
class Record:
    relpath: str  # e.g. raw/color/Tomato___Leaf_Mold/<uuid>___Crnl_L.Mold 8782.JPG
    source_label: str
    official_partition: str  # train | test
    leaf_group: str
    leaf_status: str  # mapped | unmapped | class_mismatch


def parse_split_file(path: Path, partition: str) -> list[tuple[str, str]]:
    """Return (relpath, class) for supported tomato classes only."""
    rows: list[tuple[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split("/")
        if len(parts) < 4 or parts[1] != "color":
            continue
        cls = parts[2]
        if cls in SOURCE_LABELS:
            rows.append((line, cls))
    return rows


def image_identifier(file_name: str) -> str:
    """Photo identifier used by the published leaf map (mirrors the HF loader)."""
    ident = file_name.replace("_final_masked", "")
    if "___" in ident:
        ident = ident.split("___")[-1]
    ident = ident.split("copy")[0]
    for ext in (".jpg", ".JPG", ".jpeg", ".JPEG", ".png", ".PNG"):
        ident = ident.replace(ext, "")
    return ident.strip()


def leaf_group_for(relpath: str, cls: str, leaf_map: dict[str, list[str]]) -> tuple[str, str]:
    """Physical-leaf group key for one image.

    Mapped images use the published ``<class>:::<leaf number>`` key. Images whose
    identifier is missing from the map are *not* merged into one big group: each
    distinct photo identifier becomes its own group (so exact re-saves such as
    ``... copy.jpg`` stay together with their original).
    """
    ident = image_identifier(relpath.split("/")[-1])
    key = ident.lower().strip()
    suggestions = leaf_map.get(key)
    if suggestions:
        matching = [s for s in suggestions if s.split(":::")[0] == cls]
        if matching:
            return matching[0], "mapped"
        return f"unmapped::{cls}::{key}", "class_mismatch"
    return f"unmapped::{cls}::{key}", "unmapped"


def load_records(meta_files: dict[str, Path]) -> list[Record]:
    leaf_map = json.loads(meta_files["leaf-map.json"].read_text(encoding="utf-8"))
    records: list[Record] = []
    for name, partition in (("color_train.txt", "train"), ("color_test.txt", "test")):
        for relpath, cls in parse_split_file(meta_files[name], partition):
            group, status = leaf_group_for(relpath, cls, leaf_map)
            records.append(Record(relpath, cls, partition, group, status))
    return records
