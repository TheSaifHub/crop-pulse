"""Images for training and testing the input validator: ``python -m croppulse_ml.validator.data``.

Every source is openly licensed (see ``SOURCES``). Independence rules:

* The published PlantVillage *test* list is never touched, for any crop, and leaves
  shared between the published lists are dropped.
* PlantVillage images are split by physical leaf. Supported tomato images keep the
  split they already have in the disease-model experiment.
* Banana and mango appear only in ``test``.
* Field tomato photos: PlantDoc and Tomato leaf diseases are in every split; the
  Pakistan field dataset appears only in ``test``, as an unseen source.
* Blueberry and peach appear only in ``val``; cherry, raspberry and soybean only in
  ``test``. Object categories are disjoint between splits.
* Only original (never pre-augmented) BananaLSD files are used. Near-duplicates
  (difference hash over all flips/rotations) are removed across and within splits;
  the copy in the more independent split is the one kept.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import re
import tarfile
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from ..data import plantvillage as pv
from ..data.splits import SEED, assign_splits
from ..labels import SOURCE_LABELS
from ..paths import ProfilePaths, image_cache, repo_root

BUDGET_BYTES = 1_800_000_000
SOURCES = {
    "plantvillage": {"title": "PlantVillage (color images, published training list only)", "licence": "CC BY-SA 3.0",
                     "url": "https://github.com/spMohanty/PlantVillage-Dataset"},
    "plantdoc": {"title": "PlantDoc (Singh et al., 2020)", "licence": "CC BY 4.0",
                 "url": "https://github.com/pratikkayal/PlantDoc-Dataset"},
    "tomato_field": {"title": "Tomato leaf diseases (Mendeley Data 93h9p62kg4, v1)", "licence": "CC BY 4.0",
                     "url": "https://data.mendeley.com/datasets/93h9p62kg4"},
    "tomato_pakistan": {"title": "Tomato Leaf Disease Classification Dataset in Pakistan (Mendeley Data 3mbnb82mxd)", "licence": "CC BY 4.0",
                        "url": "https://data.mendeley.com/datasets/3mbnb82mxd"},
    "banana_lsd": {"title": "BananaLSD, OriginalSet only (Mendeley Data 9tb7k297ff, v1)", "licence": "CC BY 4.0",
                   "url": "https://data.mendeley.com/datasets/9tb7k297ff"},
    "mango_mld24": {"title": "MLD24 mango leaf disease (Mendeley Data 6dvpywm2m2, v1)", "licence": "CC BY 4.0",
                    "url": "https://data.mendeley.com/datasets/6dvpywm2m2"},
    "caltech101": {"title": "Caltech-101 (Li et al., 2022, CaltechDATA mzrjq-6wc02)", "licence": "CC BY 4.0",
                   "url": "https://data.caltech.edu/records/mzrjq-6wc02"},
}
# What the validator's classifier head learns to tell apart.
ROLES = ("tomato_supported", "tomato_other_condition", "tomato_field", "other_leaf", "not_leaf")
VAL_ONLY_CROPS = {"blueberry", "peach"}
TEST_ONLY_CROPS = {"cherry", "raspberry", "soybean", "banana", "mango"}
PLANT_CATEGORIES = {"sunflower", "water_lilly", "lotus", "joshua_tree", "bonsai", "strawberry"}
FIELD_SUPPORTED = {"Tomato leaf": "Healthy", "Tomato Early blight leaf": "Early blight", "Tomato leaf late blight": "Late blight",
                   "Tomato mold leaf": "Leaf mold", "Healthy": "Healthy", "Early Blight": "Early blight",
                   "Late Blight": "Late blight", "Leaf Mold": "Leaf mold"}
FIELDS = ["sample_id", "split", "role", "source", "crop", "condition", "supported_label", "leaf_group", "path", "url", "sha256", "bytes"]
PRIORITY = {"test": 0, "val": 1, "train": 2}
DUPLICATE_BITS = 4


def raw_dir() -> Path:
    return repo_root() / "data" / "raw" / "validation"


def log(msg: str) -> None:
    print(f"[validator-data] {msg}", flush=True)


def _row(split, role, source, crop, condition, path, url="", supported="", group="", size=0) -> dict:
    sid = hashlib.sha1(f"{source}|{path}".encode()).hexdigest()[:14]
    return {"sample_id": sid, "split": split, "role": role, "source": source, "crop": crop, "condition": condition,
            "supported_label": supported, "leaf_group": group, "path": str(path), "url": url, "sha256": "", "bytes": size}


# --------------------------------------------------------------- selection per source
def _all_plantvillage(meta: Path) -> list[tuple[str, str, str, str]]:
    """(relpath, class, partition, leaf group) for every colour image."""
    leaf_map = json.loads((meta / "leaf-map.json").read_text(encoding="utf-8"))
    out = []
    for name, part in (("color_train.txt", "train"), ("color_test.txt", "test")):
        for line in (meta / name).read_text(encoding="utf-8").splitlines():
            bits = line.strip().split("/")
            if len(bits) >= 4 and bits[1] == "color":
                out.append((line.strip(), bits[2], part, pv.leaf_group_for(line.strip(), bits[2], leaf_map)[0]))
    return out


def select_plantvillage(profile: str, rng: random.Random) -> list[dict]:
    meta = image_cache().parent / "meta"
    revisions = json.loads((meta / "revisions.json").read_text(encoding="utf-8"))
    rows: list[dict] = []

    def add(rel, split, role, crop, cond, supported, group):
        rows.append(_row(split, role, "plantvillage", crop, cond, rel, pv.github_image_url(revisions, rel), supported, group))

    # Supported tomato: train = exactly the images the disease model was trained on; val/test = larger samples of
    # the same leaf-disjoint val/pilot_test splits, so false rejection is measured on enough images.
    from ..labels import SOURCE_TO_DISPLAY

    records = pv.load_records({n: meta / n for n in ("color_train.txt", "color_test.txt", "leaf-map.json")})
    split_of = assign_splits(records).split
    group_of = {r.relpath: (r.source_label, r.leaf_group) for r in records}
    with ProfilePaths(profile).manifest.open(encoding="utf-8") as fh:
        own = [r for r in csv.DictReader(fh)]
    for r in own:
        if r["split"] == "train":
            add(r["relpath"], "train", "tomato_supported", "tomato", r["display_label"], r["display_label"], r["leaf_group"])
    for theirs, ours in (("val", "val"), ("pilot_test", "test")):
        have = {r["relpath"] for r in own if r["split"] == theirs}
        for cls in SOURCE_LABELS:
            pool = sorted(p for p, s in split_of.items() if s == theirs and group_of[p][0] == cls)
            first = [p for p in pool if p in have]
            rest = [p for p in pool if p not in have]
            rng.shuffle(rest)
            for p in (first + rest)[:max(75, len(first) if profile == "quick" else 75)]:
                add(p, ours, "tomato_supported", "tomato", SOURCE_TO_DISPLAY[cls], SOURCE_TO_DISPLAY[cls], group_of[p][1])

    # Everything else in PlantVillage, split by leaf group within each class.
    every = _all_plantvillage(meta)
    test_groups = {g for _, _, part, g in every if part == "test"}
    by_class: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for rel, cls, part, g in every:
        if part == "train" and g not in test_groups and cls not in SOURCE_LABELS:
            by_class[cls][g].append(rel)
    for cls in sorted(by_class):
        crop = cls.split("___")[0].split("_(")[0].split(",")[0].lower()
        role = "tomato_other_condition" if crop == "tomato" else "other_leaf"
        if crop in VAL_ONLY_CROPS:
            want = {"val": 40}
        elif crop in TEST_ONLY_CROPS:
            want = {"test": 40}
        elif crop == "tomato":
            want = {"test": 35, "val": 20, "train": 60}
        elif crop == "potato":  # closest relative with the same diseases: weighted up
            want = {"test": 40, "val": 25, "train": 60}
        else:
            want = {"test": 12, "val": 10, "train": 35}
        groups = sorted(by_class[cls])
        rng.shuffle(groups)
        it = iter(groups)
        for split, n in want.items():
            got = 0
            while got < n:
                g = next(it, None)
                if g is None:
                    break
                for rel in by_class[cls][g][: min(2, n - got)]:  # at most two photos per leaf
                    add(rel, split, role, crop, cls.split("___")[1], "", g)
                    got += 1
    return rows


def select_plantdoc(rng: random.Random) -> list[dict]:
    api = "https://api.github.com/repos/pratikkayal/PlantDoc-Dataset"
    index = raw_dir() / "plantdoc_index.json"
    if not index.exists():
        sha = json.loads(pv.http_get(f"{api}/commits/master"))["sha"]
        tree = json.loads(pv.http_get(f"{api}/git/trees/{sha}?recursive=1", timeout=60))
        files = [[t["path"], t["size"]] for t in tree["tree"] if t["path"].lower().endswith((".jpg", ".jpeg", ".png"))]
        index.write_text(json.dumps({"sha": sha, "files": files}), encoding="utf-8")
    idx = json.loads(index.read_text(encoding="utf-8"))
    import urllib.parse

    by: dict[tuple[str, str], list] = defaultdict(list)
    for path, size in idx["files"]:
        bits = path.split("/")
        if len(bits) == 3 and size <= 1_500_000:  # skip a few very large files to respect the download budget
            by[(bits[0], bits[1])].append((path, size))
    rows = []
    for (part, cls), files in sorted(by.items()):
        word = cls.lower().split()[0]
        crop = {"bell_pepper": "pepper", "soyabean": "soybean"}.get(word, word)
        role = "tomato_field" if crop == "tomato" else "other_leaf"
        files.sort()
        rng.shuffle(files)
        if part == "test":
            if crop in VAL_ONLY_CROPS:
                continue
            plan = [("test", files)]
        elif crop in TEST_ONLY_CROPS:
            plan = [("test", files[:40])]
        elif crop in VAL_ONLY_CROPS:
            plan = [("val", files[:40])]
        else:
            plan = [("val", files[:14]), ("train", files[14:54])]
        for split, chosen in plan:
            for path, size in chosen:
                url = f"https://raw.githubusercontent.com/pratikkayal/PlantDoc-Dataset/{idx['sha']}/{urllib.parse.quote(path)}"
                rows.append(_row(split, role, "plantdoc", crop, cls, path, url, FIELD_SUPPORTED.get(cls, "") if crop == "tomato" else "", size=size))
    return rows


def _mendeley(dataset: str) -> tuple[list[dict], dict[str, str]]:
    cache = raw_dir() / f"mendeley_{dataset}.json"
    if not cache.exists():
        base = f"https://data.mendeley.com/public-api/datasets/{dataset}"
        info = json.loads(pv.http_get(base, timeout=60))
        try:
            folders = json.loads(pv.http_get(f"{base}/folders/1", timeout=60))
        except Exception:  # noqa: BLE001 - datasets with a single zip have no folders
            folders = []
        cache.write_text(json.dumps({"licence": info["data_licence"]["short_name"], "folders": folders, "files": [
            {"name": f["filename"], "folder": f.get("folder_id"), "size": f["size"], "sha256": f["content_details"]["sha256_hash"],
             "url": f["content_details"]["download_url"]} for f in info["files"]]}), encoding="utf-8")
    d = json.loads(cache.read_text(encoding="utf-8"))
    if d["licence"] != "CC BY 4.0":
        raise RuntimeError(f"{dataset}: licence is {d['licence']}, expected CC BY 4.0")
    byid = {f["id"]: f for f in d["folders"]}

    def full(k):
        parts = []
        while k in byid:
            parts.append(byid[k]["name"])
            k = byid[k].get("parent_id")
        return "/".join(reversed(parts))

    return d["files"], {k: full(k) for k in byid}


def select_mendeley(rng: random.Random) -> list[dict]:
    rows = []
    for source, ds, crop, keep in (
        ("banana_lsd", "9tb7k297ff", "banana", lambda p: "/OriginalSet/" in p),
        ("tomato_field", "93h9p62kg4", "tomato", lambda p: True),
    ):
        files, folders = _mendeley(ds)
        by = defaultdict(list)
        for f in files:
            p = folders.get(f["folder"], "")
            if keep(p) and f["name"].lower().endswith((".jpg", ".jpeg", ".png")):
                by[p.split("/")[-1]].append(f)
        for cond, fl in sorted(by.items()):
            fl.sort(key=lambda f: f["sha256"])
            rng.shuffle(fl)
            n = 80 if crop == "banana" or cond in FIELD_SUPPORTED else 30
            plan = [("test", f) for f in fl[:n]]
            if crop == "tomato":  # different photos of the same source, so the domain check sees this style
                plan += [("train", f) for f in fl[n:n + 15]] + [("val", f) for f in fl[n + 15:n + 27]]
            for split, f in plan:
                rows.append(_row(split, "tomato_field" if crop == "tomato" else "other_leaf", source, crop, cond,
                                 f"{cond}/{f['sha256'][:16]}{Path(f['name']).suffix.lower()}", f["url"],
                                 FIELD_SUPPORTED.get(cond, "") if crop == "tomato" else "", size=f["size"]))
    return rows


def _fetch_archive(name: str, url: str, sha256: str | None) -> Path:
    dest = raw_dir() / name
    if not dest.exists():
        log(f"downloading {name}")
        data = pv.http_get(url, timeout=600)
        if sha256 and hashlib.sha256(data).hexdigest() != sha256:
            raise RuntimeError(f"{name}: checksum mismatch")
        tmp = dest.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(dest)
    return dest


def _save_member(rel: str, source: str, data: bytes) -> None:
    dest = raw_dir() / source / rel
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)


def select_mango(rng: random.Random) -> list[dict]:
    files, _ = _mendeley("6dvpywm2m2")
    path = _fetch_archive("MLD24.zip", files[0]["url"], files[0]["sha256"])
    rows = []
    with zipfile.ZipFile(path) as zf:
        by = defaultdict(list)
        for i in zf.infolist():
            if i.filename.lower().endswith((".jpg", ".jpeg", ".png")) and "__MACOSX" not in i.filename:
                by[i.filename.split("/")[-2]].append(i)
        for cond, members in sorted(by.items()):
            members.sort(key=lambda i: i.filename)
            rng.shuffle(members)
            for i in members[:40]:
                rel = f"{cond}/{hashlib.sha1(i.filename.encode()).hexdigest()[:16]}.jpg"
                _save_member(rel, "mango_mld24", zf.read(i))
                rows.append(_row("test", "other_leaf", "mango_mld24", "mango", cond, rel))
    return rows


def pakistan_condition(folder: str) -> str:
    name = folder.lower().replace("_", " ")
    for key, title in (("early", "Early Blight"), ("late", "Late Blight"), ("mold", "Leaf Mold"), ("mould", "Leaf Mold"),
                       ("healthy", "Healthy"), ("septoria", "Septoria leaf spot"), ("curl", "Yellow leaf curl virus")):
        if key in name:
            return title
    return ""


def select_pakistan(rng: random.Random) -> list[dict]:
    files, _ = _mendeley("3mbnb82mxd")
    path = _fetch_archive("tomato_pakistan.zip", files[0]["url"], files[0]["sha256"])
    rows, by = [], defaultdict(list)
    with zipfile.ZipFile(path) as zf:
        for i in zf.infolist():
            low = i.filename.lower()
            if low.endswith((".jpg", ".jpeg", ".png")) and "augment" not in low and "__macosx" not in low:
                cond = pakistan_condition(i.filename.split("/")[-2])
                if cond:
                    by[cond].append(i)
        for cond, members in sorted(by.items()):
            members.sort(key=lambda i: i.filename)
            rng.shuffle(members)
            for i in members[:60]:
                rel = f"{cond}/{hashlib.sha1(i.filename.encode()).hexdigest()[:16]}{Path(i.filename).suffix.lower()}"
                _save_member(rel, "tomato_pakistan", zf.read(i))
                rows.append(_row("test", "tomato_field", "tomato_pakistan", "tomato", cond, rel, supported=FIELD_SUPPORTED.get(cond, "")))
    return rows


def select_caltech(rng: random.Random) -> list[dict]:
    path = _fetch_archive("caltech-101.zip", "https://data.caltech.edu/records/mzrjq-6wc02/files/caltech-101.zip?download=1", None)
    rows = []
    with zipfile.ZipFile(path) as zf:
        inner = next(n for n in zf.namelist() if n.endswith("101_ObjectCategories.tar.gz"))
        with tarfile.open(fileobj=io.BytesIO(zf.read(inner)), mode="r:gz") as tf:
            by = defaultdict(list)
            for m in tf.getmembers():
                if m.isfile() and m.name.lower().endswith(".jpg") and not Path(m.name).name.startswith("._"):
                    by[m.name.split("/")[-2]].append(m)
            cats = sorted(c for c in by if c != "BACKGROUND_Google" and c not in PLANT_CATEGORIES)
            rng.shuffle(cats)
            k = len(cats)
            plan = [(c, "train", 8) for c in cats[: k // 2]] + [(c, "val", 8) for c in cats[k // 2: k // 2 + k // 5]]
            plan += [(c, "test", 8) for c in cats[k // 2 + k // 5:]] + [(c, "test", 10) for c in sorted(PLANT_CATEGORIES & set(by))]
            take = []
            for c, split, n in plan:
                ms = sorted(by[c], key=lambda m: m.name)
                rng.shuffle(ms)
                take += [(m, c, split) for m in ms[:n]]
            bg = sorted(by["BACKGROUND_Google"], key=lambda m: m.name)
            rng.shuffle(bg)
            for split, part in (("train", bg[:160]), ("val", bg[160:240]), ("test", bg[240:400])):
                take += [(m, "unrelated photograph", split) for m in part]
            for m, c, split in take:
                rel = f"{c}/{Path(m.name).name}"
                _save_member(rel, "caltech101", tf.extractfile(m).read())
                crop = "flowering plants (not leaves)" if c in PLANT_CATEGORIES else c if c == "unrelated photograph" else "object"
                rows.append(_row(split, "not_leaf", "caltech101", crop, c, rel))
    return rows


# --------------------------------------------------------------- download, dedupe, write
def local_path(row: dict) -> Path:
    path = row["path"]
    if re.search(r'[<>:"|?*]', path):  # some PlantDoc names are web addresses that Windows cannot store
        folder = re.sub(r'[<>:"|?*]', "_", path.rsplit("/", 1)[0])
        path = f"{folder}/{hashlib.sha1(path.encode()).hexdigest()[:20]}{Path(path).suffix.lower()}"
    return (image_cache() if row["source"] == "plantvillage" else raw_dir() / row["source"]) / path


def _fetch(row: dict) -> str | None:
    dest = local_path(row)
    try:
        if not dest.exists():
            data = pv.http_get(row["url"], timeout=60, retries=3)
            with Image.open(io.BytesIO(data)) as im:
                im.load()
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".part")
            tmp.write_bytes(data)
            tmp.replace(dest)
        return None
    except Exception as exc:  # noqa: BLE001 - a few dead or corrupt files are reported, not fatal
        return f"{type(exc).__name__}: {exc}"


def _hashes(row: dict) -> tuple[str, list[int]]:
    """SHA-256 of the file and difference hashes of its 8 flips/rotations."""
    p = local_path(row)
    with Image.open(p) as im:
        a = np.asarray(im.convert("L").resize((16, 16), Image.BILINEAR), dtype=np.float32)
    out = []
    for flip in (a, a[:, ::-1]):
        for k in range(4):
            b = np.asarray(Image.fromarray(np.rot90(flip, k).copy()).resize((9, 8), Image.BILINEAR))
            out.append(int("".join("1" if x else "0" for x in (b[:, 1:] > b[:, :-1]).ravel()), 2))
    return hashlib.sha256(p.read_bytes()).hexdigest(), out


def drop_duplicates(rows: list[dict], hashes: dict[str, tuple[str, list[int]]]) -> tuple[list[dict], dict]:
    """Keep one copy of each near-duplicate, preferring test over val over train.

    PlantVillage's own images are already leaf-grouped and share a plain background, which makes difference
    hashes collide between different leaves; within that source only byte-identical files count as duplicates.
    """
    kept, removed = [], Counter()
    seen_sha: set[str] = set()
    codes = np.zeros((len(rows), 8), dtype=np.uint64)
    is_pv = np.zeros(len(rows), dtype=bool)
    for r in sorted(rows, key=lambda r: (PRIORITY[r["split"]], r["sample_id"])):
        sha, hs = hashes[r["sample_id"]]
        n = len(kept)
        dup = sha in seen_sha
        if not dup and n:
            bits = np.bitwise_count(codes[:n] ^ np.uint64(hs[0])).min(axis=1)
            near = bits <= DUPLICATE_BITS
            if r["source"] == "plantvillage":
                near &= ~is_pv[:n]
            dup = bool(near.any())
        if dup:
            removed[f"{r['source']}/{r['split']}"] += 1
            continue
        r["sha256"] = sha
        seen_sha.add(sha)
        codes[n], is_pv[n] = hs, r["source"] == "plantvillage"
        kept.append(r)
    return kept, dict(removed)


def validator_dir(profile: str) -> Path:
    return ProfilePaths(profile).base / "validator"


def load_manifest(profile: str) -> list[dict]:
    with (validator_dir(profile) / "manifest.csv").open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def build(profile: str) -> dict:
    raw_dir().mkdir(parents=True, exist_ok=True)
    rows = []
    for i, fn in enumerate((lambda r: select_plantvillage(profile, r), select_plantdoc, select_mendeley, select_mango, select_caltech, select_pakistan)):
        part = fn(random.Random(SEED + 100 + i))
        log(f"{part[0]['source']}: {len(part)} images selected")
        rows += part
    planned = sum(int(r["bytes"]) for r in rows if r["url"]) + sum(p.stat().st_size for p in raw_dir().glob("*.zip"))
    if planned > BUDGET_BYTES:
        raise RuntimeError(f"planned download {planned / 1e9:.2f} GB exceeds the {BUDGET_BYTES / 1e9:.1f} GB budget")
    log(f"about {planned / 1e6:.0f} MB in total (plus small PlantVillage files)")
    errors = {}
    todo = [r for r in rows if r["url"]]
    with ThreadPoolExecutor(12) as ex:
        for i, (r, err) in enumerate(zip(todo, ex.map(_fetch, todo)), 1):
            if err:
                errors[r["sample_id"]] = f"{r['source']}/{r['path']}: {err}"
            if i % 500 == 0:
                log(f"{i}/{len(todo)} files checked")
    rows = [r for r in rows if r["sample_id"] not in errors]
    with ThreadPoolExecutor(6) as ex:
        hashes = dict(zip((r["sample_id"] for r in rows), ex.map(_hashes, rows)))
    rows, removed = drop_duplicates(rows, hashes)
    for r in rows:
        r["bytes"] = local_path(r).stat().st_size
    rows.sort(key=lambda r: (r["split"], r["source"], r["sample_id"]))
    out = validator_dir(profile)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "manifest.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        w.writerows(rows)
    counts = Counter((r["split"], r["role"], r["source"]) for r in rows)
    report = {
        "seed": SEED, "sources": SOURCES, "images": len(rows),
        "downloaded_bytes": int(sum(r["bytes"] for r in rows if r["source"] not in ("mango_mld24", "caltech101", "tomato_pakistan"))
                                + sum(p.stat().st_size for p in raw_dir().glob("*.zip"))),
        "fingerprint": hashlib.sha256("\n".join(f"{r['split']},{r['role']},{r['sha256']}" for r in rows).encode()).hexdigest(),
        "counts": [{"split": k[0], "role": k[1], "source": k[2], "n": v} for k, v in sorted(counts.items())],
        "crops_per_split": {s: dict(sorted(Counter(r["crop"] for r in rows if r["split"] == s).items())) for s in PRIORITY},
        "near_duplicates_removed": removed, "failed_downloads": errors, "official_plantvillage_test_used": False,
    }
    (out / "data_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(f"{len(rows)} images ready; {sum(removed.values())} near-duplicates removed; {len(errors)} downloads failed")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", choices=["quick", "full"], default="quick")
    build(ap.parse_args().profile)
