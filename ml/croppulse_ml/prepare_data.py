"""Data preparation: ``python -m croppulse_ml.prepare_data --profile quick``.

Steps (all resumable): pin revisions -> fetch split lists + leaf map -> assign
group-aware splits -> select the profile subset -> fetch/import only the needed
images -> hash and audit (group overlap, exact duplicates) -> write manifest,
data report and the demonstration tray.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from .data.download import fetch_from_github, import_from_directory, import_from_zip
from .data.plantvillage import fetch_metadata, load_records, resolve_revisions
from .data.splits import SEED, assign_splits, quick_subset, tray_picks
from .labels import SOURCE_LABELS, display, index_of
from .paths import ProfilePaths, repo_root

PROTECTION_ORDER = ["official_test", "pilot_test", "demo", "val", "train"]
MANIFEST_FIELDS = [
    "sample_id", "split", "source_label", "label_index", "display_label", "relpath",
    "leaf_group", "leaf_status", "official_partition", "sha256", "bytes", "tray", "note",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def sample_id_for(relpath: str) -> str:
    return "pv-" + hashlib.sha1(relpath.encode("utf-8")).hexdigest()[:12]


def log(msg: str) -> None:
    print(f"[prepare-data] {msg}", flush=True)


def recovery_help(profile: str) -> str:
    return (
        "Recovery options (re-running resumes where it stopped):\n"
        f"  .\\prepare.ps1 -Profile {profile}                         # retry the download\n"
        f"  .\\prepare.ps1 -Profile {profile} -LocalDir 'D:\\path\\to\\PlantVillage-Dataset'   # extracted copy with raw\\color\\...\n"
        f"  .\\prepare.ps1 -Profile {profile} -Zip 'D:\\path\\to\\data.zip'                    # official HF data.zip\n"
        f"  .venv\\Scripts\\python -m croppulse_ml.prepare_data --profile {profile} --local-dir <dir>"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", choices=["quick", "full"], default="quick")
    ap.add_argument("--source", choices=["auto", "github", "local", "zip"], default="auto")
    ap.add_argument("--local-dir", type=Path)
    ap.add_argument("--zip", type=Path)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    t0 = time.time()

    root = repo_root()
    paths = ProfilePaths(args.profile)
    meta_dir = root / "data" / "raw" / "plantvillage" / "meta"
    cache = root / "data" / "raw" / "plantvillage" / "images"
    paths.data_dir.mkdir(parents=True, exist_ok=True)

    offline_meta = (meta_dir / "revisions.json").exists()
    try:
        revisions = resolve_revisions(meta_dir)
        meta_files = fetch_metadata(meta_dir, revisions)
    except Exception as exc:  # noqa: BLE001
        log(f"Could not obtain split/leaf metadata: {exc}")
        log("The split lists and leaf map are needed even with a local dataset. Connect once and re-run.")
        print(recovery_help(args.profile))
        return 2
    log(f"Hugging Face revision {revisions['huggingface']['sha'][:12]} | GitHub revision {str(revisions['github']['sha'])[:12]}"
        + (" (cached)" if offline_meta else ""))

    records = load_records(meta_files)
    assignment = assign_splits(records, SEED)
    if args.profile == "quick":
        chosen = quick_subset(records, assignment, SEED)
    else:
        chosen = {r.relpath: assignment.split[r.relpath] for r in records if assignment.split[r.relpath] != "quarantined"}
    by_rel = {r.relpath: r for r in records}
    tray = tray_picks(records, chosen, SEED)
    tray_set = {r.relpath for r in tray}
    needed = sorted([rel for rel, s in chosen.items() if s != "demo"] + list(tray_set))
    log(f"{len(needed)} images needed for the {args.profile} profile ({len(tray_set)} demo tray images)")

    source = args.source
    if source == "auto":
        source = "local" if args.local_dir else "zip" if args.zip else "github"
    if source == "local":
        if not args.local_dir or not args.local_dir.exists():
            log("--local-dir is missing or does not exist")
            return 2
        errors = import_from_directory(needed, cache, args.local_dir)
    elif source == "zip":
        if not args.zip or not args.zip.exists():
            log("--zip is missing or does not exist")
            return 2
        errors = import_from_zip(needed, cache, args.zip)
    else:
        def progress(done: int, total: int) -> None:
            log(f"  downloaded {done}/{total}")
        try:
            errors = fetch_from_github(needed, cache, revisions, workers=args.workers, progress=progress)
        except Exception as exc:  # noqa: BLE001
            log(f"Sample download failed before the batch started: {exc}")
            print(recovery_help(args.profile))
            return 3
    if errors:
        log(f"{len(errors)} files could not be obtained; first: {next(iter(errors.items()))}")
        if len(errors) > 0.05 * len(needed):
            print(recovery_help(args.profile))
            return 3
        log("Continuing without them (fewer than 5% missing); they are listed in the data report.")

    # ---- hash + duplicate audit
    rows = []
    for rel in needed:
        if rel in errors:
            continue
        rec = by_rel[rel]
        path = cache / rel
        rows.append({
            "sample_id": sample_id_for(rel),
            "split": chosen[rel],
            "source_label": rec.source_label,
            "label_index": index_of(rec.source_label),
            "display_label": display(rec.source_label),
            "relpath": rel,
            "leaf_group": rec.leaf_group,
            "leaf_status": rec.leaf_status,
            "official_partition": rec.official_partition,
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
            "tray": int(rel in tray_set),
            "note": "",
        })
    by_hash: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_hash[row["sha256"]].append(row)
    dup_cross, dup_within = 0, 0
    for group in by_hash.values():
        if len(group) < 2:
            continue
        splits = {r["split"] for r in group}
        if len(splits) == 1:
            dup_within += len(group) - 1
            continue
        keep_split = min(splits, key=PROTECTION_ORDER.index)
        for r in group:
            if r["split"] != keep_split:
                r["note"] = f"exact duplicate of a {keep_split} image (was {r['split']})"
                r["split"] = "quarantined"
                r["tray"] = 0
                dup_cross += 1
    # Group overlap audit across roles (must be zero by construction).
    roles_of_group: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        if r["split"] != "quarantined":
            roles_of_group[r["leaf_group"]].add(r["split"])
    overlapping = sorted(g for g, s in roles_of_group.items() if len(s) > 1)
    if overlapping:
        log(f"LEAKAGE: {len(overlapping)} leaf groups appear in more than one split: {overlapping[:5]}")
        return 4

    with open(paths.manifest, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        for row in sorted(rows, key=lambda r: (PROTECTION_ORDER.index(r["split"]) if r["split"] in PROTECTION_ORDER else 9, r["label_index"], r["relpath"])):
            w.writerow(row)

    # ---- demonstration tray: opaque names, labels stored server-side only
    if paths.tray_dir.exists():
        shutil.rmtree(paths.tray_dir)
    paths.tray_dir.mkdir(parents=True)
    tray_entries = []
    for row in rows:
        if not row["tray"]:
            continue
        tray_id = "tray-" + row["sha256"][:10]
        ext = Path(row["relpath"]).suffix.lower() or ".jpg"
        shutil.copyfile(cache / row["relpath"], paths.tray_dir / f"{tray_id}{ext}")
        tray_entries.append({
            "sample_id": tray_id,
            "file": f"{tray_id}{ext}",
            "source_label": row["source_label"],
            "display_label": row["display_label"],
            "leaf_group": row["leaf_group"],
            "manifest_sample_id": row["sample_id"],
            "sha256": row["sha256"],
        })
    missing_classes = set(SOURCE_LABELS) - {e["source_label"] for e in tray_entries}
    if missing_classes:
        log(f"Demo tray lacks classes: {sorted(missing_classes)}")
        return 5
    (paths.tray_dir / "tray.json").write_text(json.dumps(tray_entries, indent=2), encoding="utf-8")

    counts = Counter((r["split"], r["source_label"]) for r in rows)
    split_counts = {
        s: {display(c): counts.get((s, c), 0) for c in SOURCE_LABELS}
        for s in ["train", "val", "pilot_test", "demo", "official_test", "quarantined"]
    }
    for s in split_counts:
        split_counts[s]["total"] = sum(split_counts[s].values())
    groups_per_split = Counter()
    seen = set()
    for r in rows:
        key = (r["split"], r["leaf_group"])
        if key not in seen:
            seen.add(key)
            groups_per_split[r["split"]] += 1
    fingerprint = hashlib.sha256(
        "\n".join(f"{r['relpath']}|{r['split']}|{r['sha256']}" for r in sorted(rows, key=lambda r: r["relpath"])).encode()
    ).hexdigest()
    report = {
        "profile": args.profile,
        "seed": SEED,
        "source": source,
        "revisions": revisions,
        "dataset_fingerprint": fingerprint,
        "image_format": dict(Counter(Path(r["relpath"]).suffix for r in rows)),
        "downloaded_bytes": sum(int(r["bytes"]) for r in rows),
        "counts": split_counts,
        "leaf_groups_per_split": dict(groups_per_split),
        "tray_images": len(tray_entries),
        "audit": {
            **assignment.report,
            "exact_duplicates_quarantined_across_splits": dup_cross,
            "exact_duplicates_within_same_split": dup_within,
            "group_overlap_between_splits": len(overlapping),
            "missing_files": errors,
            "official_test_used": args.profile == "full",
            "limitations": [
                "Leaf IDs come from the published leaf map; images without an ID are treated as separate leaves, "
                "so two photos of the same unmapped leaf could still fall into different splits.",
                "Exact-duplicate checks only cover the images downloaded for this profile.",
            ],
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    paths.data_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log("Counts per split: " + ", ".join(f"{s}={v['total']}" for s, v in split_counts.items()))
    log(f"Unmapped leaf IDs (singleton groups): "
        + ", ".join(f"{display(c)}={assignment.report['leaf_id_status'].get(c, {}).get('unmapped', 0)}" for c in SOURCE_LABELS))
    log(f"Manifest: {paths.manifest}")
    log(f"Done in {report['elapsed_s']} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
