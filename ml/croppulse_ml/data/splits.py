"""Leakage-safe, group-aware split assignment (seed 42).

Order of reservation, per class, over *physical-leaf groups*:

1. ``official_test`` — the published PlantVillage test partition, kept untouched.
   It is only downloaded and scored by the full profile's final evaluation.
2. ``demo`` — two leaf groups per class reserved from the published *training*
   partition before any fitting, chosen by seeded shuffle (never by model output).
3. ``pilot_test`` — an independent pilot evaluation subset of training-partition
   groups (~12% of images) used for all pilot/quick results.
4. ``val`` — validation groups (~15%) used for checkpoint selection, the review
   threshold and temperature scaling.
5. ``train`` — the remaining groups.

The quick profile takes a seeded, balanced subset of groups *within* each of these
splits, so quick and full results never share a leaf across roles.
"""
from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass

from ..labels import SOURCE_LABELS
from .plantvillage import Record

SEED = 42
DEMO_GROUPS_PER_CLASS = 2
PILOT_FRACTION = 0.12
VAL_FRACTION = 0.15
QUICK_TARGETS = {"train": 100, "val": 25, "pilot_test": 50}


@dataclass
class Assignment:
    split: dict[str, str]  # relpath -> split
    quarantine_reason: dict[str, str]  # relpath -> reason
    report: dict


def _groups_by_class(records: list[Record]) -> dict[str, dict[str, list[Record]]]:
    out: dict[str, dict[str, list[Record]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        out[r.source_label][r.leaf_group].append(r)
    return out


def assign_splits(records: list[Record], seed: int = SEED) -> Assignment:
    split: dict[str, str] = {}
    quarantine: dict[str, str] = {}

    # --- audit: physical-leaf groups shared by the published train and test lists
    partitions_of_group: dict[str, set[str]] = defaultdict(set)
    for r in records:
        partitions_of_group[r.leaf_group].add(r.official_partition)
    cross_groups = {g for g, parts in partitions_of_group.items() if len(parts) > 1}

    for r in records:
        if r.official_partition == "test":
            split[r.relpath] = "official_test"
        elif r.leaf_group in cross_groups:
            # Keep the published test set intact; drop the training-side copy.
            split[r.relpath] = "quarantined"
            quarantine[r.relpath] = "leaf group also present in published test partition"

    train_records = [r for r in records if r.relpath not in split]
    by_class = _groups_by_class(train_records)
    rng = random.Random(seed)
    per_class_report = {}
    for cls in SOURCE_LABELS:
        groups = sorted(by_class.get(cls, {}).keys())
        rng.shuffle(groups)
        total = sum(len(by_class[cls][g]) for g in groups)
        # Prefer mapped (identifiable) leaves for the demonstration tray, still seeded.
        mapped = [g for g in groups if not g.startswith("unmapped::")]
        demo_groups = (mapped or groups)[:DEMO_GROUPS_PER_CLASS]
        rest = [g for g in groups if g not in demo_groups]
        counts = {"demo": 0, "pilot_test": 0, "val": 0, "train": 0}
        for g in demo_groups:
            for r in by_class[cls][g]:
                split[r.relpath] = "demo"
                counts["demo"] += 1
        pilot_target, val_target = PILOT_FRACTION * total, VAL_FRACTION * total
        for g in rest:
            members = by_class[cls][g]
            if counts["pilot_test"] < pilot_target:
                name = "pilot_test"
            elif counts["val"] < val_target:
                name = "val"
            else:
                name = "train"
            for r in members:
                split[r.relpath] = name
            counts[name] += len(members)
        per_class_report[cls] = {"groups": len(groups), "images": total, **counts}

    status_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in records:
        status_counts[r.source_label][r.leaf_status] += 1
    report = {
        "seed": seed,
        "published_train_test_shared_groups": len(cross_groups),
        "quarantined_images": len(quarantine),
        "per_class": per_class_report,
        "leaf_id_status": {k: dict(v) for k, v in status_counts.items()},
        "policy": {
            "unmapped_leaf_ids": "each distinct photo identifier is its own group (never one shared 'unknown' group)",
            "demo": f"{DEMO_GROUPS_PER_CLASS} seeded leaf groups per class from the published training partition",
            "pilot_fraction": PILOT_FRACTION,
            "val_fraction": VAL_FRACTION,
        },
    }
    return Assignment(split=split, quarantine_reason=quarantine, report=report)


def quick_subset(records: list[Record], assignment: Assignment, seed: int = SEED) -> dict[str, str]:
    """Balanced, group-preserving quick-profile subset: relpath -> split.

    The official test partition is excluded from the quick profile entirely.
    Demo groups are included (only their tray images are downloaded later).
    """
    rng = random.Random(seed + 1)
    chosen: dict[str, str] = {}
    by_split_class: dict[tuple[str, str], dict[str, list[Record]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        s = assignment.split.get(r.relpath)
        if s in ("train", "val", "pilot_test", "demo"):
            by_split_class[(s, r.source_label)][r.leaf_group].append(r)
    for cls in SOURCE_LABELS:
        for r_list in by_split_class[("demo", cls)].values():
            for r in r_list:
                chosen[r.relpath] = "demo"
        for s, target in QUICK_TARGETS.items():
            groups = sorted(by_split_class[(s, cls)].keys())
            rng.shuffle(groups)
            n = 0
            for g in groups:
                if n >= target:
                    break
                for r in by_split_class[(s, cls)][g]:
                    chosen[r.relpath] = s
                n += len(by_split_class[(s, cls)][g])
    return chosen


def tray_picks(records: list[Record], split_of: dict[str, str], seed: int = SEED) -> list[Record]:
    """One image per demo leaf group (2 per class), chosen by seeded shuffle."""
    rng = random.Random(seed + 2)
    groups: dict[str, list[Record]] = defaultdict(list)
    for r in records:
        if split_of.get(r.relpath) == "demo":
            groups[r.leaf_group].append(r)
    picks = []
    for g in sorted(groups):
        members = sorted(groups[g], key=lambda r: r.relpath)
        picks.append(members[rng.randrange(len(members))])
    return sorted(picks, key=lambda r: (SOURCE_LABELS.index(r.source_label), r.leaf_group))
