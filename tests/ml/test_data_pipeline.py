"""Data preparation: label mapping, leaf grouping, leakage-safe splits, import."""
from __future__ import annotations

import csv
import io
import json
from collections import defaultdict

import pytest
from PIL import Image

from croppulse_ml import labels
from croppulse_ml.data.download import import_from_directory, import_from_zip, is_valid_image
from croppulse_ml.data.plantvillage import Record, image_identifier, leaf_group_for, parse_split_file
from croppulse_ml.data.splits import assign_splits, quick_subset, tray_picks
from croppulse_ml.paths import ProfilePaths

from ..conftest import real_artifacts_dir


def test_label_mapping_is_explicit_and_ordered():
    assert labels.SOURCE_LABELS == (
        "Tomato___healthy", "Tomato___Early_blight", "Tomato___Late_blight", "Tomato___Leaf_Mold",
    )
    assert labels.DISPLAY_LABELS == ("Healthy", "Early blight", "Late blight", "Leaf mold")
    assert labels.index_of("Tomato___Leaf_Mold") == 3
    with pytest.raises(KeyError):
        labels.index_of("Tomato___Target_Spot")
    with pytest.raises(ValueError):
        labels.check_label_order(list(reversed(labels.SOURCE_LABELS)))
    labels.check_label_order(list(labels.SOURCE_LABELS))


def test_split_file_keeps_only_supported_color_classes(tmp_path):
    p = tmp_path / "s.txt"
    p.write_text(
        "raw/color/Tomato___healthy/a___RS_HL 1.JPG\n"
        "raw/color/Tomato___Target_Spot/b___X 2.JPG\n"
        "raw/grayscale/Tomato___healthy/c___Y 3.JPG\n"
        "raw/color/Apple___healthy/d___Z 4.JPG\n\n",
        encoding="utf-8",
    )
    assert parse_split_file(p, "train") == [("raw/color/Tomato___healthy/a___RS_HL 1.JPG", "Tomato___healthy")]


def test_leaf_grouping_rules():
    leaf_map = {
        "crnl_l.mold 8782": ["Tomato___Leaf_Mold:::42.0"],
        "rs_hl 6251": ["Soybean___healthy:::398.0", "Tomato___healthy:::7.0"],
        "rs_hl 9999": ["Apple___healthy:::1.0"],
    }
    assert image_identifier("9dd6___Crnl_L.Mold 8782.JPG") == "Crnl_L.Mold 8782"
    assert image_identifier("9dd6___Crnl_L.Mold 8782 copy.jpg") == "Crnl_L.Mold 8782"
    assert leaf_group_for("raw/color/Tomato___Leaf_Mold/9dd6___Crnl_L.Mold 8782.JPG", "Tomato___Leaf_Mold", leaf_map) == (
        "Tomato___Leaf_Mold:::42.0", "mapped")
    # ambiguous key resolved by class
    assert leaf_group_for("raw/color/Tomato___healthy/x___RS_HL 6251.JPG", "Tomato___healthy", leaf_map)[0] == "Tomato___healthy:::7.0"
    # key exists only for another class -> not merged into that leaf
    g, status = leaf_group_for("raw/color/Tomato___healthy/x___RS_HL 9999.JPG", "Tomato___healthy", leaf_map)
    assert status == "class_mismatch" and g.startswith("unmapped::")
    # unknown ids are NOT one big group
    g1, _ = leaf_group_for("raw/color/Tomato___healthy/a___GH_HL 1.JPG", "Tomato___healthy", leaf_map)
    g2, _ = leaf_group_for("raw/color/Tomato___healthy/b___GH_HL 2.JPG", "Tomato___healthy", leaf_map)
    assert g1 != g2


def _synthetic_records(n_groups=60, per_group=3):
    recs = []
    for cls in labels.SOURCE_LABELS:
        for g in range(n_groups):
            for k in range(per_group):
                part = "test" if g % 10 == 0 else "train"
                recs.append(Record(f"raw/color/{cls}/{g}_{k}.JPG", cls, part, f"{cls}:::{g}", "mapped"))
    # one group that appears in both published partitions
    cls = labels.SOURCE_LABELS[1]
    recs.append(Record(f"raw/color/{cls}/x_test.JPG", cls, "test", f"{cls}:::shared", "mapped"))
    recs.append(Record(f"raw/color/{cls}/x_train.JPG", cls, "train", f"{cls}:::shared", "mapped"))
    return recs


def test_split_assignment_has_no_group_leakage_and_preserves_official_test():
    recs = _synthetic_records()
    a = assign_splits(recs, seed=42)
    roles = defaultdict(set)
    for r in recs:
        roles[r.leaf_group].add(a.split[r.relpath])
    assert all(len(s) == 1 or s == {"official_test", "quarantined"} for s in roles.values())
    for r in recs:
        if r.official_partition == "test":
            assert a.split[r.relpath] == "official_test"
    assert a.split["raw/color/Tomato___Early_blight/x_train.JPG"] == "quarantined"
    assert a.report["published_train_test_shared_groups"] == 1
    for cls in labels.SOURCE_LABELS:
        demo_groups = {r.leaf_group for r in recs if r.source_label == cls and a.split[r.relpath] == "demo"}
        assert len(demo_groups) == 2
    # deterministic
    assert assign_splits(recs, seed=42).split == a.split
    assert assign_splits(recs, seed=7).split != a.split


def test_quick_subset_is_balanced_group_preserving_and_excludes_official_test():
    recs = _synthetic_records(n_groups=200)
    a = assign_splits(recs)
    q = quick_subset(recs, a)
    assert all(a.split[rel] == s for rel, s in q.items())
    assert "official_test" not in set(q.values())
    by_split_cls = defaultdict(int)
    for rel, s in q.items():
        cls = rel.split("/")[2]
        by_split_cls[(s, cls)] += 1
    for cls in labels.SOURCE_LABELS:
        assert 100 <= by_split_cls[("train", cls)] < 103
        assert 50 <= by_split_cls[("pilot_test", cls)] < 53
    # whole groups only
    by_rel = {r.relpath: r for r in recs}
    for g in {by_rel[rel].leaf_group for rel in q}:
        members = [r.relpath for r in recs if r.leaf_group == g]
        assert all(m in q for m in members)
    tray = tray_picks(recs, q)
    assert len(tray) == 8 and {r.source_label for r in tray} == set(labels.SOURCE_LABELS)


def _jpeg_bytes():
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (20, 120, 40)).save(buf, "JPEG")
    return buf.getvalue()


def test_local_directory_and_zip_import(tmp_path):
    rel = "raw/color/Tomato___healthy/a___RS_HL 1.JPG"
    src = tmp_path / "local" / "color" / "Tomato___healthy"
    src.mkdir(parents=True)
    (src / "a___RS_HL 1.JPG").write_bytes(_jpeg_bytes())
    cache = tmp_path / "cache"
    assert import_from_directory([rel, "raw/color/Tomato___healthy/missing.JPG"], cache, tmp_path / "local") == {
        "raw/color/Tomato___healthy/missing.JPG": "not found under local directory"}
    assert is_valid_image(cache / rel)

    import zipfile
    zpath = tmp_path / "data.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("PlantVillage/raw/color/Tomato___Leaf_Mold/b___X 2.JPG", _jpeg_bytes())
    cache2 = tmp_path / "cache2"
    rel2 = "raw/color/Tomato___Leaf_Mold/b___X 2.JPG"
    assert import_from_zip([rel2], cache2, zpath) == {}
    assert is_valid_image(cache2 / rel2)


def test_corrupt_cached_file_is_not_valid(tmp_path):
    p = tmp_path / "x.JPG"
    p.write_bytes(_jpeg_bytes()[:40])
    assert not is_valid_image(p)


# ---------------------------------------------------------------- real data checks
@pytest.fixture
def real_manifest():
    paths = ProfilePaths("quick", real_artifacts_dir("quick"))
    if not paths.manifest.exists():
        pytest.skip("quick manifest not prepared (run .\\prepare.ps1 -Profile quick)")
    with open(paths.manifest, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return paths, rows


@pytest.mark.real_model
def test_real_manifest_has_no_leakage(real_manifest):
    paths, rows = real_manifest
    roles = defaultdict(set)
    hashes = defaultdict(set)
    for r in rows:
        if r["split"] == "quarantined":
            continue
        roles[r["leaf_group"]].add(r["split"])
        hashes[r["sha256"]].add(r["split"])
    assert all(len(s) == 1 for s in roles.values()), "a leaf group appears in more than one split"
    assert all(len(s) == 1 for s in hashes.values()), "identical file bytes appear in more than one split"
    assert not any(r["split"] == "official_test" for r in rows), "quick profile must not touch the official test set"
    report = json.loads(paths.data_report.read_text(encoding="utf-8"))
    assert report["seed"] == 42 and report["audit"]["group_overlap_between_splits"] == 0


@pytest.mark.real_model
def test_real_tray_has_every_class_and_opaque_names(real_manifest):
    paths, rows = real_manifest
    tray = json.loads((paths.tray_dir / "tray.json").read_text(encoding="utf-8"))
    assert {t["source_label"] for t in tray} == set(labels.SOURCE_LABELS)
    for t in tray:
        assert t["file"].startswith("tray-") and "Tomato" not in t["file"]
        assert (paths.tray_dir / t["file"]).exists()
    demo_rel = {r["relpath"] for r in rows if r["split"] == "demo"}
    fit_rel = {r["relpath"] for r in rows if r["split"] in ("train", "val", "pilot_test")}
    assert not demo_rel & fit_rel
