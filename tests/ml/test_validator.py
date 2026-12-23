"""Input validator: decision logic, data independence and the real artifact (when present)."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pytest
from PIL import Image, ImageFilter

from croppulse_ml.validator import data as vd
from croppulse_ml.validator.runtime import FILE_NAME, IncompatibleValidator, InputValidator, decide, quality_measures, quality_problems

from ..conftest import real_artifacts_dir
from ..fixtures import leafish_image, make_model_artifacts, make_validator

T = {"supported": 0.6, "distance": 0.3, "other_leaf": 0.7, "not_leaf": 0.7}


@pytest.mark.parametrize("probs,dist,problems,state,stage", [
    ([.9, .02, .02, .03, .03], .1, [], "supported", "complete"),
    ([.9, .02, .02, .03, .03], .1, ["blurred"], "poor_quality", "quality"),
    ([.02, .02, .02, .9, .04], .1, [], "unsupported_crop", "crop"),
    ([.02, .02, .02, .04, .9], .1, [], "invalid_image", "leaf"),
    ([.9, .02, .02, .03, .03], .5, [], "unable_to_verify", "domain"),
    ([.2, .7, .05, .03, .02], .1, [], "unable_to_verify", "domain"),
    ([.2, .1, .1, .4, .2], .1, [], "unable_to_verify", "uncertainty"),
])
def test_decision_order(probs, dist, problems, state, stage):
    got = decide(np.array(probs), dist, problems, T)
    assert got[:2] == (state, stage) and (got[2] or state == "supported")


def test_quality_measures_react_to_degradation():
    img = Image.effect_noise((224, 224), 60).convert("RGB")
    q = quality_measures(img)
    limits = {"sharpness_min": q["sharpness"] / 2, "contrast_min": q["contrast"] / 4, "brightness_min": 40, "brightness_max": 220}
    assert quality_problems(q, limits) == []
    assert "blurred" in " ".join(quality_problems(quality_measures(img.filter(ImageFilter.GaussianBlur(4))), limits))
    assert "dark" in " ".join(quality_problems(quality_measures(img.point(lambda v: v // 10)), limits))
    assert "overexposed" in " ".join(quality_problems(quality_measures(Image.new("RGB", (224, 224), "white")), limits))


def test_near_duplicates_are_removed_from_the_less_independent_split(tmp_path, monkeypatch):
    monkeypatch.setattr(vd, "raw_dir", lambda: tmp_path)
    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 255, (12, 12, 3), dtype=np.uint8)).resize((200, 200), Image.BICUBIC)
    other = Image.fromarray(rng.integers(0, 255, (12, 12, 3), dtype=np.uint8)).resize((200, 200), Image.BICUBIC)
    (tmp_path / "plantdoc").mkdir()
    rows = []
    for name, im, split in (("a.png", img, "test"), ("flipped.png", img.transpose(Image.FLIP_LEFT_RIGHT), "train"), ("b.png", other, "train")):
        im.save(tmp_path / "plantdoc" / name)
        rows.append(vd._row(split, "other_leaf", "plantdoc", "potato", "x", name))
    kept, removed = vd.drop_duplicates(rows, {r["sample_id"]: vd._hashes(r) for r in rows})
    assert sorted(r["path"] for r in kept) == ["a.png", "b.png"] and removed == {"plantdoc/train": 1}


def test_validator_file_is_checked(tmp_path):
    models = make_model_artifacts(tmp_path)
    path = make_validator(models)
    r = InputValidator.load(path).validate(leafish_image())
    assert r.accepted and r.ms > 0
    path.write_bytes(b"junk")
    with pytest.raises(IncompatibleValidator):
        InputValidator.load(path)
    with pytest.raises(FileNotFoundError):
        InputValidator.load(tmp_path / "none.pt")


def _real_manifest():
    if not (vd.validator_dir("quick") / "manifest.csv").exists():
        pytest.skip("validator data not prepared")
    return vd.load_manifest("quick")


def test_real_splits_are_independent():
    rows = _real_manifest()
    crops, groups, shas = defaultdict(set), defaultdict(set), defaultdict(set)
    for r in rows:
        crops[r["crop"]].add(r["split"])
        shas[r["sha256"]].add(r["split"])
        if r["leaf_group"]:
            groups[r["leaf_group"]].add(r["split"])
    for crop in vd.TEST_ONLY_CROPS:
        assert crops[crop] == {"test"}, crop
    for crop in vd.VAL_ONLY_CROPS:
        assert crops[crop] == {"val"}, crop
    assert all(len(s) == 1 for s in shas.values()) and all(len(s) == 1 for s in groups.values())
    objects = defaultdict(set)
    for r in rows:
        if r["crop"] == "object":
            objects[r["condition"]].add(r["split"])
    assert all(len(s) == 1 for s in objects.values())
    meta = vd.image_cache().parent / "meta" / "color_test.txt"
    if meta.exists():
        official = set(meta.read_text(encoding="utf-8").split("\n"))
        assert not official & {r["path"] for r in rows if r["source"] == "plantvillage"}


@pytest.mark.real_model
def test_real_validator_rejects_synthetic_non_leaves():
    path = real_artifacts_dir("quick") / "models" / FILE_NAME
    if not path.exists():
        pytest.skip("no trained validator")
    v = InputValidator.load(path)
    noise = Image.effect_noise((400, 300), 80).convert("RGB")
    for img in (noise, Image.new("RGB", (400, 300), (30, 90, 200)), Image.linear_gradient("L").resize((400, 400)).convert("RGB")):
        assert not v.validate(img).accepted
