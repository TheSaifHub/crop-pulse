"""Known-answer tests for the research statistics."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest
from PIL import Image, ImageDraw

from croppulse_ml import research as R

from ..conftest import real_artifacts_dir


def test_mcnemar_exact_known_values():
    y = np.zeros(20, int)
    # A right on 9 images B gets wrong, B right on 1 image A gets wrong, both right on 10.
    pa = np.array([0] * 9 + [1] + [0] * 10)
    pb = np.array([1] * 9 + [0] + [0] * 10)
    m = R.mcnemar_exact(y, pa, pb, "a", "b")
    assert (m["only_a"], m["only_b"], m["both_correct"], m["both_wrong"]) == (9, 1, 10, 0)
    expected = 2 * (math.comb(10, 0) + math.comb(10, 1)) / 2 ** 10  # 0.021484375
    assert m["p_value"] == pytest.approx(expected)
    same = R.mcnemar_exact(y, pa, pa, "a", "b")
    assert same["p_value"] == 1.0 and same["discordant"] == 0


def test_group_bootstrap_resamples_whole_groups():
    # Two groups: one all-correct, one all-wrong. Accuracy per resample can only be 0, 0.5 (weighted) or 1.
    y = np.array([0, 0, 0, 1])
    pred = np.array([0, 0, 0, 0])  # group g1 (3 images) correct, g2 (1 image) wrong
    out = R.group_bootstrap(y, {"m": pred}, ["g1", "g1", "g1", "g2"], n=300)
    ci = out["models"]["m"]["accuracy"]
    assert ci["point"] == pytest.approx(0.75)
    assert ci["lo"] in (0.0, 0.75) and ci["hi"] == 1.0  # only whole-group outcomes are possible
    assert "2 groups" in out["unit"]


def test_risk_coverage_perfect_ordering_matches_oracle():
    y = np.array([0, 0, 1, 1])
    # Confident on the two correct ones, unconfident on the two mistakes.
    probs = np.array([[0.99, 0.01], [0.95, 0.05], [0.6, 0.4], [0.55, 0.45]])
    rc = R.risk_coverage(y, probs, threshold=0.9)
    assert rc["aurc"] == pytest.approx(rc["oracle_aurc"])
    assert rc["error_at_full_coverage"] == pytest.approx(0.5)
    assert rc["served_threshold"]["coverage"] == 0.5 and rc["served_threshold"]["accepted_error"] == 0.0
    assert rc["curve"][-1]["coverage"] == 1.0


def test_temperature_scaling_recovers_known_temperature():
    rng = np.random.default_rng(0)
    n, k, t_true = 4000, 4, 2.5
    z_true = rng.normal(0, 2.0, (n, k))
    y = np.array([rng.choice(k, p=p) for p in R.softmax(z_true)])
    z_over = z_true * t_true  # over-confident logits: true model is softmax(z/T)
    assert R.fit_temperature(z_over, y) == pytest.approx(t_true, rel=0.12)


def test_ece_zero_for_perfectly_calibrated_bins():
    y = np.array([0] * 8 + [1] * 2)
    probs = np.tile([0.8, 0.2], (10, 1))  # confidence 0.8, accuracy 0.8
    ece, bins = R.reliability(y, probs)
    assert ece == pytest.approx(0.0, abs=1e-9) and bins[0]["count"] == 10


def test_leaf_mask_finds_leaf_and_ignores_shadow():
    img = Image.new("RGB", (224, 224), (128, 128, 130))
    d = ImageDraw.Draw(img)
    d.rectangle([150, 20, 215, 210], fill=(60, 60, 62))          # grey shadow: same chromaticity as background
    d.ellipse([40, 40, 170, 190], fill=(70, 140, 60))            # green leaf
    d.ellipse([90, 90, 120, 120], fill=(110, 80, 40))            # brown lesion inside the leaf
    m = R.leaf_mask(img)
    yy, xx = np.mgrid[:224, :224]
    leaf = ((xx - 105) / 65) ** 2 + ((yy - 115) / 75) ** 2 <= 1
    iou = (m & leaf).sum() / (m | leaf).sum()
    assert iou > 0.9
    assert m[100:110, 100:110].all()          # lesion is part of the leaf (hole filled / brown kept)
    assert not m[200, 200]                    # shadow stays background


def test_perturbations_preserve_image_mode():
    img = Image.new("RGB", (64, 48), (90, 150, 70))
    rng = np.random.default_rng(0)
    for name, fn in R.perturbations().items():
        out = fn(img, rng)
        assert out.mode == "RGB", name


@pytest.mark.real_model
def test_real_research_matches_results():
    art = real_artifacts_dir("quick")
    rp, sp = art / "eval" / "research.json", art / "eval" / "results.json"
    if not rp.exists():
        pytest.skip("research not generated")
    r, s = json.loads(rp.read_text(encoding="utf-8")), json.loads(sp.read_text(encoding="utf-8"))
    for arch, run in r["run_ids"].items():
        assert s["models"][arch]["run_id"] == run, "research must describe the evaluated checkpoints"
        acc = s["models"][arch]["splits"][r["split"]]["metrics"]["accuracy"]
        assert r["bootstrap"]["models"][arch]["accuracy"]["point"] == pytest.approx(acc)
        assert r["bootstrap"]["models"][arch]["accuracy"]["lo"] <= acc <= r["bootstrap"]["models"][arch]["accuracy"]["hi"]
        sel = s["models"][arch]["splits"][r["split"]]["selective"]
        assert r["risk_coverage"][arch]["served_threshold"]["coverage"] == pytest.approx(sel["coverage"])
    m = r["mcnemar"]
    assert m["both_correct"] + m["both_wrong"] + m["only_a"] + m["only_b"] == r["n"]
