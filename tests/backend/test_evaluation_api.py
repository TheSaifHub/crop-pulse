"""Evaluation endpoints: honest empty state, examples, and real results integrity."""
from __future__ import annotations

import json

import pytest

from croppulse_ml.paths import ProfilePaths

from ..conftest import real_artifacts_dir


def test_missing_results_show_exact_command(client):
    r = client.get("/api/evaluation").json()
    assert r["status"] == "missing"
    assert r["command"] == ".\\prepare.ps1 -Profile quick"


def test_examples_come_from_prediction_file(app_env, client):
    ev = app_env / "artifacts" / "eval"
    ev.mkdir(parents=True)
    (ev / "results.json").write_text(json.dumps({"primary_split": "pilot_test", "models": {"simple_cnn": {}}}))
    rows = [
        {"sample_id": "pv-a", "reference": "Late blight", "predicted": "Early blight", "top_score": 0.7, "accepted": False, "probs": [0, 0.7, 0.3, 0]},
        {"sample_id": "pv-b", "reference": "Late blight", "predicted": "Early blight", "top_score": 0.9, "accepted": True, "probs": [0, 0.9, 0.1, 0]},
        {"sample_id": "pv-c", "reference": "Healthy", "predicted": "Healthy", "top_score": 0.99, "accepted": True, "probs": [0.99, 0, 0, 0.01]},
    ]
    (ev / "predictions_simple_cnn_pilot_test.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    r = client.get("/api/evaluation/examples", params={"arch": "simple_cnn", "reference": "Late blight", "predicted": "Early blight"}).json()
    assert r["total"] == 2 and [e["sample_id"] for e in r["examples"]] == ["pv-b", "pv-a"]  # most confident mistakes first
    assert client.get("/api/evaluation/images/pv-zzz").status_code == 404


@pytest.mark.real_model
def test_real_results_are_measured_and_consistent():
    paths = ProfilePaths("quick", real_artifacts_dir("quick"))
    f = paths.eval_dir / "results.json"
    if not f.exists():
        pytest.skip("no real evaluation yet")
    res = json.loads(f.read_text(encoding="utf-8"))
    split = res["primary_split"]
    assert split == "pilot_test" and res["pilot"] is True
    ns = {a: m["splits"][split]["metrics"]["n"] for a, m in res["models"].items()}
    assert len(set(ns.values())) == 1, "both models must be scored on the same examples"
    for arch, m in res["models"].items():
        s = m["splits"][split]
        assert s["serving_consistency_max_abs_diff"] < 1e-4
        assert s["latency"]["batch_size"] == 1 and s["latency"]["samples"] >= 100
        assert s["latency"]["p95_ms"] >= s["latency"]["median_ms"] > 0
        assert sum(map(sum, s["metrics"]["confusion_matrix"])) == s["metrics"]["n"]
        lines = (paths.eval_dir / s["predictions_file"]).read_text(encoding="utf-8").splitlines()
        assert len(lines) == s["metrics"]["n"]
    assert sum(m["served"] for m in res["models"].values()) == 1
