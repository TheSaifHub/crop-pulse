"""Same leaf, different conditions: image evidence is frozen, advice follows the sensors."""
from __future__ import annotations

import hashlib

import pytest
from fastapi.testclient import TestClient

from croppulse_api import simulator
from croppulse_api.recommend import recommend

from ..fixtures import jpeg_bytes, leafish_image, make_model_artifacts


@pytest.fixture
def sim_client(app_env):
    make_model_artifacts(app_env / "artifacts", threshold=0.0)
    from croppulse_api.main import create_app

    with TestClient(create_app()) as c:
        yield c


def test_scores_and_heatmap_survive_scenario_change_and_snapshot_stays_intact(sim_client):
    c = sim_client
    state = c.app.state.cp
    simulator.tick(state)
    scan = c.post("/api/scans", files={"file": ("a.jpg", jpeg_bytes(leafish_image()), "image/jpeg")}, data={"plot_id": "gh-a"}).json()
    assert scan["snapshot"]["source"] == "simulated" and scan["snapshot"]["scenario"] == "normal"
    original_snapshot = scan["snapshot"]
    cam = c.post(f"/api/scans/{scan['id']}/gradcam").json()["gradcam"]
    cam_hash = hashlib.sha256(c.get(cam["heatmap_url"]).content).hexdigest()

    c.post("/api/simulator/scenario", json={"plot_id": "gh-a", "scenario": "high_humidity"})
    for _ in range(3):
        simulator.tick(state)
    live = c.get("/api/compare/live", params={"scan_id": scan["id"]}).json()
    assert live["before"]["id"] == original_snapshot["id"]
    assert any(r["rule"] == "high_humidity" and r["active"] for r in live["current"]["rules"])
    assert live["current"]["recommendation"]["priority"] > live["before"]["recommendation"]["priority"]
    assert any(i["source"] == "sensor" for i in live["current"]["recommendation"]["checklist"])

    saved = c.post("/api/comparisons", json={"scan_id": scan["id"]}).json()
    assert saved["before"]["id"] == original_snapshot["id"]
    assert saved["after"]["scenario"] == "high_humidity" and saved["after"]["taken_at"] > saved["before"]["taken_at"]

    # Restore normal and save again: earlier comparison and snapshot unchanged.
    c.post("/api/simulator/scenario", json={"plot_id": "gh-a", "scenario": "normal"})
    for _ in range(3):
        simulator.tick(state)
    again = c.get(f"/api/comparisons/{saved['id']}").json()
    assert again == saved
    after_scan = c.get(f"/api/scans/{scan['id']}").json()
    assert after_scan["scores"] == scan["scores"] and after_scan["review_status"] == scan["review_status"]
    assert after_scan["snapshot"] == original_snapshot
    assert hashlib.sha256(c.get(cam["heatmap_url"]).content).hexdigest() == cam_hash


def test_comparison_survives_restart(app_env):
    make_model_artifacts(app_env / "artifacts")
    from croppulse_api.main import create_app

    with TestClient(create_app()) as c:
        simulator.tick(c.app.state.cp)
        sid = c.post("/api/scans", files={"file": ("a.jpg", jpeg_bytes(leafish_image()), "image/jpeg")}).json()["id"]
        cid = c.post("/api/comparisons", json={"scan_id": sid}).json()["id"]
    with TestClient(create_app()) as c:
        assert c.get(f"/api/comparisons/{cid}").status_code == 200
        assert len(c.get("/api/comparisons", params={"scan_id": sid}).json()["comparisons"]) == 1


LIVE = {"freshness": "live", "age_s": 1.0}
HUM_ACTIVE = {"rule": "high_humidity", "title": "High humidity", "active": True, "threshold": 85.0, "unit": "%",
              "comparator": ">=", "required": 3, "last_value": 91.0}


def test_recommendation_combines_both_reasons_when_both_flag():
    scan = {"predicted_label": "Late blight", "review_status": "accepted", "top_score": 0.99, "review_threshold": 0.9}
    r = recommend(scan, {**LIVE, "rules": [HUM_ACTIVE]}, "Greenhouse A")
    assert r["level"] == "inspect_first" and "Greenhouse A first" in r["headline"]
    assert {x["source"] for x in r["reasons"]} == {"photo", "sensor"}


def test_recommendation_levels_and_no_treatment_advice():
    healthy = {"predicted_label": "Healthy", "review_status": "accepted", "top_score": 0.99, "review_threshold": 0.9}
    assert recommend(healthy, {**LIVE, "rules": []}, "A")["level"] == "routine"
    unsure = {**healthy, "review_status": "needs_review", "top_score": 0.6}
    r = recommend(unsure, {**LIVE, "rules": []}, "A")
    assert r["level"] == "inspect" and any(c["id"] == "retake" for c in r["checklist"])
    stale = recommend(healthy, {"freshness": "stale", "age_s": 40, "rules": [HUM_ACTIVE]}, "A")
    assert stale["level"] == "unknown" and not stale["environment_known"]
    assert not any(c["source"] == "sensor" for c in stale["checklist"])  # stale rules are not trusted
    text = " ".join(c["text"] for rr in (r, stale) for c in rr["checklist"]).lower()
    for banned in ("pesticide", "fungicide", "spray", "dose", "apply", "irrigate now"):
        assert banned not in text
