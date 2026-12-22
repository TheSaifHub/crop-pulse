"""Telemetry API, simulator, staleness, duplicates and stream isolation."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from croppulse_api import simulator


def now_iso(delta_s: float = 0) -> str:
    return (datetime.now(timezone.utc) + timedelta(seconds=delta_s)).isoformat()


@pytest.fixture
def device_client(app_env, monkeypatch):
    monkeypatch.setenv("CROPPULSE_SENSOR_SOURCE", "device")
    from croppulse_api.main import create_app

    with TestClient(create_app()) as c:
        yield c


def post(c, rh, event, device="field-1", plot="gh-a", ts=None, **extra):
    body = {"plot_id": plot, "device_id": device, "event_id": event, "timestamp": ts or now_iso(),
            "temperature_c": 24.0, "humidity_pct": rh, "soil_moisture_pct": 40.0, **extra}
    return c.post("/api/telemetry", json=body)


def gh_a(c):
    return next(p for p in c.get("/api/plots").json()["plots"] if p["id"] == "gh-a")


def test_alert_lifecycle_via_http(device_client):
    c = device_client
    for i, rh in enumerate([88, 89]):
        assert post(c, rh, f"e{i}").status_code == 201
    p = gh_a(c)
    hum = next(r for r in p["rules"] if r["rule"] == "high_humidity")
    assert hum["count"] == 2 and not hum["active"] and not p["active_alerts"]
    post(c, 90, "e2")
    p = gh_a(c)
    assert len(p["active_alerts"]) == 1
    alert = p["active_alerts"][0]
    assert [t["value"] for t in alert["trigger_values"]] == [88, 89, 90]
    assert alert["threshold"] == 85 and alert["unit"] == "%"
    for i in range(3, 6):
        post(c, 92, f"e{i}")
    assert len(c.get("/api/alerts").json()["alerts"]) == 1  # no repeated alerts while active
    # acknowledge is not resolve
    ack = c.post(f"/api/alerts/{alert['id']}/ack").json()
    assert ack["acknowledged_at"] and ack["status"] == "active"
    for i in range(6, 9):
        post(c, 70, f"e{i}")
    a = c.get("/api/alerts").json()["alerts"][0]
    assert a["status"] == "resolved" and a["resolved_at"]
    assert gh_a(c)["active_alerts"] == []


def test_duplicate_events_are_ignored(device_client):
    c = device_client
    assert post(c, 88, "same").status_code == 201
    r = post(c, 88, "same")
    assert r.status_code == 200 and r.json()["duplicate"] is True
    post(c, 88, "x2")
    hum = next(r for r in gh_a(c)["rules"] if r["rule"] == "high_humidity")
    assert hum["count"] == 2  # duplicate did not count twice
    assert len(c.get("/api/plots/gh-a/readings").json()["readings"]) == 2


def test_validation_and_isolation(device_client):
    c = device_client
    assert post(c, 120, "bad").status_code == 422
    assert c.post("/api/telemetry", json={"plot_id": "gh-a", "device_id": "d-1", "event_id": "n",
                                          "timestamp": "2026-12-22T10:00:00"}).status_code == 422  # naive + no values
    assert c.post("/api/telemetry", json={"plot_id": "gh-a", "device_id": "d-1", "event_id": "n2", "timestamp": now_iso(),
                                          "temperature_c": None, "humidity_pct": None, "soil_moisture_pct": None}).status_code == 422
    assert post(c, 70, "f", ts=now_iso(3600)).status_code == 422  # future clock
    assert post(c, 70, "s", device="sim-gh-a-node").status_code == 409  # simulator ids reserved
    post(c, 70, "p1", device="field-9", plot="gh-a")
    assert post(c, 70, "p2", device="field-9", plot="gh-b").status_code == 409


def test_missing_values_stay_missing(device_client):
    c = device_client
    r = c.post("/api/telemetry", json={"plot_id": "gh-a", "device_id": "rh-only", "event_id": "1",
                                       "timestamp": now_iso(), "humidity_pct": 70})
    assert r.status_code == 201
    latest = gh_a(c)["latest"]
    assert latest["soil_moisture_pct"] is None and latest["temperature_c"] is None


def test_stale_and_no_data(device_client):
    c = device_client
    assert gh_a(c)["freshness"] == "none"
    assert gh_a(c)["recommendation"]["level"] == "unknown"
    post(c, 70, "old", ts=now_iso(-60))
    p = gh_a(c)
    assert p["freshness"] == "stale" and p["age_s"] >= 59
    assert "unknown" in p["recommendation"]["headline"].lower()
    post(c, 70, "fresh")
    assert gh_a(c)["freshness"] == "live"


def test_simulated_and_device_streams_are_isolated(app_env):
    from croppulse_api.main import create_app

    with TestClient(create_app()) as c:  # simulated source (simulator task disabled in tests)
        state = c.app.state.cp
        simulator.tick(state)
        post(c, 99, "dev-1")  # a device reading for the same plot
        p = gh_a(c)
        assert p["source"] == "simulated" and p["latest"]["device_id"] == "sim-gh-a-node"
        readings = c.get("/api/plots/gh-a/readings").json()["readings"]
        assert all(r["source"] == "simulated" for r in readings)


def test_simulator_is_deterministic_and_high_humidity_alerts_on_third_reading(app_env):
    assert simulator.simulated_values("gh-a", "normal", 5) == simulator.simulated_values("gh-a", "normal", 5)
    assert simulator.simulated_values("gh-a", "disconnected", 0) is None
    from croppulse_api.main import create_app

    with TestClient(create_app()) as c:
        state = c.app.state.cp
        simulator.tick(state)
        assert gh_a(c)["latest"]["humidity_pct"] == pytest.approx(65, abs=4)
        c.post("/api/simulator/scenario", json={"plot_id": "gh-a", "scenario": "high_humidity"})
        counts = []
        for _ in range(3):
            simulator.tick(state)
            p = gh_a(c)
            counts.append((next(r for r in p["rules"] if r["rule"] == "high_humidity")["count"], len(p["active_alerts"])))
        assert counts == [(1, 0), (2, 0), (3, 1)]
        gh_b = next(p for p in c.get("/api/plots").json()["plots"] if p["id"] == "gh-b")
        assert gh_b["scenario"] == "normal" and not gh_b["active_alerts"]
        # Restore normal: clears after three readings
        c.post("/api/simulator/scenario", json={"plot_id": "gh-a", "scenario": "normal"})
        for _ in range(3):
            simulator.tick(state)
        assert gh_a(c)["active_alerts"] == []
        # Disconnected -> no new readings
        c.post("/api/simulator/scenario", json={"plot_id": "gh-a", "scenario": "disconnected"})
        n = len(c.get("/api/plots/gh-a/readings").json()["readings"])
        simulator.tick(state)
        assert len(c.get("/api/plots/gh-a/readings").json()["readings"]) == n
        # Reset keeps nothing simulated
        out = c.post("/api/simulator/reset").json()
        assert out["readings_removed"] > 0
        assert gh_a(c)["freshness"] == "none" and gh_a(c)["scenario"] == "normal"


def test_stream_endpoint_is_registered(client):
    routes = {getattr(r, "path", "") for r in client.app.routes}
    assert "/api/stream" in routes
