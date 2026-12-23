"""Rejected photos never expose disease output, in any endpoint; original records are preserved."""
from __future__ import annotations

import io
import sqlite3
from contextlib import closing

import pypdfium2 as pdfium
import pytest
from fastapi.testclient import TestClient

from croppulse_api import simulator

from ..fixtures import jpeg_bytes, leafish_image, make_model_artifacts, make_tray, make_validator, png_bytes

DISEASES = ("Early blight", "Late blight", "Leaf mold", "Healthy")
FORBIDDEN = {"scores", "predicted_label", "top_score", "review_status", "gradcam", "model", "snapshot", "recommendation"}
CASES = [("other_leaf", "unsupported_crop", "Unsupported crop"), ("not_leaf", "invalid_image", "Invalid image"),
         ("tomato_field", "unable_to_verify", "Unable to verify"), ("tomato_other_condition", "unable_to_verify", "Unable to verify")]


def app_client():
    from croppulse_api.main import create_app

    return TestClient(create_app())


def upload(c, img=None, origin="upload", plot="gh-a"):
    return c.post("/api/scans", files={"file": ("leaf.jpg", jpeg_bytes(img or leafish_image()), "image/jpeg")},
                  data={"plot_id": plot, "origin": origin})


def pdf_text(data: bytes) -> str:
    doc = pdfium.PdfDocument(io.BytesIO(data))
    assert len(doc) == 1
    text = doc[0].get_textpage().get_text_range()
    doc.close()
    return text


def query(app_env, sql):
    with closing(sqlite3.connect(app_env / "data" / "croppulse.db")) as c:
        return c.execute(sql).fetchall()


@pytest.mark.parametrize("origin", ["upload", "camera"])
@pytest.mark.parametrize("role,state,title", CASES)
def test_rejected_photo_has_no_disease_output_anywhere(app_env, role, state, title, origin):
    models = make_model_artifacts(app_env / "artifacts", threshold=0.0)
    make_validator(models, role=role)
    with app_client() as c:
        simulator.tick(c.app.state.cp)
        r = upload(c, origin=origin)
        assert r.status_code == 200
        s = r.json()
        assert s["kind"] == "rejected" and s["validation"]["state"] == state and s["validation"]["title"] == title
        assert "tomato leaves only" in s["validation"]["message"] and s["validation"]["instructions"]
        assert not FORBIDDEN & set(s)
        assert c.get(f"/api/scans/{s['id']}").json() == s
        assert c.get(s["image_url"]).status_code == 200
        for method, url in (("post", f"/api/scans/{s['id']}/gradcam"), ("get", f"/api/scans/{s['id']}/overlay.png"),
                            ("post", f"/api/scans/{s['id']}/reveal")):
            assert getattr(c, method)(url).status_code == 409, url
        assert c.get("/api/compare/live", params={"scan_id": s["id"]}).status_code in (404, 409)
        assert c.post("/api/comparisons", json={"scan_id": s["id"]}).status_code in (404, 409)
        text = pdf_text(c.get(s["report_url"]).content)
        assert title in text and not any(d in text for d in DISEASES)
        hist = c.get("/api/scans").json()["scans"]
        assert [h["id"] for h in hist] == [s["id"]] and not FORBIDDEN & set(hist[0])
        assert c.get("/api/scans", params={"check": state}).json()["scans"] and not c.get("/api/scans", params={"check": "supported"}).json()["scans"]
        plot = c.get("/api/plots").json()["plots"][0]
        assert plot["latest_scan"] is None and not any(x["source"] == "photo" for x in plot["recommendation"]["reasons"])
    assert query(app_env, "SELECT COUNT(*) FROM scans") == [(0,)]


def test_poor_quality_and_out_of_domain_photos(app_env):
    models = make_model_artifacts(app_env / "artifacts")
    make_validator(models, brightness_min=60)
    with app_client() as c:
        s = upload(c, leafish_image().point(lambda v: v // 12)).json()
        assert s["validation"]["state"] == "poor_quality" and "dark" in s["validation"]["reasons"][0]
        assert upload(c).status_code == 201
    make_validator(models, distance=-1.0)
    with app_client() as c:
        s = upload(c).json()
        assert s["validation"]["state"] == "unable_to_verify" and s["validation"]["stage"] == "domain"


def test_supported_photo_and_sample_tray_use_the_same_check(app_env):
    models = make_model_artifacts(app_env / "artifacts")
    make_tray(app_env / "artifacts")
    with app_client() as c:
        s = upload(c).json()
        assert s["kind"] == "scan" and s["validation"]["state"] == "supported" and s["scores"]
        assert "Supported tomato leaf" in pdf_text(c.get(s["report_url"]).content)
    make_validator(models, role="other_leaf")
    with app_client() as c:
        sid = c.get("/api/samples").json()["samples"][0]["sample_id"]
        assert c.post("/api/scans/sample", json={"sample_id": sid}).json()["kind"] == "rejected"


def test_unreadable_files_are_recorded_as_invalid(app_env):
    make_model_artifacts(app_env / "artifacts")
    with app_client() as c:
        r = c.post("/api/scans", files={"file": ("x.jpg", b"not an image", "image/jpeg")})
        assert r.status_code == 415 and r.json()["title"] == "Invalid image"
        r = c.post("/api/scans", files={"file": ("x.png", png_bytes(leafish_image(size=(40, 40))), "image/png")})
        assert r.status_code == 422 and r.json()["title"] == "Poor image quality"
        hist = c.get("/api/scans").json()["scans"]
        assert [h["validation"]["state"] for h in hist] == ["poor_quality", "invalid_image"]
        assert all(h["image_url"] is None for h in hist)
        assert c.get(hist[0]["report_url"]).status_code == 200 and c.get(f"/api/scans/{hist[0]['id']}/image").status_code == 404


def test_missing_validator_refuses_scans(app_env):
    models = make_model_artifacts(app_env / "artifacts")
    (models / "input_validator.pt").unlink()
    with app_client() as c:
        st = c.get("/api/model").json()
        assert st["status"] == "setup_required" and "validator" in st["message"]
        assert upload(c).status_code == 503


def test_existing_scans_are_rechecked_without_touching_their_results(app_env):
    models = make_model_artifacts(app_env / "artifacts", threshold=0.0)
    with app_client() as c:
        simulator.tick(c.app.state.cp)
        s = upload(c).json()
        c.post(f"/api/scans/{s['id']}/gradcam")
        cmp = c.post("/api/comparisons", json={"scan_id": s["id"]}).json()
        assert not cmp["withheld"]
    stored = query(app_env, "SELECT * FROM scans"), query(app_env, "SELECT * FROM comparisons")
    # As if the scan had been made before validation existed, by the time a real validator is installed.
    with closing(sqlite3.connect(app_env / "data" / "croppulse.db")) as db:
        db.execute("DROP TABLE image_checks")
        db.commit()
    make_validator(models, role="other_leaf", version="v2")
    for _ in range(2):  # the second start must not add another check
        with app_client() as c:
            got = c.get(f"/api/scans/{s['id']}").json()
            assert got["kind"] == "rejected" and got["validation"]["original_result_preserved"] and not FORBIDDEN & set(got)
            assert c.get(f"/api/scans/{s['id']}/gradcam.png").status_code == 409
            assert c.post(f"/api/scans/{s['id']}/gradcam").status_code == 409
            assert c.get("/api/compare/live", params={"scan_id": s["id"]}).status_code == 409
            assert c.post("/api/comparisons", json={"scan_id": s["id"]}).status_code == 409
            assert c.get(cmp["report_url"]).status_code == 409
            [saved] = c.get("/api/comparisons").json()["comparisons"]
            assert saved["withheld"] and saved["scan"]["kind"] == "rejected"
            assert not any(d in str(saved["before"]["recommendation"]) + str(saved["after"]["recommendation"]) for d in DISEASES)
            assert not any(d in pdf_text(c.get(got["report_url"]).content) for d in DISEASES)
            assert c.get("/api/plots").json()["plots"][0]["latest_scan"] is None
    assert query(app_env, "SELECT COUNT(*) FROM image_checks") == [(1,)]
    assert (query(app_env, "SELECT * FROM scans"), query(app_env, "SELECT * FROM comparisons")) == stored


def test_latest_supported_scan_is_used_when_a_newer_photo_is_rejected(app_env):
    models = make_model_artifacts(app_env / "artifacts")
    with app_client() as c:
        good = upload(c, plot="gh-b").json()
        c.app.state.cp.extensions["model"].validator.thresholds["distance"] = -1.0
        assert upload(c, plot="gh-b").json()["kind"] == "rejected"
        plots = {p["id"]: p for p in c.get("/api/plots").json()["plots"]}
        assert plots["gh-b"]["latest_scan"]["id"] == good["id"] and plots["gh-a"]["latest_scan"] is None
    assert models.exists()
