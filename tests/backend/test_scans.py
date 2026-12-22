"""Scan intake and inference through the API using a fixture checkpoint."""
from __future__ import annotations

import io
import math

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from ..fixtures import jpeg_bytes, leafish_image, make_model_artifacts, make_tray, png_bytes


@pytest.fixture
def model_client(app_env):
    make_model_artifacts(app_env / "artifacts")
    make_tray(app_env / "artifacts")
    from croppulse_api.main import create_app

    with TestClient(create_app()) as c:
        yield c


def upload(client, data: bytes, name="leaf.jpg", ctype="image/jpeg", plot="gh-a"):
    return client.post("/api/scans", files={"file": (name, data, ctype)}, data={"plot_id": plot})


def test_missing_checkpoint_shows_setup_required_and_refuses_scans(client):
    st = client.get("/api/model").json()
    assert st["status"] == "setup_required"
    assert "prepare.ps1" in st["command"]
    r = upload(client, jpeg_bytes(leafish_image()))
    assert r.status_code == 503 and "Model setup required" in r.json()["detail"]


def test_incompatible_checkpoint_is_reported_not_served(app_env):
    import torch

    models = make_model_artifacts(app_env / "artifacts")
    payload = torch.load(models / "simple_cnn.pt", weights_only=True)
    payload["labels"] = list(reversed(payload["labels"]))
    torch.save(payload, models / "simple_cnn.pt")
    from croppulse_api.main import create_app

    with TestClient(create_app()) as c:
        st = c.get("/api/model").json()
        assert st["status"] == "error" and "label order" in st["message"]


def test_upload_returns_normalized_ranked_scores(model_client):
    r = upload(model_client, jpeg_bytes(leafish_image()))
    assert r.status_code == 201, r.text
    s = r.json()
    scores = [x["score"] for x in s["scores"]]
    assert math.isclose(sum(scores), 1.0, rel_tol=1e-6)
    assert scores == sorted(scores, reverse=True)
    assert s["predicted_label"] == s["scores"][0]["label"]
    assert s["review_status"] == ("accepted" if s["top_score"] >= s["review_threshold"] else "needs_review")
    assert s["model"]["run_id"] == "fixture-run-0001" and s["inference_ms"] > 0
    assert s["limitations"] and s["has_reference"] is False
    img = model_client.get(s["image_url"])
    assert img.status_code == 200 and img.headers["content-type"] == "image/png"


def test_renaming_the_same_image_leaves_predictions_unchanged(model_client):
    data = jpeg_bytes(leafish_image())
    a = upload(model_client, data, name="IMG_0001.jpg").json()
    b = upload(model_client, data, name="Tomato___Late_blight_leaf.jpg").json()
    assert a["scores"] == b["scores"] and a["id"] != b["id"]


@pytest.mark.parametrize(
    "data,name,status,fragment",
    [
        (b"", "x.jpg", 400, "empty"),
        (b"hello world, not an image", "x.jpg", 415, "not a readable image"),
        (None, "x.gif", 415, "Unsupported image type"),
        (None, "trunc.jpg", 400, "corrupt"),
        (None, "tiny.png", 422, "at least 64"),
    ],
)
def test_unsupported_and_corrupt_uploads_are_rejected(model_client, data, name, status, fragment):
    if name == "x.gif":
        buf = io.BytesIO()
        leafish_image().save(buf, "GIF")
        data = buf.getvalue()
    elif name == "trunc.jpg":
        data = jpeg_bytes(leafish_image())[:1500]
    elif name == "tiny.png":
        data = png_bytes(leafish_image(size=(40, 40)))
    r = upload(model_client, data, name=name)
    assert r.status_code == status, r.text
    assert fragment in r.json()["detail"]


def test_oversized_upload_is_rejected(app_env, monkeypatch):
    monkeypatch.setenv("CROPPULSE_MAX_UPLOAD_MB", "1")
    make_model_artifacts(app_env / "artifacts")
    from croppulse_api.main import create_app

    noisy = Image.effect_noise((1400, 1400), 90).convert("RGB")
    with TestClient(create_app()) as c:
        r = upload(c, png_bytes(noisy), name="big.png", ctype="image/png")
        assert r.status_code == 413 and "limit" in r.json()["detail"]


def test_exif_rotation_applied_and_metadata_stripped(model_client, app_env):
    img = leafish_image(size=(300, 200))
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 CW on display
    exif[0x010F] = "SecretCam"
    data = jpeg_bytes(img, exif=exif.tobytes())
    s = upload(model_client, data).json()
    assert (s["width"], s["height"]) == (200, 300)
    stored = Image.open(io.BytesIO(model_client.get(s["image_url"]).content))
    assert stored.format == "PNG" and not stored.getexif() and "exif" not in stored.info


def test_sample_goes_through_same_path_and_label_stays_hidden(model_client, app_env):
    samples = model_client.get("/api/samples").json()["samples"]
    assert len(samples) == 2
    assert all(set(s) == {"sample_id", "image_url"} for s in samples)
    sid = samples[0]["sample_id"]
    via_sample = model_client.post("/api/scans/sample", json={"sample_id": sid, "plot_id": "gh-a"}).json()
    raw = (app_env / "artifacts" / "demo_tray" / f"{sid}.jpg").read_bytes()
    via_upload = upload(model_client, raw, name="anything.jpg").json()
    assert via_sample["scores"] == via_upload["scores"]
    assert via_sample["has_reference"] and via_sample["reference_label"] is None
    assert "Tomato" not in str(via_sample) and "Healthy" != via_sample.get("reference_label")
    rev = model_client.post(f"/api/scans/{via_sample['id']}/reveal").json()
    assert rev["reference_label"] in ("Healthy", "Early blight")
    assert model_client.get(f"/api/scans/{via_sample['id']}").json()["reference_label"] == rev["reference_label"]
    assert model_client.post(f"/api/scans/{via_upload['id']}/reveal").status_code == 409


def test_scans_persist_across_restart(app_env):
    make_model_artifacts(app_env / "artifacts")
    from croppulse_api.main import create_app

    with TestClient(create_app()) as c:
        sid = upload(c, jpeg_bytes(leafish_image())).json()["id"]
    with TestClient(create_app()) as c:
        again = c.get(f"/api/scans/{sid}")
        assert again.status_code == 200
        assert c.get("/api/scans").json()["scans"][0]["id"] == sid


def test_gradcam_endpoint_keeps_scores_and_serves_aligned_files(model_client):
    s = upload(model_client, jpeg_bytes(leafish_image(size=(300, 220)))).json()
    r = model_client.post(f"/api/scans/{s['id']}/gradcam")
    assert r.status_code == 200, r.text
    g = r.json()
    assert g["scores"] == s["scores"] and g["predicted_label"] == s["predicted_label"]
    cam = g["gradcam"]
    assert cam["target_label"] == s["predicted_label"]
    assert cam["crop_box"] == s["crop_box"] == [40, 0, 260, 220]
    assert "not a map of damaged tissue" in cam["explanation"] or cam["flat"]
    for url in (cam["heatmap_url"], cam["crop_url"]):
        img = Image.open(io.BytesIO(model_client.get(url).content))
        assert img.size == (448, 448)
    # idempotent
    assert model_client.post(f"/api/scans/{s['id']}/gradcam").json()["gradcam"]["ms"] == cam["ms"]
