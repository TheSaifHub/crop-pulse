"""Save → reload → PDF: one page, required content, simulated data marked."""
from __future__ import annotations

import io

import pypdfium2 as pdfium
from fastapi.testclient import TestClient

from croppulse_api import simulator

from ..fixtures import jpeg_bytes, leafish_image, make_model_artifacts


def _pdf_text(data: bytes) -> tuple[int, str]:
    doc = pdfium.PdfDocument(io.BytesIO(data))
    n = len(doc)
    text = "\n".join(doc[i].get_textpage().get_text_range() for i in range(n))
    doc.close()
    return n, text


def test_scan_and_comparison_pdfs_survive_restart(app_env):
    make_model_artifacts(app_env / "artifacts")
    from croppulse_api.main import create_app

    with TestClient(create_app()) as c:
        state = c.app.state.cp
        simulator.tick(state)
        scan = c.post("/api/scans", files={"file": ("x.jpg", jpeg_bytes(leafish_image()), "image/jpeg")}, data={"plot_id": "gh-a"}).json()
        c.post(f"/api/scans/{scan['id']}/gradcam")
        c.post("/api/simulator/scenario", json={"plot_id": "gh-a", "scenario": "high_humidity"})
        for _ in range(3):
            simulator.tick(state)
        cmp = c.post("/api/comparisons", json={"scan_id": scan["id"]}).json()

    with TestClient(create_app()) as c:  # reload from disk
        r = c.get(scan["report_url"])
        assert r.status_code == 200 and r.headers["content-type"] == "application/pdf"
        pages, text = _pdf_text(r.content)
        assert pages == 1
        for needle in ("CropPulse", scan["predicted_label"], scan["model"]["version"], "SIMULATED SENSOR DATA",
                       "Limitations", "not a diagnosis", "Grad-CAM overlay"):
            assert needle in text, needle

        r = c.get(cmp["report_url"] + "?download=1")
        assert r.status_code == 200 and "attachment" in r.headers["content-disposition"]
        pages, text = _pdf_text(r.content)
        assert pages == 1
        assert "Same leaf, different conditions" in text and "Rule triggered: High humidity" in text
        assert "87.6" in text  # actual trigger readings are listed
        hist = c.get("/api/scans").json()["scans"]
        assert hist[0]["id"] == scan["id"] and hist[0]["comparison_count"] == 1
        allc = c.get("/api/comparisons").json()["comparisons"]
        assert allc[0]["scan"]["id"] == scan["id"]


def test_pdf_without_gradcam_or_readings(app_env):
    make_model_artifacts(app_env / "artifacts")
    from croppulse_api.main import create_app

    with TestClient(create_app()) as c:
        scan = c.post("/api/scans", files={"file": ("x.jpg", jpeg_bytes(leafish_image()), "image/jpeg")}).json()
        pages, text = _pdf_text(c.get(scan["report_url"]).content)
        assert pages == 1 and "Grad-CAM not computed" in text
        assert c.get("/api/scans/nope/report.pdf").status_code == 404
