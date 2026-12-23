"""One-page PDF report (ReportLab, fully local).

Contents: leaf photo and Grad-CAM overlay (when computed), model version, ranked
scores, review status, timestamps (local time with UTC offset), sensor source,
snapshots, rules triggered, inspection actions and limitations. Simulated data is
marked on the page.
"""
from __future__ import annotations

import io
import os
from datetime import datetime
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

INK = colors.HexColor("#1C3326")
INK2 = colors.HexColor("#4B5D51")
INK3 = colors.HexColor("#7B877E")
LINE = colors.HexColor("#E3DDCF")
GREEN = colors.HexColor("#2E7D4F")
AMBER = colors.HexColor("#A5620A")
AMBER_SOFT = colors.HexColor("#FBEFD6")
SIM = colors.HexColor("#6C5A2E")
SIM_SOFT = colors.HexColor("#FBF6E8")
PAPER = colors.HexColor("#FFFDF8")

_FONT = None


def _fonts() -> tuple[str, str]:
    """Prefer a local TTF with full Unicode (≥, ≤, °); fall back to Helvetica + ASCII."""
    global _FONT
    if _FONT:
        return _FONT
    windir = os.environ.get("WINDIR", r"C:\Windows")
    candidates = [
        (Path(windir) / "Fonts" / "segoeui.ttf", Path(windir) / "Fonts" / "segoeuib.ttf"),
        (Path(windir) / "Fonts" / "arial.ttf", Path(windir) / "Fonts" / "arialbd.ttf"),
        (Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"), Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")),
        (Path("/Library/Fonts/Arial.ttf"), Path("/Library/Fonts/Arial Bold.ttf")),
    ]
    for reg, bold in candidates:
        if reg.exists() and bold.exists():
            try:
                pdfmetrics.registerFont(TTFont("CP", str(reg)))
                pdfmetrics.registerFont(TTFont("CP-Bold", str(bold)))
                _FONT = ("CP", "CP-Bold")
                return _FONT
            except Exception:  # noqa: BLE001
                continue
    _FONT = ("Helvetica", "Helvetica-Bold")
    return _FONT


def _t(text: str) -> str:
    if _fonts()[0] != "Helvetica":
        return text
    return (text.replace("≥", ">=").replace("≤", "<=").replace("°", " deg ").replace("—", "-").replace("–", "-")
            .replace("·", "|").replace("→", "->").replace("“", '"').replace("”", '"').replace("’", "'"))


def local_time(iso: str | None) -> str:
    if not iso:
        return "—"
    dt = datetime.fromisoformat(iso).astimezone()
    off = dt.strftime("%z")
    return f"{dt.strftime('%d %b %Y, %H:%M:%S')} (UTC{off[:3]}:{off[3:]})"


class Page:
    def __init__(self):
        self.buf = io.BytesIO()
        self.c = canvas.Canvas(self.buf, pagesize=A4, pageCompression=1)
        self.w, self.h = A4
        self.reg, self.bold = _fonts()
        self.m = 14 * mm

    def text(self, x, y, s, size=9, bold=False, color=INK):
        self.c.setFont(self.bold if bold else self.reg, size)
        self.c.setFillColor(color)
        self.c.drawString(x, y, _t(s))

    def wrap(self, x, y, s, width, size=8.5, leading=11, bold=False, color=INK2, max_lines=6) -> float:
        font = self.bold if bold else self.reg
        words, line, lines = [], "", []
        for w in _t(s).split():
            while pdfmetrics.stringWidth(w, font, size) > width and len(w) > 1:  # break long tokens (versions, ids)
                cut = len(w)
                while cut > 1 and pdfmetrics.stringWidth(w[:cut], font, size) > width:
                    cut -= 1
                words.append(w[:cut])
                w = w[cut:]
            words.append(w)
        for w in words:
            trial = (line + " " + w).strip()
            if pdfmetrics.stringWidth(trial, font, size) <= width:
                line = trial
            else:
                lines.append(line)
                line = w
        if line:
            lines.append(line)
        if len(lines) > max_lines:
            lines = lines[:max_lines]
            lines[-1] = lines[-1].rstrip(".") + "…"
        self.c.setFont(font, size)
        self.c.setFillColor(color)
        for ln in lines:
            self.c.drawString(x, y, ln)
            y -= leading
        return y

    def rule(self, y):
        self.c.setStrokeColor(LINE)
        self.c.setLineWidth(0.6)
        self.c.line(self.m, y, self.w - self.m, y)

    def chip(self, x, y, label, fill, stroke, color) -> float:
        self.c.setFont(self.bold, 7.5)
        tw = pdfmetrics.stringWidth(_t(label), self.bold, 7.5)
        self.c.setFillColor(fill)
        self.c.setStrokeColor(stroke)
        self.c.roundRect(x, y - 3, tw + 10, 13, 6, stroke=1, fill=1)
        self.c.setFillColor(color)
        self.c.drawString(x + 5, y + 0.5, _t(label))
        return x + tw + 16

    def image(self, path: Path, x, y, size, caption: str):
        self.c.setStrokeColor(LINE)
        self.c.drawImage(ImageReader(str(path)), x, y, size, size, preserveAspectRatio=True, anchor="c")
        self.c.rect(x, y, size, size, stroke=1, fill=0)
        self.text(x, y - 10, caption, 7.5, color=INK3)

    def finish(self) -> bytes:
        self.c.showPage()
        self.c.save()
        return self.buf.getvalue()


def _readings_rows(snap: dict | None) -> list[tuple[str, str]]:
    latest = (snap or {}).get("latest") or {}

    def v(key, unit):
        x = latest.get(key)
        return "—" if x is None else f"{x:.1f} {unit}"

    return [("Temperature", v("temperature_c", "°C")), ("Relative humidity", v("humidity_pct", "%")),
            ("Soil moisture", v("soil_moisture_pct", "%"))]


def _snap_block(p: Page, x: float, y: float, width: float, title: str, snap: dict | None) -> float:
    p.text(x, y, title, 9, bold=True)
    y -= 12
    if not snap:
        return p.wrap(x, y, "No sensor snapshot stored.", width)
    src = "Simulated sensors" if snap.get("source") == "simulated" else "Device sensors"
    scen = f" · scenario: {snap['scenario'].replace('_', ' ')}" if snap.get("scenario") else ""
    p.text(x, y, f"{src}{scen}", 7.5, color=SIM if snap.get("source") == "simulated" else GREEN)
    y -= 10
    latest = snap.get("latest") or {}
    fresh = {"live": "live", "stale": "STALE — environment unknown", "none": "no readings"}.get(snap.get("freshness"), "")
    p.text(x, y, f"Reading: {local_time(latest.get('ts'))} ({fresh})", 7.5, color=INK3)
    y -= 12
    for label, val in _readings_rows(snap):
        p.text(x, y, label, 8.5, color=INK2)
        p.c.setFont(p.bold, 8.5)
        p.c.drawRightString(x + width, y, _t(val))
        y -= 11
    active = [r for r in snap.get("rules", []) if r.get("active")]
    counting = [r for r in snap.get("rules", []) if not r.get("active") and r.get("count")]
    y -= 2
    if active:
        for r in active:
            sym = "≥" if r["comparator"] == ">=" else "≤"
            y = p.wrap(x, y, f"Rule triggered: {r['title']} — {r['required']} consecutive readings {sym} {r['threshold']:g}{r['unit']}.",
                       width, size=8, color=AMBER, bold=True)
        for a in snap.get("active_alerts", []):
            vals = " → ".join(f"{t['value']:.1f}{a['unit']}" for t in a.get("trigger_values", []))
            y = p.wrap(x, y, f"Readings that caused it: {vals}", width, size=7.5, color=INK2)
    elif counting:
        for r in counting:
            y = p.wrap(x, y, f"{r['title']}: {r['count']} of {r['required']} consecutive readings — not an alert.", width, size=8)
    else:
        y = p.wrap(x, y, "No sensor rule triggered.", width, size=8)
    return y


def _page(title: str, subtitle: str, record: dict) -> tuple[Page, float]:
    """New page with the CropPulse header. Returns the page and the next free y."""
    p = Page()
    m, w, h = p.m, p.w, p.h
    p.c.setTitle(title)
    p.c.setAuthor("CropPulse (local)")
    p.c.setFillColor(PAPER)
    p.c.rect(0, 0, w, h, stroke=0, fill=1)
    y = h - m - 4
    p.c.setFillColor(INK)
    p.c.roundRect(m, y - 6, 20, 20, 5, stroke=0, fill=1)
    p.c.setFillColor(colors.HexColor("#CFE6C8"))
    p.c.ellipse(m + 5, y - 1, m + 15, y + 9, stroke=0, fill=1)
    p.c.setStrokeColor(INK)
    p.c.setLineWidth(0.9)
    p.c.line(m + 6.5, y + 0.5, m + 13.5, y + 7.5)
    p.text(m + 27, y + 3, "CropPulse", 14, bold=True)
    p.text(m + 27, y - 7, subtitle, 8, color=INK3)
    p.c.setFont(p.reg, 7.5)
    p.c.setFillColor(INK3)
    p.c.drawRightString(w - m, y + 4, _t(f"Generated {local_time(datetime.now().astimezone().isoformat())}"))
    p.c.drawRightString(w - m, y - 6, _t(f"Record {record['id'][:8]} · plot {record['plot_id']}"))
    return p, y - 26


def build_validation_pdf(record: dict, photo: Path | None) -> bytes:
    """Report for a photo that failed input validation: no disease class, score, heat map or disease advice."""
    v = record["validation"]
    p, y = _page("CropPulse input validation report", "Tomato leaf screening and live field monitoring — input validation report", record)
    m, w = p.m, p.w
    p.rule(y)
    y -= 12
    size = 62 * mm
    if photo and photo.exists():
        p.image(photo, m, y - size, size, "Submitted photo")
    rx = m + size + 8 * mm
    rw = w - m - rx
    ry = y - 8
    p.text(rx, ry, "INPUT VALIDATION", 7, bold=True, color=INK3)
    ry -= 18
    p.text(rx, ry, v["title"], 17, bold=True)
    ry -= 16
    ry = p.wrap(rx, ry, v["message"], rw, size=9.5, leading=12.5, color=INK)
    ry -= 4
    for r in v["reasons"]:
        ry = p.wrap(rx, ry, f"Reason: {r}", rw, size=8.5)
    ry -= 4
    ry = p.wrap(rx, ry, "No disease prediction, score, attention map or disease recommendation is reported for this photo.", rw, size=8.5, bold=True)
    if v["original_result_preserved"]:
        ry = p.wrap(rx, ry - 2, "This scan has a stored model result that did not pass the current input check. The original record is "
                    "preserved in the database and is not shown.", rw, size=8)
    ry -= 6
    for k, val in [("Submitted", local_time(record["created_at"])), ("Checked", local_time(v["checked_at"])),
                   ("Validator", v["validator_version"] or "not checked")]:
        p.text(rx, ry, k, 7, bold=True, color=INK3)
        ry = p.wrap(rx, ry - 9, val, rw, size=7.5, leading=9, max_lines=2) - 3
    y = min(y - size - 22, ry - 6)
    p.rule(y)
    y -= 16
    p.text(m, y, "How to retake the photo", 10, bold=True)
    y -= 14
    for i, step in enumerate(v["instructions"], 1):
        y = p.wrap(m, y, f"{i}. {step}", w - 2 * m, size=9, color=INK)
    y -= 6
    p.wrap(m, y, "Input checks are automatic and can be wrong: a genuine tomato leaf may be rejected, especially if photographed in the field.",
           w - 2 * m, size=8)
    p.text(m, m - 2, "Screening aid — not a diagnosis.", 7, color=INK3)
    return p.finish()


def build_pdf(scan: dict, uploads: Path, comparison: dict | None, recommendation: dict) -> bytes:
    p, y = _page("CropPulse leaf screening report", "Tomato leaf screening and live field monitoring — screening report", scan)
    m, w = p.m, p.w
    sim = (comparison or {}).get("after", {}).get("source") == "simulated" or (scan.get("snapshot") or {}).get("source") == "simulated"
    x = m
    if sim:
        x = p.chip(x, y, "SIMULATED SENSOR DATA — not field measurements", SIM_SOFT, colors.HexColor("#B9A77D"), SIM)
    if scan["model"]["pilot"]:
        x = p.chip(x, y, "PILOT MODEL (quick profile)", colors.HexColor("#F1EEFB"), colors.HexColor("#C9C0E6"), colors.HexColor("#4F3F8F"))
    y -= 14
    p.rule(y)
    y -= 12

    # Images
    size = 62 * mm
    img_y = y - size
    crop = uploads / f"{scan['id']}_crop.png"
    overlay = uploads / f"{scan['id']}_overlay.png"
    photo = uploads / f"{scan['id']}.png"
    if crop.exists() and overlay.exists():
        p.image(crop, m, img_y, size, "Model view (centre square of the photo)")
        p.image(overlay, m + size + 6 * mm, img_y, size, "Grad-CAM overlay (coarse influence, not damage)")
    else:
        p.image(photo, m, img_y, size, "Leaf photo (Grad-CAM not computed for this scan)")

    # Result column
    rx = m + 2 * size + 12 * mm
    rw = w - m - rx
    ry = y
    p.text(rx, ry, "PREDICTED CLASS", 7, bold=True, color=INK3)
    ry -= 18
    p.text(rx, ry, scan["predicted_label"], 17, bold=True)
    ry -= 14
    accepted = scan["review_status"] == "accepted"
    p.chip(rx, ry, "Above review threshold" if accepted else "NEEDS REVIEW",
           colors.HexColor("#E4EFE5") if accepted else AMBER_SOFT, colors.HexColor("#B9D6C0") if accepted else colors.HexColor("#EBCF91"),
           GREEN if accepted else AMBER)
    ry -= 16
    p.text(rx, ry, "Model scores (softmax)", 7.5, color=INK3)
    ry -= 11
    for s in scan["scores"]:
        p.text(rx, ry, s["label"], 8.5, bold=s is scan["scores"][0], color=INK if s is scan["scores"][0] else INK2)
        p.c.setFont(p.bold, 8.5)
        p.c.drawRightString(rx + rw, ry, f"{s['score']:.3f}")
        p.c.setFillColor(colors.HexColor("#EFEBDF"))
        p.c.rect(rx, ry - 4, rw, 2, stroke=0, fill=1)
        p.c.setFillColor(GREEN if s is scan["scores"][0] else colors.HexColor("#B9C2B6"))
        p.c.rect(rx, ry - 4, max(1, rw * s["score"]), 2, stroke=0, fill=1)
        ry -= 14
    ry = p.wrap(rx, ry, f"Review threshold {scan['review_threshold']:.3f} (fixed on validation data).", rw, size=7.5, color=INK3)
    if scan.get("reference_label"):
        ry = p.wrap(rx, ry - 2, f"Reference label (held-out sample, revealed): {scan['reference_label']}", rw, size=8, bold=True)
    ry -= 4
    for k, v in [("Model version", scan["model"]["version"]), ("Input check", scan["validation"]["title"]), ("CPU inference", f"{scan['inference_ms']:.0f} ms"),
                 ("Scanned", local_time(scan["created_at"]))]:
        p.text(rx, ry, k, 7, bold=True, color=INK3)
        ry = p.wrap(rx, ry - 9, v, rw, size=7.5, leading=9, color=INK2, max_lines=3) - 3

    y = min(img_y - 20, ry - 6)
    p.rule(y)
    y -= 16

    # Sensors
    col_w = (w - 2 * m - 10 * mm) / 2
    if comparison:
        p.text(m, y, "Same leaf, different conditions", 10, bold=True)
        y -= 16
        y1 = _snap_block(p, m, y, col_w, f"At scan time — {local_time(comparison['before']['taken_at'])}", comparison["before"])
        y2 = _snap_block(p, m + col_w + 10 * mm, y, col_w, f"Compared — {local_time(comparison['after']['taken_at'])}", comparison["after"])
        y = min(y1, y2) - 6
    else:
        p.text(m, y, "Sensor snapshot at scan time", 10, bold=True)
        y -= 16
        y = _snap_block(p, m, y, col_w, local_time((scan.get("snapshot") or {}).get("taken_at")), scan.get("snapshot")) - 6
    p.rule(y)
    y -= 16

    # Actions
    p.text(m, y, "Recommended next steps", 10, bold=True)
    p.c.setFont(p.bold, 8)
    p.c.setFillColor(AMBER if recommendation["priority"] >= 2 else INK2)
    p.c.drawRightString(w - m, y, _t(recommendation["headline"]))
    y -= 14
    for r in recommendation["reasons"]:
        y = p.wrap(m, y, f"Reason ({r['source']}): {r['text']}", w - 2 * m, size=8, color=INK2)
    y -= 2
    for i, c in enumerate(recommendation["checklist"], 1):
        y = p.wrap(m, y, f"{i}. [{c['source']}] {c['text']}", w - 2 * m, size=8.5, color=INK)
    y -= 4
    p.rule(y)
    y -= 14

    # Limitations
    p.text(m, y, "Limitations", 9, bold=True)
    y -= 12
    lims = scan["limitations"] + [
        "Sensor thresholds are illustrative software settings and require local agronomic validation. "
        "Sensor data never changes image scores.",
        "Grad-CAM is a coarse indication of regions that influenced the score at one layer — not damaged area, severity or proof of disease.",
    ]
    for lim in lims:
        y = p.wrap(m, y, f"• {lim}", w - 2 * m, size=7.5, leading=9.5, color=INK2, max_lines=3)
        if y < m + 18:
            break
    # Sign-off for the in-person inspection (filled in by hand)
    box_h = 26 * mm
    if y - 10 > m + box_h + 10:
        by = m + 12
        p.c.setStrokeColor(LINE)
        p.c.setLineWidth(0.8)
        p.c.roundRect(m, by, w - 2 * m, box_h, 6, stroke=1, fill=0)
        p.text(m + 8, by + box_h - 14, "In-person inspection (to be completed by hand)", 8.5, bold=True)
        fields = [("Inspected by", 0), ("Date", 0.5), ("Outcome / confirmed by", 0), ("Action taken", 0.5)]
        for i, (label, frac) in enumerate(fields):
            fx = m + 8 + frac * (w - 2 * m - 16)
            fy = by + box_h - 36 - (i // 2) * 22
            p.text(fx, fy, label, 7.5, color=INK3)
            p.c.setStrokeColor(colors.HexColor("#C9C1AE"))
            p.c.line(fx + 92, fy - 2, fx + (w - 2 * m - 16) / 2 - 12, fy - 2)
    p.text(m, m - 2, "Screening aid — not a diagnosis. Training data: PlantVillage (Mohanty et al., 2016), CC BY-SA 3.0.", 7, color=INK3)
    p.c.setFont(p.reg, 7)
    p.c.drawRightString(w - m, m - 2, "Generated locally by CropPulse")
    return p.finish()
