"""Inspection recommendations from two separate evidence sources.

Image scores and sensor rules are never combined numerically and sensors never
change image scores. This only decides what a grower should check next.
No pesticide, dosing or automatic irrigation advice is ever produced.
"""
from __future__ import annotations

from typing import Any

LEVELS = {0: "routine", 1: "unknown", 2: "inspect", 3: "inspect_first"}


def _photo_flag(scan: dict | None) -> bool:
    return bool(scan) and (scan["predicted_label"] != "Healthy" or scan["review_status"] == "needs_review")


def recommend(scan: dict | None, sensors: dict, plot_name: str) -> dict[str, Any]:
    """scan: {predicted_label, review_status, top_score, review_threshold} | None.
    sensors: {freshness, age_s, rules: [{rule, title, active, threshold, unit, comparator, required, last_value}]}"""
    reasons: list[dict] = []
    checklist: list[dict] = []
    photo = _photo_flag(scan)
    active = [r for r in sensors.get("rules", []) if r.get("active")]
    known = sensors.get("freshness") == "live"

    if scan:
        if scan["review_status"] == "needs_review":
            reasons.append({"source": "photo", "text": f"Leaf photo needs review: top score {scan['top_score']:.3f} is below "
                                                        f"the {scan['review_threshold']:.3f} review threshold (model leaned to {scan['predicted_label']})."})
        elif scan["predicted_label"] != "Healthy":
            reasons.append({"source": "photo", "text": f"Leaf photo: model predicted {scan['predicted_label']} "
                                                        f"(score {scan['top_score']:.3f})."})
        else:
            reasons.append({"source": "photo", "text": f"Leaf photo: no supported symptoms (Healthy, score {scan['top_score']:.3f})."})
    if photo:
        checklist.append({"id": "inspect_leaf", "source": "photo", "text": "Inspect the scanned leaf and neighbouring plants in person."})
        checklist.append({"id": "expert", "source": "photo", "text": "Seek expert confirmation (agronomist or extension officer) before any treatment decision."})
        if scan and scan["review_status"] == "needs_review":
            checklist.append({"id": "retake", "source": "photo", "text": "Retake the photo: one leaf filling the frame, plain background, even light."})

    if known:
        for r in active:
            word = "at or above" if r["comparator"] == ">=" else "at or below"
            reasons.append({"source": "sensor", "text": f"{r['title']}: {r['required']} consecutive readings {word} "
                                                         f"{r['threshold']:g}{r['unit']} (latest {r['last_value']:.1f}{r['unit']})."})
            if r["rule"] == "high_humidity":
                checklist.append({"id": "verify_rh", "source": "sensor", "text": "Verify the humidity reading with a handheld hygrometer."})
                checklist.append({"id": "inspect_plot_rh", "source": "sensor", "text": "Inspect the plot for wet foliage or condensation and check that ventilation is running as expected."})
            elif r["rule"] == "low_soil_moisture":
                checklist.append({"id": "verify_soil", "source": "sensor", "text": "Verify the soil-moisture probe (placement, soil contact, calibration)."})
                checklist.append({"id": "inspect_plot_soil", "source": "sensor", "text": "Inspect plants for wilting before making any irrigation decision."})
    else:
        age = sensors.get("age_s")
        reasons.append({"source": "system", "text": "Current environment unknown: " + (
            f"last reading {age:.0f} s ago." if age is not None else "no readings received yet.")})
        checklist.append({"id": "check_link", "source": "system", "text": "Check the sensor connection; do not assume conditions are normal."})

    sensor_flag = known and bool(active)
    if photo and sensor_flag:
        priority = 3
        headline = f"Inspect {plot_name} first — the leaf photo and the sensors both point here"
    elif photo:
        priority = 2
        headline = "Inspect the leaf in person"
    elif sensor_flag:
        priority = 2
        headline = "Verify the sensor reading and inspect the plot"
    elif not known:
        priority = 1
        headline = "Environment unknown — check the sensor link"
    else:
        priority = 0
        headline = "Routine monitoring"
    if priority == 0:
        checklist.append({"id": "routine", "source": "system", "text": "Continue routine scouting."})
    return {"priority": priority, "level": LEVELS[priority], "headline": headline, "reasons": reasons,
            "checklist": checklist, "environment_known": known}
