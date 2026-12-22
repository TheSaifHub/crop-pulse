"""Demonstration plots. Greenhouse A is the demo plot; B stays under normal conditions."""
from __future__ import annotations

PLOTS = [
    {"id": "gh-a", "name": "Greenhouse A", "crop": "Tomato"},
    {"id": "gh-b", "name": "Greenhouse B", "crop": "Tomato"},
]
PLOT_IDS = {p["id"] for p in PLOTS}


def plot_name(plot_id: str) -> str:
    return next((p["name"] for p in PLOTS if p["id"] == plot_id), plot_id)
