"""Needs-review rule, selective metrics and score normalisation."""
from __future__ import annotations

import numpy as np
import pytest

from croppulse_ml.metrics import classification_report
from croppulse_ml.review import choose_threshold, review_status, selective_summary


def _probs(tops, preds, n_classes=4):
    out = np.zeros((len(tops), n_classes))
    for i, (t, p) in enumerate(zip(tops, preds)):
        out[i] = (1 - t) / (n_classes - 1)
        out[i, p] = t
    return out


def test_threshold_minimises_accepted_error_with_coverage_floor():
    # 10 cases: the two least confident are wrong.
    tops = [0.99, 0.98, 0.97, 0.96, 0.95, 0.94, 0.93, 0.92, 0.60, 0.55]
    y = np.zeros(10, int)
    preds = [0] * 8 + [1, 1]
    r = choose_threshold(_probs(tops, preds), y, min_coverage=0.8)
    assert r["threshold"] == pytest.approx(0.92)
    assert r["val_coverage"] == pytest.approx(0.8) and r["val_accepted_error"] == 0.0


def test_coverage_floor_is_respected_even_if_error_could_be_lower():
    tops = [0.99, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5]
    preds = [0, 1, 0, 1, 0, 0, 0, 0, 0, 0]  # errors at 0.9 and 0.8
    r = choose_threshold(_probs(tops, preds), np.zeros(10, int), min_coverage=0.8)
    assert r["val_coverage"] >= 0.8


def test_ties_break_toward_higher_coverage():
    tops = [0.9, 0.8, 0.7, 0.6, 0.5]
    r = choose_threshold(_probs(tops, [0] * 5), np.zeros(5, int), min_coverage=0.8)
    assert r["threshold"] == 0.0 and r["val_coverage"] == 1.0  # all correct: never defer needlessly


def test_selective_summary_and_status():
    probs = _probs([0.9, 0.4, 0.8], [0, 0, 1])
    s = selective_summary(probs, np.array([0, 1, 0]), 0.5)
    assert (s["accepted"], s["deferred"]) == (2, 1)
    assert s["accepted_error"] == 0.5 and s["deferred_error"] == 1.0
    assert review_status(0.5, 0.5) == "accepted" and review_status(0.49, 0.5) == "needs_review"


def test_classification_report_counts():
    r = classification_report(np.array([0, 1, 2, 3, 3]), np.array([0, 1, 2, 3, 0]))
    assert r["confusion_matrix"][3] == [1, 0, 0, 1]
    assert r["accuracy"] == pytest.approx(0.8)
    assert [p["support"] for p in r["per_class"]] == [1, 1, 1, 2]
