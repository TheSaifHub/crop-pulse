"""'Needs review' rule (a project design choice, fixed on validation data only).

Rule: among candidate thresholds on the top model score, choose the one with the
lowest error rate among accepted cases while keeping at least ``min_coverage`` of
validation images accepted; ties go to the higher coverage (lower threshold).
"""
from __future__ import annotations

import numpy as np

MIN_COVERAGE = 0.80
RULE_TEXT = (
    "Threshold on the top softmax score chosen on validation data only: lowest error among accepted "
    "images while accepting at least 80% of validation images; ties broken toward higher coverage. "
    "This is a project design choice, not a clinical standard."
)


def choose_threshold(probs: np.ndarray, y_true: np.ndarray, min_coverage: float = MIN_COVERAGE) -> dict:
    top = probs.max(axis=1)
    correct = probs.argmax(axis=1) == y_true
    candidates = np.unique(np.concatenate([[0.0], top]))
    best = None
    for t in candidates:
        accepted = top >= t
        coverage = float(accepted.mean())
        if coverage < min_coverage or not accepted.any():
            continue
        err = float(1.0 - correct[accepted].mean())
        key = (round(err, 12), -coverage)
        if best is None or key < best[0]:
            best = (key, float(t), coverage, err)
    assert best is not None  # t=0 always qualifies
    _, t, coverage, err = best
    return {
        "threshold": t,
        "min_coverage": min_coverage,
        "val_coverage": coverage,
        "val_accepted_error": err,
        "val_overall_error": float(1.0 - correct.mean()),
        "n_val": int(len(y_true)),
        "rule": RULE_TEXT,
    }


def selective_summary(probs: np.ndarray, y_true: np.ndarray, threshold: float) -> dict:
    top = probs.max(axis=1)
    correct = probs.argmax(axis=1) == y_true
    accepted = top >= threshold
    n = len(y_true)
    return {
        "threshold": float(threshold),
        "n": int(n),
        "accepted": int(accepted.sum()),
        "deferred": int((~accepted).sum()),
        "coverage": float(accepted.mean()) if n else 0.0,
        "deferral_rate": float((~accepted).mean()) if n else 0.0,
        "accepted_error": float(1.0 - correct[accepted].mean()) if accepted.any() else None,
        "deferred_error": float(1.0 - correct[~accepted].mean()) if (~accepted).any() else None,
        "overall_error": float(1.0 - correct.mean()) if n else None,
    }


def review_status(top_score: float, threshold: float) -> str:
    return "accepted" if top_score >= threshold else "needs_review"
