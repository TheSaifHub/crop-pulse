"""Classification metrics computed from scores (no hard-coded results anywhere)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from .labels import DISPLAY_LABELS, NUM_CLASSES


def classification_report(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    labels = list(range(NUM_CLASSES))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    mp, mr, mf, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(mp),
        "macro_recall": float(mr),
        "macro_f1": float(mf),
        "per_class": [
            {"label": DISPLAY_LABELS[i], "precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
            for i in labels
        ],
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "confusion_axes": {"rows": "reference label", "cols": "predicted label", "labels": list(DISPLAY_LABELS)},
    }


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(precision_recall_fscore_support(y_true, y_pred, labels=list(range(NUM_CLASSES)), average="macro",
                                                 zero_division=0)[2])
