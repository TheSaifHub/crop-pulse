"""Loads the locked crop model once. Never trains, downloads or calls out."""
from __future__ import annotations

import json
import logging
from pathlib import Path

from croppulse_ml.labels import DISPLAY_LABELS
from croppulse_ml.models import DISPLAY_NAMES

from .config import Settings

log = logging.getLogger("croppulse.model")

LIMITATIONS = [
    "Screens a single tomato leaf for four classes only: Healthy, Early blight, Late blight and Leaf mold.",
    "Trained on controlled PlantVillage photos (one leaf, plain background); field photos may score differently.",
    "Input checks reject most unsupported photos, not all of them. A tomato leaf with another disease can still be scored as one of these four classes. Scores are model outputs, not probabilities of disease.",
    "This is a screening aid, not a diagnosis. Confirm with an agronomist or extension officer before any treatment.",
]


def setup_command(profile: str) -> str:
    return f".\\prepare.ps1 -Profile {profile}"


class ModelService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.predictor = None
        self.validator = None
        self.error: str | None = None
        self.gradcam = None

    @property
    def models_dir(self) -> Path:
        return self.settings.artifacts_dir / "models"

    def load(self) -> None:
        from croppulse_ml.inference import Predictor

        try:
            self.predictor = Predictor.from_selection(self.models_dir)
            self.error = None
            log.info("Loaded model %s", self.predictor.loaded.version)
        except FileNotFoundError as exc:
            self.predictor, self.error = None, None
            log.warning("Model setup required: %s", exc)
        except Exception as exc:  # noqa: BLE001 - incompatible artifacts must not crash the sensor monitor
            self.predictor, self.error = None, str(exc)
            log.error("Model could not be loaded: %s", exc)
        self._load_validator()

    def _load_validator(self) -> None:
        """Without a validator no photo is scored: unchecked input must not reach the disease model."""
        from croppulse_ml.validator.runtime import FILE_NAME, InputValidator

        self.validator = None
        try:
            self.validator = InputValidator.load(self.models_dir / FILE_NAME)
            log.info("Loaded %s", self.validator.version)
        except FileNotFoundError as exc:
            log.warning("Input validator setup required: %s", exc)
        except Exception as exc:  # noqa: BLE001
            self.error = self.error or str(exc)
            log.error("Input validator could not be loaded: %s", exc)

    @property
    def ready(self) -> bool:
        return self.predictor is not None and self.validator is not None

    def status(self) -> dict:
        base = {
            "profile": self.settings.profile,
            "pilot": self.settings.profile == "quick",
            "labels": list(DISPLAY_LABELS),
            "limitations": LIMITATIONS,
        }
        if not self.ready:
            return {
                **base,
                "status": "error" if self.error else "setup_required",
                "message": self.error or ("The input validator has not been prepared yet, so photos cannot be checked. "
                                          "Sensor monitoring still works." if self.predictor else
                                          "No trained crop model found. Sensor monitoring still works."),
                "command": setup_command(self.settings.profile),
            }
        m = self.predictor.loaded.meta
        return {
            **base,
            "status": "ready",
            "architecture": m["architecture"],
            "display_name": DISPLAY_NAMES[m["architecture"]],
            "run_id": m["run_id"],
            "version": self.predictor.loaded.version,
            "trained_at": m.get("created_at"),
            "review_threshold": m["review"]["threshold"],
            "review_rule": m["review"]["rule"],
            "validation_macro_f1": m["validation"]["macro_f1"],
            "counts": m.get("counts"),
            "selection": self._selection(),
            "validator": {k: self.validator.meta.get(k) for k in ("version", "method", "created_at")},
        }

    def _selection(self) -> dict | None:
        p = self.models_dir / "selected.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
