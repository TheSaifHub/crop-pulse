"""Single-image inference used by the API server (and checked against evaluation)."""
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .checkpoint import IncompatibleCheckpoint, LoadedModel, load_checkpoint
from .labels import DISPLAY_LABELS, SOURCE_LABELS
from .review import review_status
from .transforms import center_square_box, eval_tensor


@dataclass
class Prediction:
    probs: list[float]
    predicted_index: int
    top_score: float
    review_status: str
    review_threshold: float
    inference_ms: float
    crop_box: tuple[int, int, int, int]

    @property
    def predicted_display(self) -> str:
        return DISPLAY_LABELS[self.predicted_index]

    @property
    def predicted_source(self) -> str:
        return SOURCE_LABELS[self.predicted_index]


class Predictor:
    """Wraps one locked checkpoint. Thread-safe; loaded once per process."""

    def __init__(self, loaded: LoadedModel):
        self.loaded = loaded
        self.model = loaded.model.eval()
        self._lock = threading.Lock()

    @classmethod
    def from_selection(cls, models_dir: Path) -> "Predictor":
        sel_path = models_dir / "selected.json"
        if not sel_path.exists():
            raise FileNotFoundError(f"No trained model selected ({sel_path} missing)")
        sel = json.loads(sel_path.read_text(encoding="utf-8"))
        loaded = load_checkpoint(models_dir / sel["checkpoint"])
        if loaded.run_id != sel["run_id"]:
            raise IncompatibleCheckpoint(
                f"selected.json names run {sel['run_id']} but {sel['checkpoint']} holds run {loaded.run_id}; re-run training"
            )
        return cls(loaded)

    def predict(self, img: Image.Image) -> Prediction:
        """``img`` must already be EXIF-corrected RGB (see transforms.normalize_orientation)."""
        with self._lock, torch.inference_mode():
            t0 = time.perf_counter()
            x = eval_tensor(img, self.loaded.spec).unsqueeze(0)
            probs = torch.softmax(self.model(x), dim=1)[0].numpy().astype(np.float64)
            ms = (time.perf_counter() - t0) * 1000
        idx = int(probs.argmax())
        top = float(probs[idx])
        thr = self.loaded.review_threshold
        return Prediction(
            probs=[float(p) for p in probs],
            predicted_index=idx,
            top_score=top,
            review_status=review_status(top, thr),
            review_threshold=thr,
            inference_ms=ms,
            crop_box=center_square_box(*img.size),
        )
