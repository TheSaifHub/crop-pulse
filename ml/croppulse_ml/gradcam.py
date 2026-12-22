"""Grad-CAM (Selvaraju et al., 2017, arXiv:1610.02391) for the predicted class.

* Gradients are enabled for this pass only (``torch.enable_grad``) even when the
  backbone was frozen during training: the input tensor requires grad, so the graph
  through the frozen layers is built without changing any parameter.
* Hooks are always removed (``finally``).
* A flat map (no positive evidence after ReLU) is reported as flat, never stretched.
* The map is computed on the exact 224×224 model input, which is the centre square
  of the stored photo, so it maps back onto ``crop_box`` without drift.

Interpretation: a coarse indication of regions that increased the class score at
one convolutional layer. It is not a segmentation of damaged tissue, a severity
measure or proof of disease.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .checkpoint import LoadedModel
from .labels import DISPLAY_LABELS
from .models import get_module
from .transforms import center_square_box, eval_tensor

FLAT_EPS = 1e-8


@dataclass
class CamResult:
    cam: np.ndarray  # float32 in [0,1], shape (grid_h, grid_w)
    target_index: int
    flat: bool
    raw_max: float
    layer: str
    ms: float
    crop_box: tuple[int, int, int, int]

    @property
    def grid(self) -> tuple[int, int]:
        return int(self.cam.shape[0]), int(self.cam.shape[1])

    def upsampled(self, size: int) -> np.ndarray:
        t = torch.from_numpy(self.cam)[None, None]
        return F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)[0, 0].numpy()


class GradCAM:
    def __init__(self, loaded: LoadedModel, layer: str | None = None):
        self.loaded = loaded
        self.model = loaded.model
        self.layer_name = layer or loaded.meta.get("gradcam_layer")
        self.layer = get_module(self.model, self.layer_name)

    def compute(self, img: Image.Image, target_index: int | None = None) -> CamResult:
        self.model.eval()
        acts: dict[str, torch.Tensor] = {}
        grads: dict[str, torch.Tensor] = {}

        def fwd_hook(_m, _inp, out):
            acts["a"] = out
            out.register_hook(lambda g: grads.__setitem__("g", g))

        handle = self.layer.register_forward_hook(fwd_hook)
        t0 = time.perf_counter()
        try:
            with torch.enable_grad():
                x = eval_tensor(img, self.loaded.spec).unsqueeze(0).requires_grad_(True)
                logits = self.model(x)
                idx = int(logits.argmax(1).item()) if target_index is None else int(target_index)
                self.model.zero_grad(set_to_none=True)
                logits[0, idx].backward()
            a, g = acts["a"].detach()[0], grads["g"].detach()[0]
            weights = g.mean(dim=(1, 2))
            cam = torch.relu((weights[:, None, None] * a).sum(0))
        finally:
            handle.remove()
            self.model.zero_grad(set_to_none=True)
        raw_max = float(cam.max())
        rng = float(cam.max() - cam.min())
        flat = raw_max <= FLAT_EPS or rng <= FLAT_EPS * max(1.0, raw_max)
        cam_np = np.zeros(cam.shape, np.float32) if flat else ((cam - cam.min()) / rng).numpy().astype(np.float32)
        ms = (time.perf_counter() - t0) * 1000
        return CamResult(cam_np, idx, flat, raw_max, self.layer_name, ms, center_square_box(*img.size))


# --------------------------------------------------------------------- rendering
# Turbo colormap (Mikhailov, Google 2019) polynomial approximation, input t in [0,1].
_TR = np.array([0.13572138, 4.61539260, -42.66032258, 132.13108234, -152.94239396, 59.28637943])
_TG = np.array([0.09140261, 2.19418839, 4.84296658, -14.18503333, 4.27729857, 2.82956604])
_TB = np.array([0.10667330, 12.64194608, -60.58204836, 110.36276771, -89.90310912, 27.34824973])


def turbo(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0, 1)
    powers = np.stack([t ** i for i in range(6)], axis=-1)
    rgb = np.stack([powers @ _TR, powers @ _TG, powers @ _TB], axis=-1)
    return np.clip(rgb, 0, 1)


def heatmap_rgba(result: CamResult, size: int = 448) -> Image.Image:
    """Coloured RGBA overlay; weak responses fade to transparent so the leaf stays visible."""
    if result.flat:
        return Image.new("RGBA", (size, size), (0, 0, 0, 0))
    m = result.upsampled(size)
    rgb = turbo(m)
    alpha = np.clip((m - 0.08) / 0.55, 0, 1) ** 0.85 * 0.95
    rgba = np.concatenate([rgb, alpha[..., None]], axis=-1)
    return Image.fromarray((rgba * 255).astype(np.uint8), "RGBA")


def crop_view(img: Image.Image, box: tuple[int, int, int, int], size: int = 448) -> Image.Image:
    return img.crop(box).resize((size, size), Image.LANCZOS)


def overlay(img: Image.Image, result: CamResult, size: int = 448, strength: float = 0.6) -> Image.Image:
    base = crop_view(img, result.crop_box, size).convert("RGBA")
    heat = heatmap_rgba(result, size)
    if strength < 1:
        a = np.asarray(heat).copy()
        a[..., 3] = (a[..., 3] * strength).astype(np.uint8)
        heat = Image.fromarray(a, "RGBA")
    return Image.alpha_composite(base, heat).convert("RGB")


def explanation(result: CamResult) -> str:
    gh, gw = result.grid
    label = DISPLAY_LABELS[result.target_index]
    if result.flat:
        return (f"The attention map is flat for “{label}”: no region increased the score at layer {result.layer} "
                f"({gh}×{gw} grid), so no overlay is drawn. This does not mean the prediction is wrong or right.")
    return (f"Warmer colours mark regions that most increased the model's score for “{label}” at layer {result.layer} "
            f"(a coarse {gh}×{gw} grid, smoothly upsampled to the model's square view). It is a rough indication of "
            f"influence — not a map of damaged tissue, a severity measure, or proof of disease. Attention on the "
            f"background or leaf edge is a warning sign that the model may rely on photo conditions.")
