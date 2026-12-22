"""Grad-CAM correctness: alignment through EXIF rotation + centre crop, flat maps, hooks."""
from __future__ import annotations

import io

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import nn

from croppulse_ml.checkpoint import LoadedModel
from croppulse_ml.gradcam import GradCAM, heatmap_rgba
from croppulse_ml.transforms import TransformSpec, center_square_box, normalize_orientation


class RedDetector(nn.Module):
    """Activation = redness at 1/16 resolution; class 2 score = mean redness."""

    def __init__(self):
        super().__init__()
        conv = nn.Conv2d(3, 1, 1, bias=False)
        with torch.no_grad():
            conv.weight[:] = torch.tensor([1.0, -0.5, -0.5]).view(1, 3, 1, 1)
        self.features = nn.Sequential(conv, nn.AvgPool2d(16))
        self.pool = nn.AdaptiveAvgPool2d(1)
        lin = nn.Linear(1, 4)
        with torch.no_grad():
            lin.weight[:] = torch.tensor([[0.0], [0.0], [5.0], [0.0]])
            lin.bias[:] = 0
        self.classifier = nn.Sequential(nn.Flatten(), lin)

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


class Constant(nn.Module):
    """Spatially uniform activations -> Grad-CAM is flat."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(3, 2, 1), nn.AdaptiveAvgPool2d(7))
        with torch.no_grad():
            self.features[0].weight.zero_()
            self.features[0].bias[:] = torch.tensor([1.0, 2.0])
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(2, 4))

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def loaded(model, layer):
    model.eval()
    return LoadedModel(model=model, meta={"gradcam_layer": layer}, spec=TransformSpec(), path=None)  # type: ignore[arg-type]


def test_heatmap_peak_lands_on_the_red_patch_after_exif_rotation_and_crop():
    # Landscape photo saved with EXIF orientation 6 (display = rotated 90° clockwise).
    stored = Image.new("RGB", (480, 320), (40, 150, 60))
    # After rotation the displayed image is 320 x 480; we want the patch at display (x 60..120, y 220..280).
    # Display (x, y) <- stored (y, W_disp - 1 - x) for orientation 6, i.e. stored x = y_disp, stored y = 319 - x_disp.
    d = ImageDraw.Draw(stored)
    d.rectangle([220, 319 - 120, 280, 319 - 60], fill=(230, 20, 20))
    exif = Image.Exif()
    exif[0x0112] = 6
    buf = io.BytesIO()
    stored.save(buf, "JPEG", quality=95, exif=exif.tobytes())
    img = normalize_orientation(Image.open(io.BytesIO(buf.getvalue())))
    assert img.size == (320, 480)
    arr = np.asarray(img)
    assert arr[250, 90, 0] > 180 and arr[250, 90, 1] < 80  # sanity: patch where expected

    cam = GradCAM(loaded(RedDetector(), "features.1")).compute(img, target_index=2)
    assert not cam.flat and cam.grid == (14, 14)
    left, top, right, bottom = cam.crop_box
    assert (left, top, right, bottom) == center_square_box(320, 480) == (0, 80, 320, 400)
    up = cam.upsampled(right - left)
    py, px = np.unravel_index(up.argmax(), up.shape)
    x_img, y_img = left + px, top + py
    assert 50 <= x_img <= 130 and 210 <= y_img <= 290, (x_img, y_img)


def test_flat_map_is_reported_not_stretched():
    img = Image.new("RGB", (256, 256), (100, 120, 90))
    cam = GradCAM(loaded(Constant(), "features.1")).compute(img)
    assert cam.flat
    assert float(cam.cam.max()) == 0.0
    assert np.asarray(heatmap_rgba(cam, 32))[..., 3].max() == 0


def test_hooks_are_removed_and_parameters_untouched():
    model = RedDetector()
    before = [p.detach().clone() for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)  # mimics a frozen backbone
    g = GradCAM(loaded(model, "features.1"))
    g.compute(Image.new("RGB", (224, 224), (200, 30, 30)), target_index=2)
    assert not g.layer._forward_hooks
    for a, b in zip(before, model.parameters()):
        assert torch.equal(a, b)
    assert all(p.grad is None for p in model.parameters())
