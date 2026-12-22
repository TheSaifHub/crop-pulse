"""Image preprocessing shared by training, evaluation, serving and Grad-CAM.

Preprocessing is defined in two explicit steps so that heatmaps can be aligned
exactly with what the model saw:

1. ``center_square_box`` picks the largest centred square of the (EXIF-corrected)
   photo, in integer pixel coordinates of that photo.
2. That square is resized to ``INPUT_SIZE`` and normalised.

Because the crop happens in original-image coordinates, a heatmap computed on the
224 x 224 input maps back onto the crop box with no rounding drift.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from PIL import Image, ImageOps
from torchvision.transforms import v2 as T

INPUT_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class TransformSpec:
    input_size: int = INPUT_SIZE
    mean: tuple[float, float, float] = IMAGENET_MEAN
    std: tuple[float, float, float] = IMAGENET_STD
    crop: str = "center_square"
    resample: str = "bilinear"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["mean"] = list(self.mean)
        d["std"] = list(self.std)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "TransformSpec":
        return cls(
            input_size=int(d["input_size"]),
            mean=tuple(d["mean"]),
            std=tuple(d["std"]),
            crop=d.get("crop", "center_square"),
            resample=d.get("resample", "bilinear"),
        )


def center_square_box(width: int, height: int) -> tuple[int, int, int, int]:
    """Largest centred square as (left, top, right, bottom) in integer pixels."""
    side = min(width, height)
    left = (width - side) // 2
    top = (height - side) // 2
    return left, top, left + side, top + side


def normalize_orientation(img: Image.Image) -> Image.Image:
    """Apply EXIF orientation and convert to RGB."""
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def model_view(img: Image.Image, spec: TransformSpec = TransformSpec()) -> Image.Image:
    """The exact RGB image (input_size square) the model receives, before normalisation."""
    box = center_square_box(*img.size)
    return img.crop(box).resize((spec.input_size, spec.input_size), Image.BILINEAR)


def _normalize(spec: TransformSpec):
    return T.Compose([T.ToImage(), T.ToDtype(torch.float32, scale=True), T.Normalize(spec.mean, spec.std)])


def eval_tensor(img: Image.Image, spec: TransformSpec = TransformSpec()) -> torch.Tensor:
    """Deterministic preprocessing used for validation, test and serving. Returns CxHxW."""
    return _normalize(spec)(model_view(img, spec))


def train_transform(spec: TransformSpec = TransformSpec()):
    """Augmentation used only on training images (never on val/test/demo)."""
    norm = _normalize(spec)
    aug = T.Compose(
        [
            T.RandomResizedCrop(spec.input_size, scale=(0.75, 1.0), ratio=(0.9, 1.1), antialias=True),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomRotation(15),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.02),
        ]
    )

    def apply(img: Image.Image) -> torch.Tensor:
        box = center_square_box(*img.size)
        return norm(aug(img.crop(box)))

    return apply
