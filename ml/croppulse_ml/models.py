"""Model architectures.

* ``simple_cnn`` — compact CNN trained from scratch (~0.4 M parameters).
* ``mobilenet_v3_small`` — torchvision MobileNetV3-Small initialised with ImageNet
  weights; the final classifier layer is replaced by a new 4-class layer.
"""
from __future__ import annotations

import torch
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from .labels import NUM_CLASSES

ARCHITECTURES = ("simple_cnn", "mobilenet_v3_small")
DISPLAY_NAMES = {"simple_cnn": "Compact CNN (from scratch)", "mobilenet_v3_small": "MobileNetV3-Small (transfer)"}
# Spatial convolutional layer used for Grad-CAM (module path inside the model).
GRADCAM_LAYERS = {"simple_cnn": "features.4", "mobilenet_v3_small": "features.12"}


def _block(cin: int, cout: int, pool: bool = True) -> nn.Sequential:
    layers: list[nn.Module] = [
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    ]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


class SimpleCNN(nn.Module):
    """224 -> stem/2 (112) -> 56 -> 28 -> 14 -> conv (14x14 map) -> GAP -> linear."""

    def __init__(self, num_classes: int = NUM_CLASSES, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Sequential(nn.Conv2d(3, 24, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(24), nn.ReLU(inplace=True)),
            _block(24, 32),
            _block(32, 64),
            _block(64, 128),
            _block(128, 192, pool=False),  # features.4 -> 14x14 Grad-CAM layer
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(192, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(x)))


def build_model(arch: str, *, pretrained: bool = False) -> nn.Module:
    """Construct an architecture. ``pretrained`` fetches ImageNet weights (training only)."""
    if arch == "simple_cnn":
        return SimpleCNN()
    if arch == "mobilenet_v3_small":
        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        model = mobilenet_v3_small(weights=weights)
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, NUM_CLASSES)
        return model
    raise ValueError(f"Unknown architecture {arch!r}; expected one of {ARCHITECTURES}")


def get_module(model: nn.Module, path: str) -> nn.Module:
    mod: nn.Module = model
    for part in path.split("."):
        mod = mod[int(part)] if part.isdigit() else getattr(mod, part)  # type: ignore[index]
    return mod


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def set_bn_eval(module: nn.Module) -> None:
    """Keep BatchNorm statistics frozen (used for frozen/fine-tuned backbones)."""
    for m in module.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()
