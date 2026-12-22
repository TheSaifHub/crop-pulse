"""Manifest-driven image datasets (images are read from the local cache)."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

from .paths import image_cache
from .transforms import TransformSpec, eval_tensor, normalize_orientation


@dataclass(frozen=True)
class Item:
    sample_id: str
    relpath: str
    label_index: int
    split: str
    leaf_group: str
    sha256: str


def read_manifest(path: Path) -> list[Item]:
    with open(path, encoding="utf-8") as fh:
        return [
            Item(r["sample_id"], r["relpath"], int(r["label_index"]), r["split"], r["leaf_group"], r["sha256"])
            for r in csv.DictReader(fh)
        ]


def items_for(manifest: list[Item], split: str) -> list[Item]:
    return [it for it in manifest if it.split == split]


def load_image(relpath: str, cache: Path | None = None) -> Image.Image:
    with Image.open((cache or image_cache()) / relpath) as im:
        return normalize_orientation(im)


class ImageDataset(Dataset):
    """Loads every image once into memory (small CPU datasets) and applies a transform."""

    def __init__(self, items: list[Item], transform=None, spec: TransformSpec = TransformSpec(), cache: Path | None = None,
                 preload: bool = True):
        self.items = items
        self.cache = cache
        self.spec = spec
        self.transform = transform
        self._images = [load_image(it.relpath, cache) for it in items] if preload else None

    def __len__(self) -> int:
        return len(self.items)

    def image(self, i: int) -> Image.Image:
        return self._images[i] if self._images is not None else load_image(self.items[i].relpath, self.cache)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        img = self.image(i)
        x = self.transform(img) if self.transform else eval_tensor(img, self.spec)
        return x, self.items[i].label_index
