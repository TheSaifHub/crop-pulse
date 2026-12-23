"""Does cropping to the leaf, or replacing its background, make field photos safe to score?

Validation images only. Decision rule fixed before the first run: adopt a variant only if, on field photos it newly
accepts, disease accuracy has a 95% lower bound of at least 80% (photos of unsupported conditions count as errors),
and it accepts no more unsupported images than the current pipeline.

    python -m croppulse_ml.validator.preprocess_study --profile quick
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from ..labels import DISPLAY_LABELS
from ..inference import Predictor
from ..transforms import normalize_orientation
from .data import load_manifest, local_path, validator_dir
from .runtime import FILE_NAME, InputValidator

VARIANTS = ("current", "leaf_crop", "leaf_crop_plain_background")


def otsu(v: np.ndarray) -> float:
    h, e = np.histogram(v, 128)
    p, c = h / h.sum(), (e[:-1] + e[1:]) / 2
    w, m = np.cumsum(p), np.cumsum(p * c)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (m[-1] * w - m) ** 2 / (w * (1 - w))
    return float(c[np.nanargmax(np.where(np.isfinite(s), s, -1))])


def leaf_mask(img: Image.Image) -> np.ndarray | None:
    """Largest central region of plant colour (green, yellow or brown), holes filled. None if there is no clear region."""
    small = img.copy()
    small.thumbnail((320, 320))
    a = np.asarray(small, dtype=np.float32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    veg = np.maximum(r, g) - b  # leaf tissue and lesions have little blue; cloth, slate and sky do not
    m = ndi.binary_opening(veg > max(otsu(veg), 12), iterations=2)
    m = ndi.binary_fill_holes(ndi.binary_closing(m, iterations=4))
    lab, n = ndi.label(m)
    if not n:
        return None
    h, w = m.shape
    yy, xx = np.mgrid[:h, :w]
    central = np.exp(-(((yy - h / 2) / h) ** 2 + ((xx - w / 2) / w) ** 2) * 4)
    best = lab == 1 + int(np.argmax(ndi.sum(central, lab, range(1, n + 1))))
    if not 0.05 <= best.mean() <= 0.97:
        return None
    return np.asarray(Image.fromarray((best * 255).astype(np.uint8)).resize(img.size, Image.BILINEAR)) > 127


def variant(img: Image.Image, name: str, background: tuple[int, int, int]) -> Image.Image:
    if name == "current":
        return img
    m = leaf_mask(img)
    if m is None:
        return img
    a = np.asarray(img)
    if name.endswith("background"):
        a = np.where(m[..., None], a, np.array(background, dtype=np.uint8))
    ys, xs = np.where(m)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    side = int(max(y1 - y0, x1 - x0) * 1.08)
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    out = np.empty((side, side, 3), dtype=np.uint8)
    out[:] = background
    top, left = cy - side // 2, cx - side // 2
    sy, sx = max(0, top), max(0, left)
    ey, ex = min(a.shape[0], top + side), min(a.shape[1], left + side)
    out[sy - top:ey - top, sx - left:ex - left] = a[sy:ey, sx:ex]
    return Image.fromarray(out)


def wilson(k: int, n: int) -> list[float]:
    if not n:
        return [0.0, 1.0]
    z, p = 1.96, k / n
    d, c, r = 1 + z * z / n, p + z * z / (2 * n), z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5
    return [round((c - r) / d, 3), round((c + r) / d, 3)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="quick")
    args = ap.parse_args()
    out = validator_dir(args.profile)
    models = out.parent / "models"
    validator = InputValidator.load(models / FILE_NAME)
    predictor = Predictor.from_selection(models)
    rows = load_manifest(args.profile)
    rng = random.Random(7)
    train = [r for r in rows if r["split"] == "train" and r["role"] == "tomato_supported"]
    edge = [np.asarray(Image.open(local_path(r)).convert("RGB"))[:6].reshape(-1, 3).mean(0) for r in rng.sample(train, 80)]
    background = tuple(int(x) for x in np.median(edge, axis=0))
    picked = []
    for role, cap in (("tomato_field", 999), ("tomato_supported", 150), ("tomato_other_condition", 117), ("other_leaf", 260), ("not_leaf", 90)):
        have = [r for r in rows if r["split"] == "val" and r["role"] == role]
        picked += rng.sample(have, min(cap, len(have)))
    tally = {v: defaultdict(lambda: {"n": 0, "accepted": 0, "correct": 0, "confident": 0, "confident_correct": 0}) for v in VARIANTS}
    scored = {v: [0, 0] for v in VARIANTS}
    for r in picked:
        img = normalize_orientation(Image.open(local_path(r)))
        img.thumbnail((1024, 1024))
        for v in VARIANTS:
            view = variant(img, v, background)
            t = tally[v][r["role"]]
            t["n"] += 1
            ok = validator.validate(view).accepted
            truth = r["supported_label"]
            if not ok and not (r["role"] == "tomato_field" and truth):
                continue
            p = predictor.predict(view)
            hit = p.predicted_display == truth
            if r["role"] == "tomato_field" and truth:
                scored[v][0] += hit
                scored[v][1] += 1
            if ok:
                sure = p.review_status == "accepted"
                t["accepted"] += 1
                t["correct"] += hit
                t["confident"] += sure
                t["confident_correct"] += sure and hit
    res = {"split": "val", "rule": __doc__.split("\n\n")[1].replace("\n", " "), "background_rgb": background, "labels": list(DISPLAY_LABELS), "variants": {}}
    base = sum(tally["current"][k]["accepted"] for k in ("other_leaf", "not_leaf", "tomato_other_condition"))
    for v in VARIANTS:
        f = tally[v]["tomato_field"]
        bad = sum(tally[v][k]["accepted"] for k in ("other_leaf", "not_leaf", "tomato_other_condition"))
        ci = wilson(f["correct"], f["accepted"])
        res["variants"][v] = {"by_role": {k: dict(x) for k, x in tally[v].items()}, "field_accuracy_ci95": ci,
                              "field_accuracy_if_all_scored": scored[v], "unsupported_accepted": bad,
                              "adopt": v != "current" and ci[0] >= 0.8 and bad <= base}
    (out / "preprocess_study.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
