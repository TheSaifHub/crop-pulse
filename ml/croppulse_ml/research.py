"""Research analyses on the primary test split (pilot_test for quick, official_test for full).

``python -m croppulse_ml.research --profile quick`` writes ``eval/research.json`` and
figures under ``docs/figures/``. Every number is computed here from real model
outputs; nothing is copied or estimated.

1. Uncertainty: 95% bootstrap CIs that resample *leaf groups* (images of one leaf
   are not independent), plus a paired CI for the macro-F1 difference.
2. Paired comparison: McNemar's exact test on the same test images.
3. Selective prediction: risk–coverage curves and AURC.
4. Calibration: ECE / NLL / reliability bins, and temperature scaling fitted on
   the validation split only (analysis only; the app shows raw softmax scores).
5. Robustness: synthetic blur, brightness, JPEG, noise and rotation.
6. Grad-CAM attention (heuristic): share of attention on a saturation-based leaf
   mask. This mask is not a lesion annotation; the measure says whether attention
   sits on the leaf rather than the background, nothing about disease regions.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import sys
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

from .checkpoint import LoadedModel, load_checkpoint
from .dataset import ImageDataset, items_for, read_manifest
from .gradcam import GradCAM, overlay
from .labels import DISPLAY_LABELS
from .metrics import macro_f1
from .models import ARCHITECTURES, DISPLAY_NAMES
from .paths import ProfilePaths, repo_root
from .review import selective_summary
from .transforms import eval_tensor, model_view

SEED = 42
BOOTSTRAP_RESAMPLES = 2000
ECE_BINS = 15

STATISTICS_NOTE = (
    "Statistical limitations: the quick profile scores a small pilot subset (a few hundred images from a few hundred "
    "leaves) of controlled PlantVillage photos. Confidence intervals resample leaf groups, but leaves photographed "
    "under the same conditions are still correlated, so intervals are likely optimistic. McNemar's test treats images "
    "as independent pairs, which overstates the effective sample size when one leaf contributes several images. "
    "No analysis here measures performance on field photos. Robustness perturbations are synthetic. The attention "
    "measure uses a heuristic colour-based leaf mask, not expert lesion annotations."
)


def log(msg: str) -> None:
    enc = getattr(sys.stdout, "encoding", None) or "utf-8"
    print(f"[research] {msg}".encode(enc, errors="replace").decode(enc), flush=True)


# ------------------------------------------------------------------ inference
@torch.inference_mode()
def logits_for(loaded: LoadedModel, images: list[Image.Image], batch: int = 32) -> np.ndarray:
    model = loaded.model.eval()
    out = []
    for i in range(0, len(images), batch):
        x = torch.stack([eval_tensor(im, loaded.spec) for im in images[i:i + batch]])
        out.append(model(x).double())
    return torch.cat(out).numpy()


def softmax(z: np.ndarray, t: float = 1.0) -> np.ndarray:
    z = z / t
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


# ------------------------------------------------------------------ 1. bootstrap
def group_bootstrap(y: np.ndarray, preds: dict[str, np.ndarray], groups: list[str], n: int = BOOTSTRAP_RESAMPLES) -> dict:
    rng = np.random.default_rng(SEED)
    uniq = sorted(set(groups))
    idx_by_group = {g: [] for g in uniq}
    for i, g in enumerate(groups):
        idx_by_group[g].append(i)
    members = [np.array(idx_by_group[g]) for g in uniq]
    archs = list(preds)
    stats = {a: {"accuracy": [], "macro_f1": []} for a in archs}
    diffs = []
    for _ in range(n):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([members[k] for k in pick])
        yy = y[idx]
        f1s = {}
        for a in archs:
            pp = preds[a][idx]
            stats[a]["accuracy"].append(float((pp == yy).mean()))
            f1s[a] = macro_f1(yy, pp)
            stats[a]["macro_f1"].append(f1s[a])
        if len(archs) == 2:
            diffs.append(f1s[archs[0]] - f1s[archs[1]])

    def ci(xs, point):
        lo, hi = np.percentile(xs, [2.5, 97.5])
        return {"point": float(point), "lo": float(lo), "hi": float(hi)}

    out = {"resamples": n, "unit": f"leaf groups ({len(uniq)} groups, {len(y)} images)", "method": "percentile", "models": {}}
    for a in archs:
        out["models"][a] = {"accuracy": ci(stats[a]["accuracy"], (preds[a] == y).mean()),
                            "macro_f1": ci(stats[a]["macro_f1"], macro_f1(y, preds[a]))}
    if diffs:
        a, b = archs
        out["macro_f1_difference"] = {"a": a, "b": b, **ci(diffs, macro_f1(y, preds[a]) - macro_f1(y, preds[b]))}
    return out


# ------------------------------------------------------------------ 2. McNemar
def mcnemar_exact(y: np.ndarray, pa: np.ndarray, pb: np.ndarray, a: str, b: str) -> dict:
    ca, cb = pa == y, pb == y
    only_a, only_b = int((ca & ~cb).sum()), int((~ca & cb).sum())
    n = only_a + only_b
    k = min(only_a, only_b)
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    if p < 0.05:
        better = DISPLAY_NAMES.get(a, a) if only_a > only_b else DISPLAY_NAMES.get(b, b)
        interp = (f"The disagreement is unlikely under equal error rates (p < 0.05): {better} is more accurate on these "
                  "images. Images from one leaf are not independent, so treat this as indicative.")
    else:
        interp = ("No significant difference at the 5% level on this sample; this is not evidence that the models are "
                  "equally accurate (the test has little power with few disagreements).")
    return {"a": a, "b": b, "both_correct": int((ca & cb).sum()), "both_wrong": int((~ca & ~cb).sum()),
            "only_a": only_a, "only_b": only_b, "discordant": n, "p_value": float(p), "interpretation": interp}


# ------------------------------------------------------------------ 3. risk–coverage
def risk_coverage(y: np.ndarray, probs: np.ndarray, threshold: float, points: int = 60) -> dict:
    conf = probs.max(1)
    pred = probs.argmax(1)
    order = np.argsort(-conf, kind="stable")
    err = (pred[order] != y[order]).astype(float)
    k = np.arange(1, len(y) + 1)
    risk = np.cumsum(err) / k
    cov = k / len(y)
    aurc = float(risk.mean())
    # Oracle: all errors deferred first -> lowest achievable AURC for this error count.
    n_err = int(err.sum())
    oracle = np.concatenate([np.zeros(len(y) - n_err), np.ones(n_err)])
    oracle_aurc = float((np.cumsum(oracle) / k).mean())
    i80 = int(np.ceil(0.8 * len(y))) - 1
    sel = selective_summary(probs, y, threshold)
    step = max(1, len(y) // points)
    curve = [{"coverage": float(cov[i]), "risk": float(risk[i])} for i in range(0, len(y), step)]
    if curve[-1]["coverage"] != 1.0:
        curve.append({"coverage": 1.0, "risk": float(risk[-1])})
    return {"aurc": aurc, "oracle_aurc": oracle_aurc, "excess_aurc": aurc - oracle_aurc,
            "error_at_full_coverage": float(risk[-1]), "error_at_80_coverage": float(risk[i80]),
            "served_threshold": {"threshold": threshold, "coverage": sel["coverage"], "accepted_error": sel["accepted_error"]},
            "curve": curve}


# ------------------------------------------------------------------ 4. calibration
def reliability(y: np.ndarray, probs: np.ndarray, bins: int = ECE_BINS) -> tuple[float, list[dict]]:
    conf = probs.max(1)
    correct = probs.argmax(1) == y
    edges = np.linspace(0, 1, bins + 1)
    ece, rows = 0.0, []
    for i in range(bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1]) if i else (conf >= edges[0]) & (conf <= edges[1])
        if not m.any():
            continue
        acc, cf = float(correct[m].mean()), float(conf[m].mean())
        ece += m.mean() * abs(acc - cf)
        rows.append({"lo": float(edges[i]), "hi": float(edges[i + 1]), "count": int(m.sum()), "confidence": cf, "accuracy": acc})
    return float(ece), rows


def nll(y: np.ndarray, probs: np.ndarray) -> float:
    return float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1)).mean())


def fit_temperature(z_val: np.ndarray, y_val: np.ndarray) -> float:
    grid = np.exp(np.linspace(np.log(0.05), np.log(20), 400))
    losses = [nll(y_val, softmax(z_val, t)) for t in grid]
    t = float(grid[int(np.argmin(losses))])
    lo, hi = t / 1.05, t * 1.05  # golden-section refinement
    for _ in range(40):
        m1, m2 = lo + (hi - lo) * 0.382, lo + (hi - lo) * 0.618
        if nll(y_val, softmax(z_val, m1)) < nll(y_val, softmax(z_val, m2)):
            hi = m2
        else:
            lo = m1
    return (lo + hi) / 2


def calibration(z_test: np.ndarray, y: np.ndarray, z_val: np.ndarray, y_val: np.ndarray) -> dict:
    p = softmax(z_test)
    t = fit_temperature(z_val, y_val)
    ps = softmax(z_test, t)
    ece, bins = reliability(y, p)
    ece_s, bins_s = reliability(y, ps)
    return {"ece": ece, "nll": nll(y, p), "temperature": t, "ece_temperature_scaled": ece_s,
            "nll_temperature_scaled": nll(y, ps), "mean_confidence": float(p.max(1).mean()),
            "accuracy": float((p.argmax(1) == y).mean()), "bins": bins, "bins_temperature_scaled": bins_s,
            "fit_on": f"validation split ({len(y_val)} images)"}


# ------------------------------------------------------------------ 5. robustness
def _jpeg(im: Image.Image, q: int) -> Image.Image:
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=q)
    buf.seek(0)
    with Image.open(buf) as j:
        return j.convert("RGB")


def _noise(im: Image.Image, sigma: float, rng: np.random.Generator) -> Image.Image:
    a = np.asarray(im, np.float32) / 255
    a = np.clip(a + rng.normal(0, sigma, a.shape), 0, 1)
    return Image.fromarray((a * 255).round().astype(np.uint8))


def perturbations() -> dict:
    return {
        "Clean": lambda im, r: im,
        "Blur (radius 1.5)": lambda im, r: im.filter(ImageFilter.GaussianBlur(1.5)),
        "Blur (radius 3)": lambda im, r: im.filter(ImageFilter.GaussianBlur(3)),
        "Darker (×0.6)": lambda im, r: ImageEnhance.Brightness(im).enhance(0.6),
        "Brighter (×1.4)": lambda im, r: ImageEnhance.Brightness(im).enhance(1.4),
        "JPEG quality 20": lambda im, r: _jpeg(im, 20),
        "Gaussian noise σ=0.06": lambda im, r: _noise(im, 0.06, r),
        "Rotation 30°": lambda im, r: im.rotate(30, resample=Image.BILINEAR, fillcolor=(128, 128, 128)),
        "Rotation 90°": lambda im, r: im.rotate(90, expand=True),
    }


def robustness(loaded: dict[str, LoadedModel], images: list[Image.Image], y: np.ndarray) -> dict:
    out = {"models": {a: {} for a in loaded}, "conditions": list(perturbations())}
    for name, fn in perturbations().items():
        rng = np.random.default_rng(SEED)
        imgs = [fn(im, rng) for im in images]
        for a, lm in loaded.items():
            p = softmax(logits_for(lm, imgs))
            pred = p.argmax(1)
            sel = selective_summary(p, y, lm.review_threshold)
            out["models"][a][name] = {"accuracy": float((pred == y).mean()), "macro_f1": macro_f1(y, pred),
                                      "coverage": sel["coverage"], "accepted_error": sel["accepted_error"]}
        log(f"robustness: {name} done")
    out["note"] = ("Synthetic perturbations applied to the original photo before the model's own crop and resize. They "
                   "probe sensitivity to image quality; they are not a substitute for field photos.")
    return out


# ------------------------------------------------------------------ 6. attention (heuristic)
def _otsu(v: np.ndarray) -> float:
    hist, edges = np.histogram(v, bins=64, range=(0, 1))
    p = hist / hist.sum()
    w = np.cumsum(p)
    mu = np.cumsum(p * (edges[:-1] + edges[1:]) / 2)
    between = (mu[-1] * w - mu) ** 2 / np.clip(w * (1 - w), 1e-9, None)
    return float(edges[int(np.argmax(between)) + 1])


def leaf_mask(view: Image.Image) -> np.ndarray:
    """Heuristic leaf mask on the model's 224×224 view.

    PlantVillage backgrounds are near-neutral grey; leaves (green, yellow, brown) differ in chromaticity.
    Background chromaticity is estimated from the image border; each pixel's chromaticity distance from it
    is thresholded with Otsu (shadows keep the background's chromaticity, so they stay background). Very dark
    pixels are decided by their neighbours. Then closing, largest connected component, holes filled.
    """
    a = np.asarray(view.convert("RGB"), np.float32) / 255
    total = a.sum(-1, keepdims=True)
    chroma = a / np.clip(total, 1e-3, None)
    border = np.concatenate([chroma[:6].reshape(-1, 3), chroma[-6:].reshape(-1, 3),
                             chroma[:, :6].reshape(-1, 3), chroma[:, -6:].reshape(-1, 3)])
    bg = np.median(border, 0)
    d = np.linalg.norm(chroma - bg, axis=-1)
    bright = total[..., 0] > 0.12
    thr = max(0.03, _otsu(np.clip(d[bright] / 0.35, 0, 1)) * 0.35)
    m = (d > thr) & bright
    img = Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.MedianFilter(5))
    img = img.filter(ImageFilter.MaxFilter(7)).filter(ImageFilter.MinFilter(7))
    m = np.asarray(img) > 127
    h, w = m.shape
    # Largest 4-connected component.
    seen = np.zeros_like(m)
    best: list[tuple[int, int]] = []
    for sy in range(0, h, 4):
        for sx in range(0, w, 4):
            if m[sy, sx] and not seen[sy, sx]:
                comp, q = [], deque([(sy, sx)])
                seen[sy, sx] = True
                while q:
                    yy, xx = q.popleft()
                    comp.append((yy, xx))
                    for ny, nx in ((yy + 1, xx), (yy - 1, xx), (yy, xx + 1), (yy, xx - 1)):
                        if 0 <= ny < h and 0 <= nx < w and m[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = True
                            q.append((ny, nx))
                if len(comp) > len(best):
                    best = comp
    out = np.zeros_like(m)
    if best:
        ys, xs = zip(*best)
        out[list(ys), list(xs)] = True
    # Fill holes: background reachable from the border stays background.
    outside = np.zeros_like(out)
    q = deque([(y0, x0) for y0 in range(h) for x0 in (0, w - 1)] + [(y0, x0) for x0 in range(w) for y0 in (0, h - 1)])
    for y0, x0 in q:
        if not out[y0, x0]:
            outside[y0, x0] = True
    q = deque([p for p in q if outside[p]])
    while q:
        yy, xx = q.popleft()
        for ny, nx in ((yy + 1, xx), (yy - 1, xx), (yy, xx + 1), (yy, xx - 1)):
            if 0 <= ny < h and 0 <= nx < w and not out[ny, nx] and not outside[ny, nx]:
                outside[ny, nx] = True
                q.append((ny, nx))
    return ~outside


def attention(loaded: dict[str, LoadedModel], images: list[Image.Image], y: np.ndarray, fig_dir: Path) -> dict:
    views = [model_view(im, next(iter(loaded.values())).spec) for im in images]
    size = views[0].size[0]
    masks = [leaf_mask(v) for v in views]
    out = {"models": {}, "mask_method": "Otsu threshold on HSV saturation in the model view, closing, largest component, "
                                        "holes filled", "per_image": {}}
    montage_cams = {}
    for a, lm in loaded.items():
        cam = GradCAM(lm)
        on, area, ratio, off_major, peak_on, flat = [], [], [], 0, 0, 0
        per = []
        for i, (im, mask) in enumerate(zip(images, masks)):
            r = cam.compute(im)
            if r.flat:
                flat += 1
                per.append(None)
                continue
            heat = r.upsampled(size)
            heat = np.clip(heat, 0, None)
            total = heat.sum()
            share = float(heat[mask].sum() / total) if total > 0 else 0.0
            a_share = float(mask.mean())
            on.append(share)
            area.append(a_share)
            ratio.append(share / a_share if a_share > 0 else float("nan"))
            off_major += share < 0.5
            py, px = np.unravel_index(int(np.argmax(heat)), heat.shape)
            peak_on += bool(mask[py, px])
            per.append(round(share, 4))
            if i < 8:
                montage_cams.setdefault(a, []).append(r)
        n = len(on)
        out["models"][a] = {
            "n": n, "flat_maps": flat,
            "mean_on_leaf_share": float(np.mean(on)) if n else None,
            "median_on_leaf_share": float(np.median(on)) if n else None,
            "mean_leaf_area_share": float(np.mean(area)) if n else None,
            "mean_ratio": float(np.nanmean(ratio)) if n else None,
            "share_mostly_background": off_major / n if n else None,
            "peak_on_leaf": peak_on / n if n else None,
            "layer": cam.layer_name,
        }
        out["per_image"][a] = per
        log(f"attention: {a} done ({n} maps, {flat} flat)")
    out["note"] = ("Heuristic: attention share is the fraction of the (min–max normalised, ReLU) Grad-CAM map that falls "
                   "inside a colour-based leaf mask. A ratio above 1 means attention concentrates on the leaf more than "
                   "its area alone would predict. The mask is not a lesion annotation, so this says nothing about whether "
                   "the model looks at diseased tissue. Mask quality can be reviewed in attention-mask-check.png (16 images); the "
                   "mask can miss parts of very dark leaves, which lowers the on-leaf share for those images.")
    _mask_montage(views[:8], masks[:8], {a: c for a, c in montage_cams.items()}, images[:8], fig_dir / "attention-masks.png")
    # Mask-only check sheet: 16 images spread over the split (deterministic stride) for visual quality review.
    step = max(1, len(views) // 16)
    pick = list(range(0, len(views), step))[:16]
    halves = [pick[:8], pick[8:]]
    sheets = []
    for k, idx in enumerate(halves):
        if idx:
            f = fig_dir / f"_mask_check_{k}.png"
            _mask_montage([views[i] for i in idx], [masks[i] for i in idx], {}, [], f)
            sheets.append(f)
    if sheets:
        ims = [Image.open(f) for f in sheets]
        combo = Image.new("RGB", (max(i.width for i in ims), sum(i.height for i in ims)), (255, 253, 248))
        y0 = 0
        for im in ims:
            combo.paste(im, (0, y0))
            y0 += im.height
            im.close()
        combo.save(fig_dir / "attention-mask-check.png", optimize=True)
        for f in sheets:
            f.unlink()
    out["mask_check_indices"] = pick
    return out


def _mask_montage(views, masks, cams, images, path: Path) -> None:
    tile = 160
    rows = 1 + len(cams)
    sheet = Image.new("RGB", (tile * len(views), tile * rows + 22 * rows), (255, 253, 248))
    d = ImageDraw.Draw(sheet)
    labels = ["Leaf mask (heuristic): background dimmed, boundary magenta"] + [f"Grad-CAM · {DISPLAY_NAMES.get(a, a)}" for a in cams]
    for c, (v, m) in enumerate(zip(views, masks)):
        # Background dimmed, leaf kept, mask boundary drawn in magenta.
        a = np.asarray(v, np.float32)
        a[~m] = a[~m] * 0.3
        eroded = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(5))) > 127
        a[m & ~eroded] = (230, 40, 160)
        sheet.paste(Image.fromarray(a.astype(np.uint8)).resize((tile, tile)), (c * tile, 22))
    for r, (a, cs) in enumerate(cams.items(), start=1):
        for c, (im, res) in enumerate(zip(images, cs)):
            sheet.paste(overlay(im, res, size=tile), (c * tile, r * (tile + 22) + 22))
    for r, text in enumerate(labels):
        d.text((6, r * (tile + 22) + 5), text, fill=(28, 51, 38))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, optimize=True)


# ------------------------------------------------------------------ figures
def figures(res: dict, fig_dir: Path, archs: list[str]) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"mobilenet_v3_small": "#2E7D4F", "simple_cnn": "#7A5BB5"}
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9aa39c",
                         "axes.labelcolor": "#4b5d51", "xtick.color": "#4b5d51", "ytick.color": "#4b5d51"})
    made = []
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for a in archs:
        c = res["risk_coverage"][a]["curve"]
        ax.plot([p["coverage"] for p in c], [p["risk"] for p in c], color=colors.get(a), lw=2,
                label=f"{DISPLAY_NAMES.get(a, a)} (AURC {res['risk_coverage'][a]['aurc']:.3f})")
        st = res["risk_coverage"][a]["served_threshold"]
        ax.scatter([st["coverage"]], [st["accepted_error"]], color=colors.get(a), s=28, zorder=3, edgecolor="white")
    ax.set_xlabel("Coverage (share of images the model decides alone)")
    ax.set_ylabel("Error among accepted images")
    ax.set_xlim(0, 1.01)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False)
    ax.set_title("Risk–coverage (dots: served review threshold)", fontsize=9.5, loc="left")
    fig.tight_layout()
    fig.savefig(fig_dir / "risk-coverage.png", dpi=160)
    plt.close(fig)
    made.append("risk-coverage.png")

    fig, axes = plt.subplots(1, len(archs), figsize=(4.2 * len(archs), 3.5), squeeze=False)
    for ax, a in zip(axes[0], archs):
        cal = res["calibration"][a]
        ax.plot([0, 1], [0, 1], color="#c9c1ae", lw=1, ls="--")
        for key, style, lab in (("bins", "-", f"raw (ECE {cal['ece']:.3f})"),
                                ("bins_temperature_scaled", ":", f"T={cal['temperature']:.2f} (ECE {cal['ece_temperature_scaled']:.3f})")):
            b = [x for x in cal[key] if x["count"] >= 3]
            ax.plot([x["confidence"] for x in b], [x["accuracy"] for x in b], style, marker="o", ms=3.5,
                    color=colors.get(a), lw=1.8, label=lab)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("Mean top score in bin")
        ax.set_ylabel("Accuracy in bin")
        ax.set_title(DISPLAY_NAMES.get(a, a), fontsize=9.5, loc="left")
        ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(fig_dir / "reliability.png", dpi=160)
    plt.close(fig)
    made.append("reliability.png")

    rb = res["robustness"]
    conds = rb["conditions"]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    x = np.arange(len(conds))
    w = 0.38
    for k, a in enumerate(archs):
        ax.bar(x + (k - (len(archs) - 1) / 2) * w, [rb["models"][a][c]["macro_f1"] for c in conds], w * 0.92,
               color=colors.get(a), label=DISPLAY_NAMES.get(a, a))
    ax.set_xticks(x, conds, rotation=30, ha="right")
    ax.set_ylabel("Macro F1")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, ncol=2, loc="lower left")
    fig.tight_layout()
    fig.savefig(fig_dir / "robustness.png", dpi=160)
    plt.close(fig)
    made.append("robustness.png")
    return made


# ------------------------------------------------------------------ main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--profile", choices=["quick", "full"], default="quick")
    ap.add_argument("--skip-attention", action="store_true")
    args = ap.parse_args(argv)
    torch.manual_seed(SEED)
    t0 = time.time()
    paths = ProfilePaths(args.profile)
    results = json.loads((paths.eval_dir / "results.json").read_text(encoding="utf-8"))
    split = results["primary_split"]
    archs = [a for a in ARCHITECTURES if paths.checkpoint(a).exists() and a in results["models"]]
    loaded = {a: load_checkpoint(paths.checkpoint(a)) for a in archs}
    for a, lm in loaded.items():
        if lm.run_id != results["models"][a]["run_id"]:
            log(f"{a}: checkpoint run {lm.run_id} differs from results.json ({results['models'][a]['run_id']}); re-run evaluate")
            return 2
    manifest = read_manifest(paths.manifest)
    test_items, val_items = items_for(manifest, split), items_for(manifest, "val")
    test_ds, val_ds = ImageDataset(test_items), ImageDataset(val_items)
    images = [test_ds.image(i) for i in range(len(test_ds))]
    y = np.array([it.label_index for it in test_items])
    y_val = np.array([it.label_index for it in val_items])
    groups = [it.leaf_group for it in test_items]
    log(f"{split}: {len(y)} images in {len(set(groups))} leaf groups; val {len(y_val)} images")

    z = {a: logits_for(lm, images) for a, lm in loaded.items()}
    z_val = {a: logits_for(lm, [val_ds.image(i) for i in range(len(val_ds))]) for a, lm in loaded.items()}
    probs = {a: softmax(z[a]) for a in archs}
    preds = {a: probs[a].argmax(1) for a in archs}
    # Consistency with the stored evaluation (same images, same model).
    for a in archs:
        stored = results["models"][a]["splits"][split]["metrics"]["accuracy"]
        if abs(stored - float((preds[a] == y).mean())) > 1e-9:
            log(f"{a}: accuracy {float((preds[a] == y).mean()):.4f} differs from results.json {stored:.4f}")
            return 3

    fig_dir = repo_root() / "docs" / "figures" / args.profile
    fig_dir.mkdir(parents=True, exist_ok=True)
    out: dict = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "profile": args.profile, "split": split, "n": int(len(y)), "leaf_groups": len(set(groups)),
        "run_ids": {a: loaded[a].run_id for a in archs},
        "statistics_note": STATISTICS_NOTE,
    }
    out["bootstrap"] = group_bootstrap(y, preds, groups)
    log("bootstrap done")
    if len(archs) == 2:
        out["mcnemar"] = mcnemar_exact(y, preds[archs[0]], preds[archs[1]], archs[0], archs[1])
    out["risk_coverage"] = {a: risk_coverage(y, probs[a], loaded[a].review_threshold) for a in archs}
    out["calibration"] = {a: calibration(z[a], y, z_val[a], y_val) for a in archs}
    log("selective prediction and calibration done")
    out["robustness"] = robustness(loaded, images, y)
    if not args.skip_attention:
        out["attention"] = attention(loaded, images, y, fig_dir)
    out["figures"] = [f"docs/figures/{args.profile}/{f}" for f in figures(out, fig_dir, archs)]
    if "attention" in out:
        out["figures"] += [f"docs/figures/{args.profile}/attention-masks.png", f"docs/figures/{args.profile}/attention-mask-check.png"]
    out["runtime_s"] = round(time.time() - t0, 1)
    (paths.eval_dir / "research.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    log(f"wrote {paths.eval_dir / 'research.json'} in {out['runtime_s']} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
