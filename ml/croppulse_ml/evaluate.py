"""Evaluation of the locked models: ``python -m croppulse_ml.evaluate --profile quick``.

Both architectures are scored on the *same* untouched examples:

* quick profile -> ``pilot_test`` (independent subset reserved from the published
  training partition; the official test set is left untouched) — labelled *pilot*.
* full profile  -> the published ``official_test`` partition (final evaluation), plus
  the pilot subset for continuity.

Outputs (machine-readable, used by the UI and the results sheet):
``eval/results.json`` and ``eval/predictions_<arch>_<split>.jsonl``.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from .checkpoint import load_checkpoint
from .dataset import ImageDataset, items_for, read_manifest
from .gradcam import GradCAM
from .inference import Predictor
from .labels import DISPLAY_LABELS
from .metrics import classification_report
from .models import ARCHITECTURES, DISPLAY_NAMES
from .paths import ProfilePaths
from .review import selective_summary
from .train import hardware_info, predict_probs, stack_eval

SPLIT_TEXT = {
    "pilot_test": "Pilot evaluation subset — leaf groups held out from the published training partition (never used for fitting, selection or thresholds)",
    "official_test": "Published PlantVillage test partition (final evaluation; full profile only)",
}


def log(msg: str) -> None:
    print(f"[evaluate] {msg}", flush=True)


def percentile(xs: list[float], q: float) -> float:
    return float(np.percentile(np.array(xs), q))


def measure_latency(predictor: Predictor, images, warmup: int, n: int) -> dict:
    for i in range(warmup):
        predictor.predict(images[i % len(images)])
    times = []
    for i in range(n):
        t0 = time.perf_counter()
        predictor.predict(images[i % len(images)])
        times.append((time.perf_counter() - t0) * 1000)
    return {
        "batch_size": 1,
        "warmup": warmup,
        "samples": n,
        "median_ms": statistics.median(times),
        "p95_ms": percentile(times, 95),
        "mean_ms": statistics.fmean(times),
        "min_ms": min(times),
        "includes": "preprocessing (crop, resize, normalise) + forward pass + softmax",
    }


def measure_gradcam(cam: GradCAM, images, warmup: int, n: int) -> dict:
    for i in range(warmup):
        cam.compute(images[i % len(images)])
    times = [cam.compute(images[i % len(images)]).ms for i in range(n)]
    return {"warmup": warmup, "samples": n, "median_ms": statistics.median(times), "p95_ms": percentile(times, 95),
            "layer": cam.layer_name}


def evaluate_split(arch: str, paths: ProfilePaths, split: str, ds: ImageDataset, x: torch.Tensor, y: np.ndarray,
                   latency_cfg: dict | None) -> dict:
    ckpt_path = paths.checkpoint(arch)
    loaded = load_checkpoint(ckpt_path)
    probs = predict_probs(loaded.model, x)
    pred = probs.argmax(1)
    report = classification_report(y, pred)
    threshold = loaded.review_threshold
    selective = selective_summary(probs, y, threshold)

    # Consistency: the serving path (single image) must match batch evaluation.
    predictor = Predictor(loaded)
    check_idx = list(range(min(8, len(ds))))
    max_diff = max(float(np.abs(np.array(predictor.predict(ds.image(i)).probs) - probs[i]).max()) for i in check_idx)

    out_file = paths.eval_dir / f"predictions_{arch}_{split}.jsonl"
    with open(out_file, "w", encoding="utf-8") as fh:
        for i, item in enumerate(ds.items):
            fh.write(json.dumps({
                "sample_id": item.sample_id,
                "leaf_group": item.leaf_group,
                "reference": DISPLAY_LABELS[int(y[i])],
                "predicted": DISPLAY_LABELS[int(pred[i])],
                "probs": [round(float(p), 6) for p in probs[i]],
                "top_score": round(float(probs[i].max()), 6),
                "accepted": bool(probs[i].max() >= threshold),
            }) + "\n")
    res = {
        "metrics": report,
        "selective": selective,
        "serving_consistency_max_abs_diff": max_diff,
        "predictions_file": out_file.name,
    }
    if latency_cfg:
        images = [ds.image(i) for i in range(len(ds))]
        res["latency"] = measure_latency(predictor, images, latency_cfg["warmup"], latency_cfg["n"])
        res["gradcam_latency"] = measure_gradcam(GradCAM(loaded), images, latency_cfg["cam_warmup"], latency_cfg["cam_n"])
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", choices=["quick", "full"], default="quick")
    ap.add_argument("--latency-samples", type=int, default=200)
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    paths = ProfilePaths(args.profile)
    archs = [a for a in ARCHITECTURES if paths.checkpoint(a).exists()]
    if not archs:
        log(f"No checkpoints in {paths.models_dir}. Run training first.")
        return 2
    paths.eval_dir.mkdir(parents=True, exist_ok=True)
    manifest = read_manifest(paths.manifest)
    splits = ["pilot_test"] + (["official_test"] if args.profile == "full" else [])
    primary = "official_test" if args.profile == "full" else "pilot_test"
    data_report = json.loads(paths.data_report.read_text(encoding="utf-8"))
    selected = json.loads(paths.selected.read_text(encoding="utf-8")) if paths.selected.exists() else None

    results = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "profile": args.profile,
        "pilot": args.profile == "quick",
        "primary_split": primary,
        "splits": {},
        "hardware": hardware_info(),
        "dataset": {"counts": data_report["counts"], "fingerprint": data_report["dataset_fingerprint"],
                    "revisions": data_report["revisions"], "audit": {k: data_report["audit"][k] for k in (
                        "published_train_test_shared_groups", "quarantined_images",
                        "exact_duplicates_quarantined_across_splits", "group_overlap_between_splits", "leaf_id_status")}},
        "selected": selected,
        "models": {},
        "notes": [
            "Selection of epochs and of the served architecture used validation macro F1 only.",
            "The review threshold was fixed on validation data before these test examples were scored.",
            "Results come from controlled PlantVillage leaf photos (single leaf, plain background) and will not transfer "
            "directly to field photos with clutter, multiple leaves, other diseases or different cameras.",
        ],
    }
    for split in splits:
        items = items_for(manifest, split)
        if not items:
            continue
        log(f"{split}: {len(items)} images")
        ds = ImageDataset(items)
        x, y = stack_eval(ds)
        results["splits"][split] = {"n": len(items), "description": SPLIT_TEXT[split],
                                    "per_class": {DISPLAY_LABELS[c]: int((y == c).sum()) for c in range(len(DISPLAY_LABELS))}}
        for arch in archs:
            meta = json.loads(paths.checkpoint(arch).with_suffix(".json").read_text(encoding="utf-8"))
            lat = None
            if split == primary:
                lat = {"warmup": 20, "n": args.latency_samples, "cam_warmup": 5, "cam_n": max(20, args.latency_samples // 4)}
            t0 = time.time()
            res = evaluate_split(arch, paths, split, ds, x, y, lat)
            m = results["models"].setdefault(arch, {
                "display_name": DISPLAY_NAMES[arch],
                "run_id": meta["run_id"],
                "training_mode": meta["training_mode"],
                "parameters": meta["parameters"],
                "size_mb": round(paths.checkpoint(arch).stat().st_size / 1e6, 2),
                "train_time_s": meta.get("cold_train_time_s", meta["train_time_s"]),
                "train_time_this_run_s": meta["train_time_s"],
                "feature_cache_hit": meta.get("feature_cache_hit"),
                "feature_extraction_s": meta.get("feature_extraction_s"),
                "best_epoch": meta["best_epoch"],
                "epochs_run": meta["epochs_run"],
                "hyperparameters": meta["hyperparameters"],
                "validation": {k: meta["validation"][k] for k in ("accuracy", "macro_f1", "n")},
                "review": meta["review"],
                "served": bool(selected and selected["architecture"] == arch),
                "splits": {},
            })
            m["splits"][split] = res
            r = res["metrics"]
            log(f"  {arch}: acc {r['accuracy']:.4f} macroF1 {r['macro_f1']:.4f} | coverage {res['selective']['coverage']:.2%} "
                f"accepted-error {res['selective']['accepted_error']} | consistency {res['serving_consistency_max_abs_diff']:.2e}"
                + (f" | latency median {res['latency']['median_ms']:.1f} ms p95 {res['latency']['p95_ms']:.1f} ms" if "latency" in res else "")
                + f" ({time.time() - t0:.1f}s)")
    (paths.eval_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    log(f"wrote {paths.eval_dir / 'results.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
