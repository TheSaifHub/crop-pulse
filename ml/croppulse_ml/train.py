"""Training: ``python -m croppulse_ml.train --profile quick --arch all``.

* Checkpoints are selected on validation macro F1 only.
* The 'Needs review' threshold is fixed on validation data before any test-set use.
* MobileNetV3-Small: frozen ImageNet backbone with BatchNorm in eval mode; pooled
  features are cached for K augmented views per training image (augmentation stays
  training-only). ``--finetune-last-block`` (default for the full profile) also trains
  the last inverted-residual block and the final 1x1 conv, without feature caching.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import platform
import random
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import psutil
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .checkpoint import save_checkpoint
from .dataset import ImageDataset, items_for, read_manifest
from .labels import NUM_CLASSES
from .metrics import classification_report, macro_f1
from .models import ARCHITECTURES, build_model, count_parameters, set_bn_eval
from .paths import ProfilePaths, repo_root
from .review import choose_threshold
from .transforms import TransformSpec, train_transform

SEED = 42

BUDGETS = {
    "quick": {
        "simple_cnn": {"epochs": 40, "patience": 10, "batch_size": 32, "lr": 2e-3, "weight_decay": 1e-4},
        "mobilenet_v3_small": {"epochs": 80, "patience": 20, "batch_size": 64, "lr": 1e-3, "weight_decay": 1e-4,
                               "augmented_views": 10},
    },
    "full": {
        "simple_cnn": {"epochs": 30, "patience": 8, "batch_size": 32, "lr": 2e-3, "weight_decay": 1e-4},
        "mobilenet_v3_small": {"epochs": 15, "patience": 5, "batch_size": 32, "lr": 1e-3, "backbone_lr": 3e-4,
                               "weight_decay": 1e-4, "augmented_views": 4},
    },
}


def log(msg: str) -> None:
    print(f"[train] {msg}", flush=True)


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def rss_mb() -> float:
    return psutil.Process().memory_info().rss / 1e6


def cpu_name() -> str:
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def hardware_info() -> dict:
    return {
        "cpu": cpu_name(),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / 1e9, 1),
        "os": ("Windows 11" if platform.system() == "Windows" and int(platform.version().split(".")[-1]) >= 22000
               else f"{platform.system()} {platform.release()}"),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torch_threads": torch.get_num_threads(),
    }


@torch.inference_mode()
def predict_probs(model: nn.Module, x: torch.Tensor, batch: int = 64) -> np.ndarray:
    model.eval()
    out = [torch.softmax(model(x[i:i + batch]), dim=1) for i in range(0, len(x), batch)]
    return torch.cat(out).numpy()


def stack_eval(ds: ImageDataset) -> tuple[torch.Tensor, np.ndarray]:
    xs, ys = zip(*(ds[i] for i in range(len(ds))))
    return torch.stack(xs), np.array(ys)


# ----------------------------------------------------------------- simple CNN
def train_simple_cnn(train_ds, xv, yv, budget, history):
    model = build_model("simple_cnn")
    opt = torch.optim.AdamW(model.parameters(), lr=budget["lr"], weight_decay=budget["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=budget["epochs"])
    loss_fn = nn.CrossEntropyLoss()
    g = torch.Generator().manual_seed(SEED)
    loader = DataLoader(train_ds, batch_size=budget["batch_size"], shuffle=True, generator=g, num_workers=0)
    best = (-1.0, None, 0)
    stale = 0
    for epoch in range(1, budget["epochs"] + 1):
        model.train()
        t0, total, n = time.time(), 0.0, 0
        for xb, yb in loader:
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(yb)
            n += len(yb)
        sched.step()
        f1 = macro_f1(yv, predict_probs(model, xv).argmax(1))
        history.append({"epoch": epoch, "train_loss": total / n, "val_macro_f1": f1, "epoch_s": round(time.time() - t0, 2)})
        log(f"simple_cnn epoch {epoch:02d} loss {total / n:.4f} val macroF1 {f1:.4f} ({time.time() - t0:.1f}s, rss {rss_mb():.0f} MB)")
        if f1 > best[0]:
            best, stale = (f1, copy.deepcopy(model.state_dict()), epoch), 0
        else:
            stale += 1
            if stale >= budget["patience"]:
                log(f"early stop at epoch {epoch}")
                break
    model.load_state_dict(best[1])
    return model, best[2]


# ----------------------------------------------------------------- MobileNetV3 (frozen backbone, cached features)
def _pooled(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    return torch.flatten(model.avgpool(model.features(x)), 1)


@torch.inference_mode()
def extract_features(model, ds: ImageDataset, transform, views: int, batch: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    feats, labels = [], []
    for v in range(views):
        torch.manual_seed(SEED + v)
        xs = [transform(ds.image(i)) if transform else ds[i][0] for i in range(len(ds))]
        ys = [ds.items[i].label_index for i in range(len(ds))]
        x = torch.stack(xs)
        feats.append(torch.cat([_pooled(model, x[i:i + batch]) for i in range(0, len(x), batch)]))
        labels.append(torch.tensor(ys))
    return torch.cat(feats), torch.cat(labels)


def train_mobilenet_frozen(train_ds, val_ds, budget, history, cache_dir: Path, fingerprint: str):
    model = build_model("mobilenet_v3_small", pretrained=True)
    for p in model.features.parameters():
        p.requires_grad_(False)
    model.eval()  # backbone BN in eval mode throughout
    views = budget["augmented_views"]
    key = hashlib.sha256(f"{fingerprint}|{views}|{TransformSpec().to_dict()}|v1".encode()).hexdigest()[:16]
    cache_file = cache_dir / f"mobilenet_v3_small_features_{key}.pt"
    t0 = time.time()
    cache_hit = cache_file.exists()
    if cache_hit:
        cached = torch.load(cache_file, weights_only=True)
        ftr, ytr, fv, yv = cached["ftr"], cached["ytr"], cached["fv"], cached["yv"]
        cold_extraction_s = float(cached.get("extraction_s", 0.0))
        log(f"reusing cached features {cache_file.name} (first extraction took {cold_extraction_s:.1f}s)")
    else:
        ftr, ytr = extract_features(model, train_ds, train_transform(), views)
        fv, yv = extract_features(model, val_ds, None, 1)
        cold_extraction_s = time.time() - t0
        cache_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"ftr": ftr, "ytr": ytr, "fv": fv, "yv": yv, "extraction_s": cold_extraction_s}, cache_file)
    feature_s = time.time() - t0
    log(f"features: train {tuple(ftr.shape)} ({views} augmented views), val {tuple(fv.shape)} in {feature_s:.1f}s")

    head = model.classifier
    # Re-seed so head training is identical whether features were just extracted or loaded from cache.
    torch.manual_seed(SEED)
    opt = torch.optim.AdamW(head.parameters(), lr=budget["lr"], weight_decay=budget["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=budget["epochs"])
    loss_fn = nn.CrossEntropyLoss()
    g = torch.Generator().manual_seed(SEED)
    loader = DataLoader(TensorDataset(ftr, ytr), batch_size=budget["batch_size"], shuffle=True, generator=g)
    yv_np = yv.numpy()
    best, stale = (-1.0, None, 0), 0
    for epoch in range(1, budget["epochs"] + 1):
        head.train()
        t1, total, n = time.time(), 0.0, 0
        for fb, yb in loader:
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(head(fb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(yb)
            n += len(yb)
        sched.step()
        head.eval()
        with torch.inference_mode():
            f1 = macro_f1(yv_np, head(fv).argmax(1).numpy())
        history.append({"epoch": epoch, "train_loss": total / n, "val_macro_f1": f1, "epoch_s": round(time.time() - t1, 3)})
        if epoch % 5 == 0 or epoch == 1:
            log(f"mobilenet head epoch {epoch:02d} loss {total / n:.4f} val macroF1 {f1:.4f}")
        if f1 > best[0]:
            best, stale = (f1, copy.deepcopy(head.state_dict()), epoch), 0
        else:
            stale += 1
            if stale >= budget["patience"]:
                log(f"early stop at epoch {epoch}")
                break
    head.load_state_dict(best[1])
    model.eval()
    return model, best[2], {"feature_extraction_s": round(feature_s, 1), "feature_cache": cache_file.name,
                            "feature_cache_hit": cache_hit,
                            "cold_feature_extraction_s": round(cold_extraction_s, 1)}


def train_mobilenet_finetune(train_ds, xv, yv, budget, history):
    model = build_model("mobilenet_v3_small", pretrained=True)
    trainable_blocks = [model.features[11], model.features[12]]
    for p in model.features.parameters():
        p.requires_grad_(False)
    for blk in trainable_blocks:
        for p in blk.parameters():
            p.requires_grad_(True)
    params = [
        {"params": [p for b in trainable_blocks for p in b.parameters()], "lr": budget["backbone_lr"]},
        {"params": model.classifier.parameters(), "lr": budget["lr"]},
    ]
    opt = torch.optim.AdamW(params, weight_decay=budget["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=budget["epochs"])
    loss_fn = nn.CrossEntropyLoss()
    g = torch.Generator().manual_seed(SEED)
    loader = DataLoader(train_ds, batch_size=budget["batch_size"], shuffle=True, generator=g, num_workers=0)
    best, stale = (-1.0, None, 0), 0
    for epoch in range(1, budget["epochs"] + 1):
        model.train()
        set_bn_eval(model)  # all BatchNorm statistics stay frozen
        t0, total, n = time.time(), 0.0, 0
        for xb, yb in loader:
            with torch.no_grad():
                h = model.features[:11](xb)
            h = model.features[12](model.features[11](h))
            logits = model.classifier(torch.flatten(model.avgpool(h), 1))
            loss = loss_fn(logits, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item() * len(yb)
            n += len(yb)
        sched.step()
        f1 = macro_f1(yv, predict_probs(model, xv).argmax(1))
        history.append({"epoch": epoch, "train_loss": total / n, "val_macro_f1": f1, "epoch_s": round(time.time() - t0, 2)})
        log(f"mobilenet finetune epoch {epoch:02d} loss {total / n:.4f} val macroF1 {f1:.4f} ({time.time() - t0:.1f}s)")
        if f1 > best[0]:
            best, stale = (f1, copy.deepcopy(model.state_dict()), epoch), 0
        else:
            stale += 1
            if stale >= budget["patience"]:
                break
    model.load_state_dict(best[1])
    model.eval()
    return model, best[2]


# ----------------------------------------------------------------- driver
def train_one(arch: str, profile: str, finetune: bool) -> dict:
    seed_everything()
    paths = ProfilePaths(profile)
    report = json.loads(paths.data_report.read_text(encoding="utf-8"))
    fingerprint = report["dataset_fingerprint"]
    manifest = read_manifest(paths.manifest)
    train_items, val_items = items_for(manifest, "train"), items_for(manifest, "val")
    budget = dict(BUDGETS[profile][arch])
    log(f"{arch}: train {len(train_items)} / val {len(val_items)} images; budget {budget}")
    t_load = time.time()
    val_ds = ImageDataset(val_items)
    xv, yv = stack_eval(val_ds)
    history: list[dict] = []
    extra: dict = {}
    t0 = time.time()
    if arch == "simple_cnn":
        train_ds = ImageDataset(train_items, transform=train_transform())
        model, best_epoch = train_simple_cnn(train_ds, xv, yv, budget, history)
        mode = "trained from scratch"
    elif finetune:
        train_ds = ImageDataset(train_items, transform=train_transform())
        model, best_epoch = train_mobilenet_finetune(train_ds, xv, yv, budget, history)
        mode = "ImageNet init; last block + head fine-tuned; BatchNorm frozen"
    else:
        train_ds = ImageDataset(train_items)
        model, best_epoch, extra = train_mobilenet_frozen(train_ds, val_ds, budget, history, paths.features_dir, fingerprint)
        mode = "ImageNet init; frozen backbone (BatchNorm eval); new head trained on cached features"
    train_s = time.time() - t0
    val_probs = predict_probs(model, xv)
    val_metrics = classification_report(yv, val_probs.argmax(1))
    review = choose_threshold(val_probs, yv)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad) if arch == "simple_cnn" else None
    meta = {
        "run_id": run_id,
        "architecture": arch,
        "profile": profile,
        "pilot": profile == "quick",
        "seed": SEED,
        "dataset_fingerprint": fingerprint,
        "transform": TransformSpec().to_dict(),
        "train_augmentation": "center square -> RandomResizedCrop(0.75-1.0) -> flips -> rotation 15 deg -> ColorJitter",
        "training_mode": mode,
        "finetune_last_block": bool(finetune and arch == "mobilenet_v3_small"),
        "hyperparameters": budget,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "train_time_s": round(train_s, 1),
        # Cold-start equivalent: adds the original feature-extraction time when cached features were reused.
        "cold_train_time_s": round(train_s - extra.get("feature_extraction_s", 0.0) + extra.get("cold_feature_extraction_s", 0.0), 1)
        if extra else round(train_s, 1),
        "train_time_note": "wall-clock training time including any feature extraction; cached features reduce later runs",
        "data_load_s": round(t0 - t_load, 1),
        "parameters": count_parameters(model),
        "trainable_parameters": trainable,
        "counts": {"train": len(train_items), "val": len(val_items)},
        "validation": {k: v for k, v in val_metrics.items()},
        "review": review,
        "hardware": hardware_info(),
        "created_at": datetime.now(timezone.utc).isoformat(),
        **extra,
    }
    ckpt = paths.checkpoint(arch)
    save_checkpoint(ckpt, model, meta)
    (paths.models_dir / f"{arch}_history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
    log(f"{arch}: best epoch {best_epoch}, val macroF1 {val_metrics['macro_f1']:.4f}, acc {val_metrics['accuracy']:.4f}, "
        f"review threshold {review['threshold']:.3f} (val coverage {review['val_coverage']:.2%}), train {train_s:.1f}s -> {ckpt}")
    return meta


def write_selection(profile: str) -> dict | None:
    """Serve the architecture with the higher validation macro F1 (ties -> fewer parameters)."""
    paths = ProfilePaths(profile)
    cands = []
    for arch in ARCHITECTURES:
        side = paths.checkpoint(arch).with_suffix(".json")
        if paths.checkpoint(arch).exists() and side.exists():
            m = json.loads(side.read_text(encoding="utf-8"))
            cands.append((m["validation"]["macro_f1"], -m["parameters"], arch, m))
    if not cands:
        return None
    cands.sort(reverse=True)
    f1, _, arch, m = cands[0]
    sel = {
        "architecture": arch,
        "checkpoint": paths.checkpoint(arch).name,
        "run_id": m["run_id"],
        "reason": "highest validation macro F1 (ties: fewer parameters); test data not used",
        "validation_macro_f1": {c[2]: c[0] for c in cands},
        "selected_at": datetime.now(timezone.utc).isoformat(),
    }
    paths.selected.write_text(json.dumps(sel, indent=2), encoding="utf-8")
    log(f"serving model: {arch} (val macro F1 {f1:.4f})")
    return sel


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", choices=["quick", "full"], default="quick")
    ap.add_argument("--arch", choices=[*ARCHITECTURES, "all"], default="all")
    ap.add_argument("--finetune-last-block", action=argparse.BooleanOptionalAction, default=None,
                    help="MobileNet: also train the last block (default: on for full, off for quick)")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = library default)")
    args = ap.parse_args(argv)
    os.environ.setdefault("TORCH_HOME", str(repo_root() / "data" / "torch-cache"))
    if args.threads:
        torch.set_num_threads(args.threads)
    paths = ProfilePaths(args.profile)
    if not paths.manifest.exists():
        log(f"Manifest missing: run `python -m croppulse_ml.prepare_data --profile {args.profile}` first")
        return 2
    finetune = args.finetune_last_block if args.finetune_last_block is not None else args.profile == "full"
    archs = ARCHITECTURES if args.arch == "all" else (args.arch,)
    summary = {}
    for arch in archs:
        meta = train_one(arch, args.profile, finetune)
        summary[arch] = {"val_macro_f1": meta["validation"]["macro_f1"], "train_time_s": meta["train_time_s"]}
    write_selection(args.profile)
    summary_path = paths.models_dir / "training_summary.json"
    merged = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    merged.update(summary)
    summary_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
