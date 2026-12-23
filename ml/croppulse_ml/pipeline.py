"""End-to-end preparation: ``python -m croppulse_ml.pipeline --profile quick``.

data -> train (both architectures) -> evaluate -> research analyses -> input validator -> results sheet.
Resumable: valid cached artifacts are reused (downloads, features, checkpoints whose
dataset fingerprint matches, evaluation newer than its checkpoints). ``--retrain``
forces training; ``--fresh-features`` drops the MobileNet feature cache first.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .checkpoint import IncompatibleCheckpoint, load_checkpoint
from .models import ARCHITECTURES
from .paths import ProfilePaths, repo_root


def log(msg: str) -> None:
    print(f"[prepare] {msg}", flush=True)


def run(module: str, *args: str) -> None:
    cmd = [sys.executable, "-m", module, *args]
    log("$ " + " ".join(cmd[1:]))
    rc = subprocess.call(cmd, cwd=str(repo_root()))
    if rc != 0:
        raise SystemExit(rc)


def checkpoint_is_current(paths: ProfilePaths, arch: str, fingerprint: str) -> bool:
    p = paths.checkpoint(arch)
    if not p.exists():
        return False
    try:
        loaded = load_checkpoint(p)
    except (IncompatibleCheckpoint, FileNotFoundError) as exc:
        log(f"{arch}: existing checkpoint unusable ({exc}); retraining")
        return False
    if loaded.meta.get("dataset_fingerprint") != fingerprint:
        log(f"{arch}: checkpoint was trained on different data; retraining")
        return False
    return True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", choices=["quick", "full"], default="quick")
    ap.add_argument("--local-dir")
    ap.add_argument("--zip")
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--fresh-features", action="store_true")
    ap.add_argument("--skip-research", action="store_true")
    ap.add_argument("--rebuild-validator", action="store_true")
    args = ap.parse_args(argv)
    t0 = time.time()
    paths = ProfilePaths(args.profile)
    if args.profile == "full":
        log("FULL profile: ~5,450 images (~100 MB) and roughly 1-3 hours of CPU training. Keep the laptop plugged in.")

    data_args = ["--profile", args.profile]
    if args.local_dir:
        data_args += ["--local-dir", args.local_dir]
    if args.zip:
        data_args += ["--zip", args.zip]
    run("croppulse_ml.prepare_data", *data_args)
    fingerprint = json.loads(paths.data_report.read_text(encoding="utf-8"))["dataset_fingerprint"]

    if args.fresh_features and paths.features_dir.exists():
        shutil.rmtree(paths.features_dir)
        log("feature cache cleared")
    trained = False
    for arch in ARCHITECTURES:
        if args.retrain or not checkpoint_is_current(paths, arch, fingerprint):
            run("croppulse_ml.train", "--profile", args.profile, "--arch", arch)
            trained = True
        else:
            log(f"{arch}: reusing current checkpoint")
    if not trained and not paths.selected.exists():
        from .train import write_selection

        write_selection(args.profile)

    results = paths.eval_dir / "results.json"
    newest_ckpt = max(paths.checkpoint(a).stat().st_mtime for a in ARCHITECTURES)
    if trained or not results.exists() or results.stat().st_mtime < newest_ckpt:
        run("croppulse_ml.evaluate", "--profile", args.profile)
    else:
        log("evaluation is newer than the checkpoints; reusing")

    if not args.skip_research:
        research = paths.eval_dir / "research.json"
        if trained or not research.exists() or research.stat().st_mtime < results.stat().st_mtime:
            run("croppulse_ml.research", "--profile", args.profile)
        else:
            log("research analyses are current; reusing")
    from .validator.runtime import FILE_NAME

    v_results = paths.base / "validator" / "results.json"
    v_ok = (paths.models_dir / FILE_NAME).exists() and v_results.exists()
    if args.rebuild_validator or not v_ok:
        log("input validator: downloads about 1.45 GB of openly licensed images on first use")
        run("croppulse_ml.validator.train", "--profile", args.profile)
    else:
        log("input validator present; reusing")
    run("croppulse_ml.report", "--profile", args.profile)
    log(f"done in {(time.time() - t0) / 60:.1f} min. Next: .\\check.ps1 -Profile {args.profile}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
