"""``python -m croppulse_api.check``: preflight before a demo (wrapped by check.ps1).

Every check runs against real files on this machine; nothing is assumed. The
whole run blocks outbound network connections so it also proves the demo works
offline. Exit code 0 only if no check FAILs (WARN is allowed).
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import shutil
import socket
import sqlite3
import sys
import tempfile
import time
from contextlib import closing, contextmanager
from pathlib import Path

GREEN, AMBER, RED, DIM, RESET = "\033[32m", "\033[33m", "\033[31m", "\033[2m", "\033[0m"


class Report:
    def __init__(self) -> None:
        self.rows: list[tuple[str, str, str]] = []

    def add(self, status: str, name: str, detail: str = "") -> None:
        self.rows.append((status, name, detail))
        color = {"PASS": GREEN, "WARN": AMBER, "FAIL": RED, "SKIP": DIM}[status]
        print(f"  {color}{status:<4}{RESET}  {name}" + (f"  {DIM}- {detail}{RESET}" if detail else ""), flush=True)

    @property
    def failed(self) -> int:
        return sum(1 for s, *_ in self.rows if s == "FAIL")


@contextmanager
def offline():
    """Refuse any non-loopback connection for the duration of the block."""
    real_connect = socket.socket.connect
    real_create = socket.create_connection
    blocked: list[str] = []

    def _host(addr) -> str:
        return addr[0] if isinstance(addr, tuple) else str(addr)

    def _ok(host: str) -> bool:
        return host in ("127.0.0.1", "::1", "localhost", "testserver") or host.startswith("127.")

    def guarded_connect(self, addr):
        if not _ok(_host(addr)):
            blocked.append(_host(addr))
            raise OSError(f"network blocked by CropPulse offline check: {addr}")
        return real_connect(self, addr)

    def guarded_create(addr, *a, **k):
        if not _ok(_host(addr)):
            blocked.append(_host(addr))
            raise OSError(f"network blocked by CropPulse offline check: {addr}")
        return real_create(addr, *a, **k)

    socket.socket.connect = guarded_connect
    socket.create_connection = guarded_create
    try:
        yield blocked
    finally:
        socket.socket.connect = real_connect
        socket.create_connection = real_create


def check_environment(rep: Report, root: Path) -> None:
    v = sys.version_info
    rep.add("PASS" if (v.major, v.minor) == (3, 11) else "WARN", "Python", f"{v.major}.{v.minor}.{v.micro} ({sys.executable})")
    try:
        import torch
        import torchvision

        rep.add("PASS", "PyTorch (CPU)", f"torch {torch.__version__}, torchvision {torchvision.__version__}, {torch.get_num_threads()} threads")
    except Exception as exc:  # noqa: BLE001
        rep.add("FAIL", "PyTorch import", str(exc))
    free = shutil.disk_usage(root).free / 1e9
    rep.add("PASS" if free > 2 else "WARN", "Free disk", f"{free:.1f} GB on {root.anchor}")
    try:
        import psutil

        vm = psutil.virtual_memory()
        rep.add("PASS" if vm.available > 1.5e9 else "WARN", "Available RAM", f"{vm.available / 1e9:.1f} of {vm.total / 1e9:.1f} GB")
    except Exception:  # noqa: BLE001
        rep.add("SKIP", "Available RAM", "psutil not installed")


def check_model(rep: Report, art: Path):
    from croppulse_ml.checkpoint import IncompatibleCheckpoint
    from croppulse_ml.inference import Predictor
    from croppulse_ml.labels import SOURCE_LABELS, check_label_order

    models = art / "models"
    try:
        pred = Predictor.from_selection(models)
    except FileNotFoundError as exc:
        rep.add("FAIL", "Trained model", f"{exc}. Run .\\prepare.ps1 -Profile {art.name}")
        return None
    except IncompatibleCheckpoint as exc:
        rep.add("FAIL", "Trained model", str(exc))
        return None
    meta = pred.loaded.meta
    rep.add("PASS", "Model checkpoint loads (weights_only)", f"{pred.loaded.version}, {meta.get('parameters', 0):,} parameters")
    try:
        check_label_order(meta["labels"])
        rep.add("PASS", "Label order", ", ".join(SOURCE_LABELS))
    except (KeyError, ValueError) as exc:
        rep.add("FAIL", "Label order", str(exc))
    thr = pred.loaded.review_threshold
    rep.add("PASS" if 0 < thr <= 1 else "FAIL", "Review threshold (from validation)", f"{thr:.4f}")
    return pred


def check_validator(rep: Report, art: Path) -> None:
    """The input validator loads, passes the held-out tomato tray and rejects obvious non-leaves."""
    from PIL import Image

    from croppulse_ml.transforms import normalize_orientation
    from croppulse_ml.validator.runtime import FILE_NAME, InputValidator

    try:
        v = InputValidator.load(art / "models" / FILE_NAME)
    except Exception as exc:  # noqa: BLE001
        rep.add("FAIL", "Input validator", f"{exc}. Run .\\prepare.ps1 -Profile {art.name}")
        return
    entries = json.loads((art / "demo_tray" / "tray.json").read_text(encoding="utf-8"))
    results = []
    for e in entries:
        with Image.open(art / "demo_tray" / e["file"]) as im:
            results.append(v.validate(normalize_orientation(im)))
    passed, ms = sum(r.accepted for r in results), sorted(r.ms for r in results)
    fakes = (Image.effect_noise((400, 300), 80).convert("RGB"), Image.linear_gradient("L").resize((400, 400)).convert("RGB"))
    leaked = sum(v.validate(f).accepted for f in fakes)
    status = "FAIL" if leaked or not passed else "PASS" if passed == len(entries) else "WARN"
    rep.add(status, "Input validator", f"{v.version}; {passed}/{len(entries)} tray leaves verified, {len(fakes) - leaked}/{len(fakes)} "
            f"synthetic non-leaves rejected, median {ms[len(ms) // 2]:.0f} ms")


def check_inference(rep: Report, art: Path, pred) -> None:
    from PIL import Image

    from croppulse_ml.paths import image_cache
    from croppulse_ml.transforms import normalize_orientation

    tray_dir = art / "demo_tray"
    tray_json = tray_dir / "tray.json"
    if not tray_json.exists():
        rep.add("FAIL", "Demo sample tray", f"{tray_json} missing")
        return
    entries = json.loads(tray_json.read_text(encoding="utf-8"))
    correct, review, ms = 0, 0, []
    for e in entries:
        with Image.open(tray_dir / e["file"]) as im:
            p = pred.predict(normalize_orientation(im))
        correct += pred_label(p) == e["display_label"]
        review += p.review_status == "needs_review"
        ms.append(p.inference_ms)
        if abs(sum(p.probs) - 1) > 1e-4:
            rep.add("FAIL", "Score normalisation", f"scores sum to {sum(p.probs):.6f} for {e['sample_id']}")
            return
    ms.sort()
    rep.add("PASS", "Sample inference (held-out demo tray)",
            f"{correct}/{len(entries)} match reference, {review} flagged Needs review, median {ms[len(ms) // 2]:.0f} ms/image")

    # Reproducibility: re-score pilot images and compare with the stored evaluation predictions.
    pred_file = art / "eval" / f"predictions_{pred.loaded.architecture}_pilot_test.jsonl"
    manifest = art / "data" / "manifest.csv"
    cache = image_cache()
    if not (pred_file.exists() and manifest.exists() and cache.exists()):
        rep.add("SKIP", "Stored predictions reproduce", "image cache or predictions file not present")
        return
    paths = {r["sample_id"]: r["relpath"] for r in csv.DictReader(manifest.open(encoding="utf-8"))}
    stored = [json.loads(line) for line in pred_file.read_text(encoding="utf-8").splitlines()[:6]]
    worst = 0.0
    for s in stored:
        img_path = cache / paths[s["sample_id"]]
        if not img_path.exists():
            rep.add("SKIP", "Stored predictions reproduce", f"{img_path.name} not in cache")
            return
        with Image.open(img_path) as im:
            p = pred.predict(normalize_orientation(im))
        worst = max(worst, max(abs(a - b) for a, b in zip(p.probs, s["probs"])))
    rep.add("PASS" if worst < 1e-4 else "FAIL", "Stored predictions reproduce", f"{len(stored)} pilot images, max abs score difference {worst:.1e}")


def pred_label(p) -> str:
    from croppulse_ml.labels import DISPLAY_LABELS

    return DISPLAY_LABELS[p.predicted_index]


def check_gradcam(rep: Report, art: Path, pred) -> None:
    import numpy as np
    from PIL import Image

    from croppulse_ml.gradcam import GradCAM, heatmap_rgba
    from croppulse_ml.transforms import center_square_box, normalize_orientation

    entries = json.loads((art / "demo_tray" / "tray.json").read_text(encoding="utf-8"))
    with Image.open(art / "demo_tray" / entries[0]["file"]) as im:
        img = normalize_orientation(im)
    res = GradCAM(pred.loaded).compute(img)
    ok = res.cam.ndim == 2 and np.isfinite(res.cam).all() and 0 <= float(res.cam.min()) and float(res.cam.max()) <= 1.0001
    ok = ok and tuple(res.crop_box) == tuple(center_square_box(*img.size))
    hm = heatmap_rgba(res, 448)
    ok = ok and hm.size == (448, 448)
    rep.add("PASS" if ok else "FAIL", "Grad-CAM heatmap",
            f"layer {res.layer}, grid {res.grid[0]}x{res.grid[1]}, aligned to model crop {res.crop_box}, {res.ms:.0f} ms"
            + (", flat map" if res.flat else ""))


def check_metrics(rep: Report, art: Path, pred) -> None:
    rp = art / "eval" / "results.json"
    if not rp.exists():
        rep.add("FAIL", "Evaluation results", f"{rp} missing")
        return
    r = json.loads(rp.read_text(encoding="utf-8"))
    m = r["models"].get(pred.loaded.architecture, {})
    if m.get("run_id") != pred.loaded.run_id:
        rep.add("FAIL", "Evaluation results match served model", f"results for run {m.get('run_id')}, serving {pred.loaded.run_id}")
        return
    split = r["primary_split"]
    s = m["splits"][split]
    met, sel = s["metrics"], s["selective"]
    rep.add("PASS", f"Measured metrics ({split}{', pilot' if r.get('pilot') else ''})",
            f"n={met['n']}, accuracy {met['accuracy']:.3f}, macro F1 {met['macro_f1']:.3f}, "
            f"coverage {sel['coverage']:.1%}, accepted-case error {sel['accepted_error']:.1%}")
    research = art / "eval" / "research.json"
    rep.add("PASS" if research.exists() else "WARN", "Research analyses", "present" if research.exists() else "eval/research.json not generated yet")


def check_frontend(rep: Report, root: Path) -> None:
    dist = root / "frontend" / "dist"
    index = dist / "index.html"
    if not index.exists():
        rep.add("FAIL", "Built interface", "frontend/dist missing - run: cd frontend; npm run build")
        return
    import re

    external = set()
    for f in dist.rglob("*"):
        if f.suffix in (".html", ".js", ".css"):
            text = f.read_text(encoding="utf-8", errors="ignore")
            # Loaded resources only: src/href/url()/import pointing at http(s).
            for m in re.finditer(r"""(?:src=|href=|url\(|import\(|from\s)["']?(https?://[^"')\s]+)""", text):
                external.add(m.group(1))
    fonts = list(dist.rglob("*.woff2"))
    if external:
        rep.add("FAIL", "Offline assets", f"external resources referenced: {sorted(external)[:3]}")
    else:
        rep.add("PASS", "Offline assets", f"no external resources; {len(fonts)} bundled font files")


def check_database(rep: Report, db_path: Path) -> None:
    """Compare the real application database with the models, then rehearse start-up on a copy.

    The real file is only opened read-only.
    """
    from .db import Base, SimPlot, make_engine, make_session_factory
    from .migrations import connect_readonly, schema_diff

    name = "Application database"
    if not db_path.exists():
        rep.add("PASS", name, f"{db_path} not created yet; the first start creates it")
        return
    tmp = Path(tempfile.mkdtemp(prefix="croppulse-dbcheck-"))
    try:
        copy = tmp / "copy.db"
        with closing(connect_readonly(db_path)) as src, closing(sqlite3.connect(copy)) as dst:
            integrity = src.execute("PRAGMA integrity_check").fetchone()[0]
            if integrity != "ok":
                rep.add("FAIL", name, f"{db_path}: integrity check: {integrity}")
                return
            diff = schema_diff(src, Base.metadata)
            src.backup(dst)
        if diff.incompatible:
            rep.add("FAIL", name, f"{db_path}: incompatible schema: {'; '.join(diff.incompatible)}")
            return
        db_log = logging.getLogger("croppulse.db")
        db_log.disabled = True  # "Database upgraded" would be misleading for a throwaway copy
        try:
            engine = make_engine(copy)  # applies the same migration as a real start
        finally:
            db_log.disabled = False
        try:
            with make_session_factory(engine)() as s:
                for mapper in Base.registry.mappers:
                    s.query(mapper.class_).first()
                s.merge(SimPlot(plot_id="preflight", scenario="normal", step=0, scenario_step=0, session=1))
                s.flush()
        finally:
            engine.dispose()
        if diff.pending:
            rep.add("WARN", name, f"{db_path}: outdated schema, missing {', '.join(diff.pending)}; upgrade rehearsed on a "
                    "copy, and the next start backs up and upgrades the real file")
        else:
            rep.add("PASS", name, f"{db_path}: all {len(Base.metadata.tables)} tables match the models")
    except Exception as exc:  # noqa: BLE001
        rep.add("FAIL", name, f"{db_path}: {type(exc).__name__}: {exc}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def check_server(rep: Report, root: Path, art: Path) -> None:
    """Start the real app in-process on a scratch data folder and exercise the demo path."""
    tmp = Path(tempfile.mkdtemp(prefix="croppulse-check-"))
    env_backup = {k: os.environ.get(k) for k in ("CROPPULSE_DATA_DIR", "CROPPULSE_ARTIFACTS", "CROPPULSE_SIMULATOR", "CROPPULSE_DB")}
    os.environ.pop("CROPPULSE_DB", None)  # never exercise the demo path on the real database
    os.environ.update({"CROPPULSE_DATA_DIR": str(tmp), "CROPPULSE_ARTIFACTS": str(art), "CROPPULSE_SIMULATOR": "0"})
    try:
        from fastapi.testclient import TestClient

        from croppulse_api import simulator
        from croppulse_api.main import create_app

        with TestClient(create_app()) as c:
            assert c.get("/api/health").status_code == 200
            assert c.get("/api/model").json()["status"] == "ready"
            assert c.get("/history").status_code == 200 and b"<div id=\"root\">" in c.get("/history").content
            state = c.app.state.cp
            simulator.tick(state)
            samples = [s["sample_id"] for s in c.get("/api/samples").json()["samples"]]
            tries = (c.post("/api/scans/sample", json={"sample_id": s, "plot_id": "gh-a"}).json() for s in samples)
            scan = next((r for r in tries if r["kind"] == "scan"), None)
            assert scan, "no sample leaf passed input validation"
            cam = c.post(f"/api/scans/{scan['id']}/gradcam")
            assert cam.status_code == 200, cam.text
            c.post("/api/simulator/scenario", json={"plot_id": "gh-a", "scenario": "high_humidity"})
            for _ in range(3):
                simulator.tick(state)
            alerts = c.get("/api/alerts", params={"status": "active"}).json()["alerts"]
            assert len(alerts) == 1, f"expected one alert, got {len(alerts)}"
            cmp = c.post("/api/comparisons", json={"scan_id": scan["id"]}).json()
            assert c.get(f"/api/scans/{scan['id']}").json()["scores"] == scan["scores"]
            pdf = c.get(cmp["report_url"])
            assert pdf.status_code == 200 and pdf.content[:4] == b"%PDF"
        rep.add("PASS", "End-to-end demo path", "scan > Grad-CAM > 3 high-RH readings > 1 alert > comparison > PDF; scores unchanged")
    except Exception as exc:  # noqa: BLE001
        rep.add("FAIL", "End-to-end demo path", f"{type(exc).__name__}: {exc}")
    finally:
        for k, v in env_backup.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        shutil.rmtree(tmp, ignore_errors=True)


def load_settings_root() -> Path:
    from .config import load_settings

    return load_settings().root


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CropPulse preflight checks")
    ap.add_argument("--profile", default=os.environ.get("CROPPULSE_PROFILE", "quick"))
    args = ap.parse_args(argv)
    if os.name == "nt":
        os.system("")  # enable ANSI colours in Windows consoles
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except AttributeError:
            pass
    from .config import load_settings

    os.environ["CROPPULSE_PROFILE"] = args.profile
    root = load_settings().root
    art = Path(os.environ.get("CROPPULSE_ARTIFACTS", root / "artifacts" / args.profile))
    print(f"\nCropPulse preflight - profile '{args.profile}' - outbound network blocked\n")
    rep = Report()
    t0 = time.perf_counter()
    with offline() as blocked:
        check_environment(rep, root)
        check_database(rep, load_settings().db_path)
        pred = check_model(rep, art)
        if pred is not None:
            check_validator(rep, art)
            check_inference(rep, art, pred)
            check_gradcam(rep, art, pred)
            check_metrics(rep, art, pred)
        check_frontend(rep, root)
        if pred is not None:
            check_server(rep, root, art)
    rep.add("PASS" if not blocked else "WARN", "No outbound connection attempted",
            "none" if not blocked else f"{len(blocked)} attempt(s) blocked: {sorted(set(blocked))[:3]}")
    status = "READY" if rep.failed == 0 else f"{rep.failed} CHECK(S) FAILED"
    print(f"\n{status} in {time.perf_counter() - t0:.1f} s.  Start the demo with: .\\demo.ps1 -Profile {args.profile}\n")
    return 0 if rep.failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
