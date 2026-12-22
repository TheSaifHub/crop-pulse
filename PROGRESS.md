# CropPulse — implementation progress

Academic title: *Development of an IoT and AI-Based Precision Agriculture System for Real-Time Crop Health Monitoring and Disease Prediction*

| Phase | Scope | Status |
|---|---|---|
| 0 | Scaffold, Python 3.11 venv (CPU PyTorch), Vite + React shell, FastAPI serving SPA, setup/demo scripts | ✅ Done |
| 1 | Data pipeline: pinned revisions, leaf-group splits, selective download, manifest, audit, demo tray | ✅ Done |
| 2 | Vertical slice: MobileNetV3-Small quick training, checkpoint loader, scan API, Leaf scan screen | ✅ Done |
| 3 | Baseline CNN, evaluation, review threshold, latency, Model evaluation screen | ⏳ |
| 4 | Grad-CAM service and overlay UI | ✅ Done (built with the slice) |
| 5 | Telemetry ingest, simulator, rules, live stream, Overview, alerts | ⏳ |
| 6 | Compare conditions, snapshots, recommendations | ⏳ |
| 7 | History, PDF export, reset | ⏳ |
| 8 | check.ps1, Playwright e2e, offline rehearsal, visual QA | ⏳ |
| 9 | Docs: README, architecture, model card, results, DEMO.md; research extras | ⏳ |
| 10 | Full-profile pipeline (implemented, not executed) | ⏳ |

## Log

### Phase 0 — scaffold (verified)
- `.venv` on Python 3.11.9; torch 2.5.1+cpu / torchvision 0.20.1+cpu from the PyTorch CPU index
  (`requirements-torch.txt`); all other packages from `requirements.lock.txt` (pip freeze).
- Note: installing torch via `--extra-index-url` broke resolution of other packages (bad JSON index page),
  so torch is installed in its own step.
- Frontend: React 18 + TS + Vite 5, locked with `package-lock.json`; local fonts (Inter, IBM Plex Mono).
- FastAPI serves `/api/*` and the SPA for every other path (refresh-safe). Tests: `tests/backend/test_app_shell.py` (3 passed);
  live check: `/`, `/scan`, `/history/x` → 200 HTML, `/api/health` → 200 JSON, `/api/nope` → 404.

### Phase 1 — data pipeline (verified)
- Pinned: HF `mohanty/PlantVillage` @ `9e975998…`, GitHub `spMohanty/PlantVillage-Dataset` @ `7f7ecc7e…`.
- Files: split lists are plain text (`raw/color/<class>/<file>`), leaf map is JSON (`photo id -> ["<class>:::<leaf no>"]`),
  images are 256×256 JPEG (`.JPG`/`.jpg`). `data.zip` is 2.18 GB (accepted offline via `--zip`).
- Quick run (real download, 206 s, 11.9 MB): train 401, val 109, pilot_test 208, demo tray 8 (2/class); official test untouched.
- Audit: 5 leaf groups appear in both published train and test lists → their training-side images quarantined;
  0 cross-split exact duplicates; 0 group overlap. Unmapped leaf IDs (singleton groups): Healthy 592, Early blight 1, Late blight 989, Leaf mold 0.
- Tests: `tests/ml/test_data_pipeline.py` (9 tests incl. 2 real-manifest checks) — 12/12 total passing.

### Phase 2 — vertical slice (verified) and Phase 4 — Grad-CAM (verified)
- Real quick training (CPU, i5-1235U): MobileNetV3-Small frozen backbone + cached features (10 augmented views)
  val macro F1 **0.919** (feature extraction 52.9 s, total 72.6 s, best epoch 18); compact CNN val macro F1 **0.890** (213.8 s).
  Served model chosen by validation macro F1 only → MobileNetV3-Small. Review threshold (val) 0.986 at 86.2% val coverage.
- Found and fixed: head-training RNG depended on whether features were cached → re-seed before head training; identical
  results now with and without cache. Checkpoints stored `TorchVersion` objects, which `weights_only` loading rejects → stored as str.
- Upload path: content-sniffed JPEG/PNG only, size/dimension/decompression-bomb checks, EXIF transpose, alpha flattening,
  metadata-free PNG under a UUID outside the web root; >2048 px downscaled *before* analysis so scores, Grad-CAM and PDFs use identical pixels.
- Tray samples go through the identical intake + predictor path; labels never leave the server until "Reveal".
- Grad-CAM: predicted class, gradients enabled only for the pass, hooks removed, flat maps reported. Alignment by construction
  (heatmap placed at the stored crop box inside one SVG coordinate system). Real tray: 8/8 correct, 2 flagged Needs review,
  ~30 ms inference, ~100 ms Grad-CAM.
- Tests: 29 passing (scan intake/rejections, rename invariance, EXIF, metadata stripping, setup-required, incompatible checkpoint,
  restart persistence, Grad-CAM alignment through EXIF rotation + crop, flat map, hook cleanup, endpoint idempotence).
- Visual check (Playwright, 1366×768): Leaf scan + attention overlay render correctly; stage height made viewport-aware.
