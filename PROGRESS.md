# CropPulse — implementation progress

Academic title: *Development of an IoT and AI-Based Precision Agriculture System for Real-Time Crop Health Monitoring and Disease Prediction*

| Phase | Scope | Status |
|---|---|---|
| 0 | Scaffold, Python 3.11 venv (CPU PyTorch), Vite + React shell, FastAPI serving SPA, setup/demo scripts | ✅ Done |
| 1 | Data pipeline: pinned revisions, leaf-group splits, selective download, manifest, audit, demo tray | ✅ Done |
| 2 | Vertical slice: MobileNetV3-Small quick training, checkpoint loader, scan API, Leaf scan screen | ✅ Done |
| 3 | Baseline CNN, evaluation, review threshold, latency, Model evaluation screen | ✅ Done |
| 4 | Grad-CAM service and overlay UI | ✅ Done (built with the slice) |
| 5 | Telemetry ingest, simulator, rules, live stream, Overview, alerts | ✅ Done |
| 6 | Compare conditions, snapshots, recommendations | ✅ Done |
| 7 | History, PDF export, reset | ✅ Done |
| 8 | check.ps1, Playwright e2e, offline rehearsal, visual QA | ✅ Done |
| 9 | Docs: README, architecture, model card, results, DEMO.md; research extras | ✅ Done |
| 10 | Full-profile pipeline (implemented, not executed) | ✅ Wired + smoke-tested; full training not run (by decision) |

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

### Phase 3 — evaluation (verified)
- `croppulse_ml.evaluate`: both locked models on the same 208 pilot-test images (official test untouched in quick);
  metrics, per-class, confusion matrix, selective (Needs-review) summary at the validation-fixed threshold,
  serving-path consistency check (max |Δ| 1.2e-7), CPU latency (batch 1, 20 warm-up + 200 timed, median/p95) and Grad-CAM latency.
- Pilot results (quick): MobileNetV3-Small acc 0.942 / macro F1 0.942; compact CNN acc 0.861 / macro F1 0.856.
  Review: both accept 82.7%; accepted-case error 1.2% (MobileNet) vs 5.2% (CNN).
  Latency varies with laptop power state (MobileNet median 31–52 ms across runs; CNN 16–21 ms) — final numbers come from the clean Phase 8 run.
- Pipeline (`prepare.ps1` → `croppulse_ml.pipeline`) is resumable: reuses downloads, feature cache, fingerprint-matched checkpoints and fresh evaluations.
  Cold-start training time is recorded even when cached features are reused.
- Results sheet `docs/results-quick.md` is generated from JSON (`croppulse_ml.report`).
- Model evaluation screen: comparison table, interactive confusion matrix → actual example images, per-class F1 chart,
  review trade-off in plain language, training curves, notes and citations. Palette validated with the dataviz validator
  (served model #2E7D4F, CNN #7A5BB5: all checks pass).
- Tests: 37 passing.

### Phase 5 — live monitoring (verified)
- `POST /api/telemetry` (Pydantic-validated: plot, device, event id, tz-aware timestamp ≤5 min ahead, °C/%/% ranges,
  nulls allowed but never zero-filled), duplicate protection on (device_id, event_id) → 200 `duplicate`,
  reserved `sim-` device ids, device↔plot/source binding (streams isolated by `source`).
- Rules engine is pure and unit-tested: 3 consecutive ≥85% RH (or ≤25% soil) raise exactly one alert; no repeats while active;
  3 consecutive normal readings resolve; interruptions reset counts; missing values change nothing. Acknowledge ≠ resolve.
- Deterministic simulator owned by one backend task (2 s), scenarios normal / high humidity / low soil moisture / disconnected;
  high-humidity readings 87.6 → 89.4 → 90.8 show 1/3, 2/3, then one alert. Greenhouse B stays normal. Stale after 10 s (configurable).
- SSE stream (`/api/stream`) with thread-safe hub (fixed: publishing from worker threads must use `call_soon_threadsafe`);
  polling fallback; in-app toasts for alerts. `scripts/send_reading.py` exercises the device path; `reset.ps1` / `croppulse_api.reset`.
- Overview: plot hero (source badge, freshness, scenario, Scan a leaf), three trend cards with illustrative threshold lines
  and consecutive-reading dots, alerts with trigger values + acknowledge, inspection queue, demo controls.

### Phase 6 — compare conditions (verified)
- Scan stores an immutable sensor snapshot; `/api/compare/live` shows it beside current readings with both recommendations;
  `POST /api/comparisons` freezes a second timestamped snapshot. Recommendations use both evidence sources but never change scores;
  no treatment/pesticide/irrigation instructions (tested for banned words).
- Test proves: scores, review status, heatmap bytes and the original snapshot are identical after high-humidity → normal cycles,
  the saved comparison is unchanged later, and the recommendation priority rises with the sensor alert.
- Visual check: 1366×768 compare screen shows pinned scan, side-by-side readings with deltas, countdown and updated recommendation.
- Tests: 55 passing.

### Phase 7 — history, PDF, reset (verified)
- `GET /api/scans/{id}/report.pdf` and `/api/comparisons/{id}/report.pdf` (`?download=1` for attachment): one A4 page
  (ReportLab, local Segoe UI/Arial TTF so ≥ ≤ ° render; Helvetica + ASCII fallback). Contains model view + Grad-CAM overlay,
  ranked scores, review status/threshold, model version, CPU latency, local times with UTC offset, sensor source and scenario,
  readings, rules triggered with the actual trigger readings, inspection checklist, limitations, a "SIMULATED SENSOR DATA"
  banner, and a hand-filled in-person inspection box. Rendered with pypdfium2 and inspected visually.
- History: scans with filters (plot, predicted class, review status, source), thumbnails, sensor context at scan time,
  comparison counts, PDF links; saved-comparisons tab with before→after recommendation levels. Responsive card layout at 390 px.
- Reset (Overview → "Reset simulated session…", two-step confirm; also `reset.ps1`) clears simulated readings/alerts/counters only.
- Tests: save → restart → PDF (1 page, required strings, trigger readings), PDF without Grad-CAM, 404s. Suite: 57 passing.

### Phase 8 — verification (verified)
- `check.ps1` → `python -m croppulse_api.check`: Python/torch, disk, RAM, checkpoint loads with `weights_only`, label order,
  review threshold, demo-tray inference (8/8, 2 flagged), **stored pilot predictions reproduce (max |Δ| 4.5e-7)**, Grad-CAM
  alignment, metrics belong to the served run, no external assets in the UI build, and the full demo path in-process
  (scan → Grad-CAM → 3 readings → 1 alert → comparison → PDF, scores unchanged) — all with outbound sockets blocked.
- pytest now runs with `--allow-hosts=127.0.0.1,::1,localhost` (pytest-socket): any internet access fails the suite.
  `tests/test_offline.py` proves the guard and runs the preflight against fixture and real models.
- Playwright (`frontend/playwright.config.ts`, `tests/demo.spec.ts`): starts the real server on a scratch data folder,
  aborts and fails on any non-local request, 6 demo-path tests × 3 viewports (1366×768, 1440×900, 390×844) = 18 passing.
  Screenshots → `docs/screenshots/`.
- Layout bugs found by e2e/inspection and fixed: mobile grid tracks using `1fr` instead of `minmax(0,1fr)` (scan, evaluation),
  unbreakable model-version strings, select-inside-label giving filters a polluted accessible name, duplicate "Plot" label,
  chart footnote overflowing a fixed-height box, squeezed comparison table.

### Phase 9 — research analyses and documentation (verified)
- `croppulse_ml.research` → `eval/research.json` + `docs/figures/quick/` (89 s): leaf-group bootstrap CIs (2,000 resamples)
  and paired macro-F1 difference, McNemar exact, risk–coverage/AURC with oracle, calibration (ECE 15 bins, NLL, temperature
  fitted on validation only, reliability bins), robustness (blur, brightness, JPEG, noise, rotation), heuristic Grad-CAM
  attention on a chromaticity leaf mask (first saturation-based mask failed on dark leaves; replaced after visual review;
  16-image mask check sheet saved; remaining failure mode — very dark leaves — documented).
- Key findings (measured): MobileNet macro F1 0.942 [0.887, 0.980] vs CNN 0.856 [0.786, 0.910]; difference +0.086
  [+0.019, +0.161]; McNemar p = 0.006 (26 vs 9 discordant). MobileNet over-confident (ECE 0.037, mean score 97.4% vs
  accuracy 94.2%); the CNN is under-confident (T = 0.57). Blur radius 3 drops MobileNet macro F1 to 0.617. Compact CNN puts
  most Grad-CAM attention off the leaf on 73% of images (ratio 0.93) — likely background shortcut; MobileNet ratio 1.64.
- Evaluation page: Research panels (CI forest + McNemar, risk–coverage, reliability with count-sized dots, robustness,
  attention table + montage), statistical-limitations note. Figures served from an allow-listed endpoint.
- Docs: README (PowerShell and underlying commands, execution-policy fallback, data-source switching, telemetry examples),
  `docs/architecture.md` (Mermaid), `docs/model-card.md` and `DEMO.md` **generated from templates by `croppulse_ml.report`**
  so every number comes from the run outputs, `docs/results-quick.md`, `docs/sample-report.pdf` (+ PNG preview).
- Final clean run `.\prepare.ps1 -Profile quick -Retrain -FreshFeatures` (test server stopped): 6.0 min end-to-end;
  CNN 156.8 s, MobileNet 62.6 s cold (47.0 s feature extraction); results identical to the earlier run (seeded);
  latency median 20.1 ms (MobileNet) / 12.0 ms (CNN) batch 1; serving consistency 1.19e-7.
- Final verification: check.ps1 15/15 PASS offline; pytest 71 passed; Playwright 18 passed (3 viewports);
  manual end-to-end demo in the browser on the final model (scan → attention → reveal → high humidity 1/3, 2/3, alert →
  save comparison → PDF).

### Phase 10 — full profile (wired, not run)
- `prepare.ps1 -Profile full`: all tomato images, official test list downloaded and scored as the primary split, MobileNet
  fine-tunes features[11–12] with frozen BatchNorm (separate backbone LR), separate artifacts folder and model card
  (`docs/model-card-full.md`), research on official_test. `tests/ml/test_full_profile.py` runs one fine-tune step on
  synthetic data and proves only the last blocks and head change and BN statistics stay frozen. Full training not executed.

### Fix — schema migrations (2026-12-23, verified)
- `demo.ps1` crashed with `no such column: sim_plots.scenario_step`: `data/croppulse.db` was created by the Phase 0 schema,
  Phase 5 added the column to the model, and `create_all()` never alters existing tables.
- `croppulse_api/migrations.py` runs whenever the database is opened (server and reset), before the simulator: compares the live
  schema with the models, makes a verified backup in `data/backups/`, applies additive changes in one transaction, refuses anything unsafe.
- `check.ps1` now checks the real application database (read-only) and rehearses the upgrade on a copy.
- New required columns need a plain default in the model; `tests/backend/test_migrations.py` upgrades a frozen Phase 0 schema.

### Phase 9.1 — input validation and OOD detection (2026-12-23, verified)
- Cause: a banana leaf scored Early blight 1.000 because no step checked the crop and the disease model must choose one of four tomato classes.
- `croppulse_ml/validator/` (data, train, runtime, report): quality → leaf → tomato → domain distance → uncertainty → existing disease model.
  Eight methods compared; classifier + nearest-neighbour distance chosen on validation data. Disease checkpoints unchanged.
- Test: unsupported accepted 29/1737 (1.7%), unseen crops 11/848, banana 0/304, mango 0/246, potato 15/136; supported leaves rejected 9/298 (3.0%);
  AUROC 0.990; field tomato accepted 4/831 (unseen source 0/346). Median added CPU time 52 ms. Full tables: `docs/input-validation.md`.
- Known weakness: 100/208 (48%) tomato leaves with unsupported diseases still pass and get one of the four classes.
- The first build was scored on test data, then corrected (skipped files, threshold search, field-photo coverage) and rescored; documented there.
- `image_checks` table added by the automatic migration after a verified backup. Existing scans re-checked, stored results unchanged. The user's banana
  upload is a separate regression check: now "Unsupported crop".
- Rejected photos expose no disease output in API, scan, compare, history or PDF (tested, including scans made before validation existed).
- Plot selection: one selected plot with one pinned scan per plot; header, scan, compare, history and scenario controls agree.
- Verification: pytest 106 passed; Playwright 33 passed (3 viewports); check.ps1 17/17 offline.

### Presentation build (2026-12-23, verified)
- Checkpoint before this work: tag `presentation-checkpoint` (140bcc8).
- Interface redesign: forest sidebar, charts with axes, latest leaf result on Overview, larger photo, score ring, four-step input check,
  numbered recommendations, original beside Grad-CAM, plain-language rejection reasons, headline figures on Evaluation.
- Leaf cropping and background removal tested on validation photos and **not adopted** (field photos accepted: 2/169 with 1 correct; 8/169 with
  0 correct). Validator, thresholds, disease model and database unchanged. Code: `validator/preprocess_study.py`; results: `docs/input-validation.md`.
- `demo-images/` (licensed, attributed) and a step-by-step guide in `DEMO.md`. New `presentation.spec.ts` covers all eight tray leaves and the uploads.
- Verification: pytest 106 passed; Playwright 48 passed (3 viewports); check.ps1 17/17 offline.
