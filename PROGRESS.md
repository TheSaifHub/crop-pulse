# CropPulse — implementation progress

Academic title: *Development of an IoT and AI-Based Precision Agriculture System for Real-Time Crop Health Monitoring and Disease Prediction*

| Phase | Scope | Status |
|---|---|---|
| 0 | Scaffold, Python 3.11 venv (CPU PyTorch), Vite + React shell, FastAPI serving SPA, setup/demo scripts | ✅ Done |
| 1 | Data pipeline: pinned revisions, leaf-group splits, selective download, manifest, audit, demo tray | ⏳ |
| 2 | Vertical slice: MobileNetV3-Small quick training, checkpoint loader, scan API, Leaf scan screen | ⏳ |
| 3 | Baseline CNN, evaluation, review threshold, latency, Model evaluation screen | ⏳ |
| 4 | Grad-CAM service and overlay UI | ⏳ |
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
