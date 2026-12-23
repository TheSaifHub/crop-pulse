# CropPulse

**Tomato leaf screening and live field monitoring.**
M.Tech project: *Development of an IoT and AI-Based Precision Agriculture System for Real-Time Crop Health Monitoring and Disease Prediction.*

CropPulse runs entirely on one Windows laptop (CPU only, no internet needed after setup). It:

- screens a photo of **one tomato leaf** for four classes (Healthy, Early blight, Late blight, Leaf mold) with a CNN trained on PlantVillage, shows ranked scores, a **Needs review** state below a validation-chosen threshold, and a Grad-CAM view labelled as *coarse influence*, never damage or severity;
- monitors temperature, humidity and soil moisture per plot from **clearly labelled simulated sensors** (or real devices through the same API), raising an alert only after **three consecutive** out-of-range readings;
- combines both kinds of evidence into inspection steps (never pesticide, dose or irrigation instructions), including a **"Same leaf, different conditions"** comparison where image scores stay fixed while the sensor context and advice change;
- keeps a history with one-page PDF reports, and an evaluation screen whose numbers all come from measured runs.

> Screening aid, not a diagnosis. Results on controlled PlantVillage photos will not transfer directly to field photos.

| | |
|---|---|
| ![Overview](docs/screenshots/desktop-1366-overview.png) | ![Leaf scan with attention](docs/screenshots/desktop-1366-scan-attention.png) |
| ![Compare conditions](docs/screenshots/desktop-1366-compare.png) | ![Evaluation](docs/screenshots/desktop-1366-evaluation.png) |

Measured results: [`docs/results-quick.md`](docs/results-quick.md) · Model card: [`docs/model-card.md`](docs/model-card.md) · Architecture: [`docs/architecture.md`](docs/architecture.md) · Demo script and viva Q&A: [`DEMO.md`](DEMO.md) · Build log: [`PROGRESS.md`](PROGRESS.md)

---

## Quick start (Windows, PowerShell)

Prerequisites: **Python 3.11** (python.org installer, so `py -3.11` works), **Node.js 18+** with npm, ~3 GB free disk. No admin rights, Docker or GPU.

```powershell
.\setup.ps1                    # venv + pinned packages + UI build + Playwright browser   (~5-10 min, once)
.\prepare.ps1 -Profile quick   # data (~12 MB), train both models, evaluate, research     (~10-15 min on an i5 laptop)
.\check.ps1 -Profile quick     # preflight with outbound network blocked                   (~20 s)
.\demo.ps1 -Profile quick      # opens http://127.0.0.1:8000
```

If PowerShell refuses to run scripts ("running scripts is disabled"), run any of them as
`powershell -ExecutionPolicy Bypass -File .\setup.ps1` — this affects only that one process, not system settings.

### Useful options

| Command | Purpose |
|---|---|
| `.\demo.ps1 -Reset` | Start a fresh simulated session (keeps scans, comparisons, devices and models) |
| `.\reset.ps1` | Same reset without starting the server |
| `.\demo.ps1 -SensorSource device` | Show only readings posted by real devices (simulator off) |
| `.\demo.ps1 -Port 8010 -NoBrowser` | Other port, do not open a browser |
| `.\prepare.ps1 -Profile quick -Retrain -FreshFeatures` | Retrain from scratch for honest timings |
| `.\prepare.ps1 -Profile quick -LocalDir D:\datasets\PlantVillage-Dataset` | Use a local copy of the image repository |
| `.\prepare.ps1 -Profile quick -Zip D:\downloads\data.zip` | Use the downloaded Hugging Face `data.zip` |
| `.\prepare.ps1 -Profile full` | Full profile: all ~5,450 tomato images, fine-tunes the last MobileNet blocks, evaluates the untouched official test split (1–3 h CPU; not run for the submitted results) |
| `.\check.ps1 -Profile quick -Tests` | Preflight, then the whole pytest suite |

### The same steps without the PowerShell wrappers

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements-torch.txt      # torch/torchvision CPU wheels
.venv\Scripts\python -m pip install -r requirements.lock.txt
.venv\Scripts\python -m pip install -e . --no-deps
cd frontend; npm ci; npm run build; npx playwright install chromium; cd ..

$env:TORCH_HOME = "$PWD\data\torch-cache"
.venv\Scripts\python -m croppulse_ml.pipeline --profile quick       # data -> train -> evaluate -> research -> results sheet
.venv\Scripts\python -m croppulse_api.check --profile quick
.venv\Scripts\python -m croppulse_api.server --port 8000
```

Individual ML steps: `python -m croppulse_ml.prepare_data`, `croppulse_ml.train`, `croppulse_ml.evaluate`, `croppulse_ml.research`, `croppulse_ml.report` (each takes `--profile quick|full`).

## Tests

```powershell
.venv\Scripts\python -m pytest            # backend + ML; outbound network blocked (pytest-socket, loopback only)
cd frontend; npx playwright test          # end-to-end on the real model at 1366x768, 1440x900 and 390x844
```

Tests that need the trained checkpoint are marked `real_model` and skip themselves if `prepare.ps1` has not been run; everything else uses tiny fixture models.
The Playwright run starts its own server on port 8123 with a scratch data folder, aborts any non-local request and fails the test if one is attempted, and saves screenshots to `docs/screenshots/`.

## Data sources

PlantVillage colour images (Hughes & Salathé; Mohanty, Hughes & Salathé 2016), CC BY-SA 3.0. Leaf identities come from the Hugging Face `mohanty/PlantVillage` metadata (pinned revision `9e97599868962bd0079b8db4b7f1efa9185fa1e7`); images come from `spMohanty/PlantVillage-Dataset` (pinned commit `7f7ecc7e1eaca78107e3affe7cb5abd9427e139a`) by default, or from a local folder or `data.zip` with `-LocalDir` / `-Zip`. Downloads are verified (a sample first, then every file by size/hash) and written atomically, so an interrupted `prepare.ps1` simply resumes.

**Splits.** The published test list is kept untouched (`official_test`, used only by the full profile). From the published training list, whole **leaf groups** are assigned to `demo` (the sample tray), `pilot_test`, `val` and `train`; no leaf appears in two splits, training-side images of leaves that also occur in the published test list are quarantined, and exact duplicates are removed. The quick profile trains on 100 images per class.

## Sensors: simulated by default, real devices supported

Simulated readings are produced by one backend task every 2 s, are stored with `source = "simulated"`, and are labelled *Simulated sensors* everywhere (UI, alerts, PDF). Real devices post to the same endpoint and are stored with `source = "device"`; the two streams never mix (run the demo with `-SensorSource device` to see device data).

Send a reading from any device or script:

```powershell
.venv\Scripts\python scripts\send_reading.py --plot gh-a --temp 24.1 --rh 88 --soil 38 --repeat 3 --interval 2
```

or directly (`curl.exe` ships with Windows 10/11):

```powershell
curl.exe -X POST http://127.0.0.1:8000/api/telemetry -H "Content-Type: application/json" `
  -d '{\"plot_id\":\"gh-a\",\"device_id\":\"esp32-gh-a-01\",\"event_id\":\"evt-0001\",\"timestamp\":\"2026-12-22T10:00:00Z\",\"temperature_c\":24.1,\"humidity_pct\":88.0,\"soil_moisture_pct\":null}'
```

`201` = stored, `200` with `"status": "duplicate"` = same `(device_id, event_id)` already received, `409` = device bound to another plot/source, `422` = validation error (timezone missing, value out of range, more than 5 min in the future, or no measurement). Missing values are sent as `null` and shown as gaps, never as zero.

Rules (software settings, **illustrative — they need local agronomic validation**): high humidity ≥ 85% RH and low soil moisture ≤ 25%, each raised after 3 consecutive readings and cleared after 3 consecutive normal readings. Readings older than 10 s mark the plot *stale* ("current environment unknown").

## Project layout

```
backend/croppulse_api/   FastAPI app: scans, telemetry, rules, simulator, recommendations, comparisons, PDF, preflight
ml/croppulse_ml/         data download + leakage-safe splits, models, training, evaluation, Grad-CAM, research analyses
frontend/                React + TypeScript + Vite + Recharts UI (built into frontend/dist, served by FastAPI)
artifacts/<profile>/     manifest, demo tray, model JSON sidecars, evaluation results (checkpoints *.pt are not committed)
data/                    image cache, SQLite database (+ backups/), uploads (never committed)
docs/                    results sheet, model card, architecture, figures, screenshots, sample PDF
tests/                   pytest (backend, ML, offline); frontend/tests has the Playwright suite
```

## Limitations (short)

Four classes of single tomato leaves only; an input validator rejects most other photos before any disease score is computed, but some unsupported photos can still pass and some valid leaves are rejected (measured rates: [input validation](docs/input-validation.md)). Trained and evaluated on controlled lab photos; quick-profile figures are pilot figures from a small subset. Grad-CAM is coarse. Sensor data in the demo is simulated. Thresholds are illustrative. See the [model card](docs/model-card.md) for detail.

## Not done (future work)

PlantDoc / field-photo evaluation, physical IoT hardware, INT8 quantization, and running the full training profile.

## Input validation

Every upload, camera photo and tray sample is checked before disease scoring. The result is one of: Supported tomato leaf, Unsupported crop, Invalid image, Poor image quality, or Unable to verify. Anything other than a supported leaf gets no disease class, score, heat map, comparison or disease recommendation.

Field photos of tomato can be uploaded, but normally return *Unable to verify*, because the disease model has only been validated on plain-background photos.

```powershell
.\prepare.ps1 -Profile quick                      # builds the validator if it is missing (about 1.45 GB of openly licensed images on first use)
.\prepare.ps1 -Profile quick -RebuildValidator    # refit it
```

Methods, datasets, licences and measured errors: [docs/input-validation.md](docs/input-validation.md).
