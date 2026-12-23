# CropPulse architecture

One local process (`python -m croppulse_api.server`, http://127.0.0.1:8000) serves the API and the built UI. Everything runs on the laptop CPU; nothing leaves the machine after setup.

```mermaid
flowchart LR
  subgraph Offline_pipeline["Offline pipeline (prepare.ps1)"]
    HF["Hugging Face metadata<br/>(leaf identities, pinned)"] --> SPLIT
    GH["Image repository / local folder / data.zip<br/>(pinned commit)"] --> SPLIT
    SPLIT["prepare_data<br/>leaf-group splits, leakage audit,<br/>duplicate removal, demo tray"] --> TRAIN
    TRAIN["train<br/>Compact CNN + MobileNetV3-Small<br/>select by val macro F1, fix review threshold on val"] --> EVAL
    EVAL["evaluate<br/>pilot_test (quick) / official_test (full)<br/>metrics, latency, consistency"] --> RES["research<br/>bootstrap CI, McNemar, risk-coverage,<br/>calibration, robustness, attention"]
    RES --> REPORT["report<br/>docs/results-&lt;profile&gt;.md"]
  end

  subgraph Server["FastAPI process (127.0.0.1:8000)"]
    MS["ModelService<br/>locked checkpoint, weights_only load"]
    SCAN["Scans<br/>sniff + validate image, predict,<br/>freeze sensor snapshot"]
    CAM["Grad-CAM<br/>on demand, aligned to model crop"]
    ING["Telemetry ingest<br/>validation, dedupe, source isolation"]
    SIM["Simulator task<br/>2 s ticks, scenarios"]
    RULES["Rule engine (pure)<br/>3 consecutive to raise / clear"]
    REC["Recommendation<br/>photo + sensor evidence -> inspection steps"]
    CMP["Comparisons<br/>scan pinned, before/after snapshots"]
    PDF["PDF report (ReportLab)"]
    HUB["Event hub -> SSE /api/stream"]
    DB[("SQLite (WAL)<br/>UTC timestamps")]
  end

  DEV["Field device / send_reading.py<br/>POST /api/telemetry"] --> ING
  SIM --> ING
  ING --> RULES --> DB
  ING --> HUB
  RULES --> HUB
  TRAIN -. checkpoint + sidecar .-> MS
  EVAL -. results.json .-> Server
  MS --> SCAN --> DB
  MS --> CAM
  SCAN --> REC
  RULES --> REC
  REC --> CMP --> DB
  DB --> PDF

  subgraph Browser["Browser (React + TS + Vite + Recharts)"]
    OV["Overview<br/>live charts, alerts, queue, scenarios"]
    SC["Leaf scan<br/>scores, review state, attention"]
    CO["Compare conditions"]
    HI["History + PDF"]
    EV["Evaluation + research"]
  end
  HUB -- SSE (polling fallback) --> OV
  Server <-- JSON / images --> Browser
```

## Key decisions

| Concern | Decision | Why |
|---|---|---|
| Deployment | One FastAPI process serves `/api/*` and the built SPA (refresh-safe catch-all) | One command to demo, works offline, no CORS |
| Input validation | Quality limits, then a small classifier plus nearest-neighbour distance on frozen MobileNetV3-Small features, before the disease model; outcomes in `image_checks`, separate from `scans` | Softmax confidence cannot recognise unsupported photos; see [input-validation.md](input-validation.md) |
| Storage | SQLite in WAL mode, all timestamps UTC, shown in local time with offset | Zero setup; concurrent reads during writes |
| Image evidence | Prediction stored once with model version; never recomputed or altered by sensor data | Comparisons and reports stay truthful |
| Sensor evidence | Snapshot frozen at scan time; comparisons freeze a second snapshot | "Same leaf, different conditions" without mutating history |
| Streams | `source` = `simulated` or `device`; device ids bound to one plot and source; `sim-` prefix reserved | Simulated data can never be mistaken for or mixed with real data |
| Alerts | Pure rule function; 3 consecutive readings raise, 3 clear; acknowledge ≠ resolve | One outlier is not an alert; easy to unit-test |
| Live updates | Thread-safe hub → Server-Sent Events, UI falls back to polling | Simple, one-way, works through any local setup |
| Model loading | `torch.load(weights_only=True)`, label order / transform / architecture checked against a JSON sidecar | Fails clearly instead of silently mis-labelling |
| Grad-CAM | Computed on the exact centre crop the model sees, rendered in the photo's coordinate system | Heatmap aligns with the image; honest framing as coarse influence |
| Review threshold | Chosen on validation only (lowest accepted error with ≥80% coverage) | Test data never influences the threshold |

## Request flow: analysing a leaf

1. `POST /api/scans` (multipart) — content sniffed as JPEG/PNG, size and pixel limits enforced, EXIF orientation applied, alpha flattened, large photos downscaled, metadata stripped.
2. The predictor receives pixels only (no filename, no plot) and returns softmax scores, top class, review status.
3. The current plot sensor state is frozen into a snapshot and linked to the scan.
4. `POST /api/scans/{id}/gradcam` computes the map for the predicted class at `features.12` (MobileNet, 7×7) or `features.4` (CNN, 14×14), after checking that the served model is the one that made the scan.

## Request flow: one telemetry reading

`POST /api/telemetry` → Pydantic validation → duplicate check on `(device_id, event_id)` → device/plot/source binding → store → rule engine step per rule → raise/resolve alert rows → publish `reading` / `alert` / `alert_resolved` events → UI invalidates the affected queries.
