# Build CropPulse — explainable tomato leaf screening and live crop monitoring

Act as the lead engineer responsible for implementing, running and demonstrating this project in the current workspace. Write the actual application, training code, tests and documentation. Start with a short plan, then implement it in the same session. Inspect existing files first, preserve unrelated work and use sensible defaults. Keep going through verification. A plan or a static dashboard alone is incomplete.

## 1. Purpose and scope

The M.Tech project brief recommends **Development of an IoT and AI-Based Precision Agriculture System for Real-Time Crop Health Monitoring and Disease Prediction**. Use this as the academic title in the project notes. Use **CropPulse** as the product name and **Tomato leaf screening and live field monitoring** as the visible subtitle.

Build for a 3-minute live presentation on a Windows laptop with PowerShell, 16 GB RAM and CPU inference. A first-time examiner should be able to answer three questions from the screen.

- What did the model see in the leaf photo?
- What changed in the plot, and what should the grower check next?
- How well did the model perform on unseen leaves, and when does it make mistakes?

Limit the first version to a single tomato leaf and four supported classes. Here, prediction means classifying visible symptoms in the current photo. Do not claim to forecast future outbreaks, detect invisible disease or diagnose every crop. Keep live sensor monitoring, image classification and the rule that prioritizes inspection clearly distinguishable. Treat cloud deployment and external mobile push as future extensions. For this demo show immediate in-app notifications on desktop and mobile layouts.

## 2. Build the presentation around one experiment

Make the highlight a working **Same leaf, different conditions** comparison.

1. Select the demo plot “Greenhouse A”. Keep a second simulated plot, “Greenhouse B”, under normal conditions for comparison. Show the source badge “Simulated sensors”, the latest readings and their timestamps. Start in the normal scenario.
2. Choose an actual held-out leaf from a local sample tray or upload a JPG or PNG. Run the trained model on its pixels. Show the predicted class, model scores, inference time and model version. Keep the known sample label hidden until the presenter clicks **Reveal reference label**. Never send the label or original dataset filename into the predictor.
3. Press **Show model attention**. Fade a real Grad-CAM overlay over the exact region the model saw. Offer an opacity slider, a side-by-side view and a short explanation of the highlighted areas.
4. Keep the same scan selected. Switch to **High humidity** and let three sensor updates arrive. Show why a single outlying reading is insufficient, then raise one contextual alert. Place the previous and current readings side by side, with the unchanged image score and a visibly updated inspection recommendation. A button should restore normal simulated readings.
5. Save the comparison, acknowledge the alert, open the scan history and export a concise PDF. Finish by opening **Model evaluation** and inspecting one actual error if one exists.

Keep this entire flow available offline after initial setup. Rehearsing it should require no external sensors, paid API, remote database, cloud service or retraining. Include a repeatable reset for simulated sessions that preserves uploaded scans, device records and trained models.

## 3. Implementation choices

- Build a responsive React + TypeScript + Vite interface with Recharts or a comparable chart library and restrained line icons. Use FastAPI, Pydantic, SQLite, PyTorch, torchvision, Pillow, scikit-learn and a local PDF generator such as ReportLab.
- Serve the production frontend and API through one local FastAPI process at `http://127.0.0.1:8000`. Use relative API paths, local fonts and local assets. Browser refresh must work on every screen. Avoid Docker as a prerequisite.
- Organize the repo into clear frontend, backend, ML, scripts, tests and docs directories. Reuse the same image transforms, label order and model loader in evaluation and serving. Keep dependency versions reproducible. Never start training, fetch weights or call external services on app launch.
- Store image files under generated IDs outside the public web root. Validate format, decoded dimensions and size, handle EXIF rotation and strip metadata. Reject corrupt and oversized uploads with helpful errors. Use UTC for storage, display local times with timezone and preserve readings, scan snapshots, comparisons and alert events across restarts.
- Build a vertical slice first. Get one genuine photo through training, inference and the UI, then add Grad-CAM, telemetry, the comparison, evaluation, reports and polish. Keep the application runnable between steps.

## 4. Real data and a practical training path

Use the color images from [PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage). Map these folder names explicitly.

| Source label | Display name |
| --- | --- |
| `Tomato___healthy` | Healthy |
| `Tomato___Early_blight` | Early blight |
| `Tomato___Late_blight` | Late blight |
| `Tomato___Leaf_Mold` | Leaf mold |

Implement and test a data preparation command. Start with the published [split files](https://huggingface.co/datasets/mohanty/PlantVillage/tree/main/splits) named `color_train.txt` and `color_test.txt`, and the [leaf grouping metadata](https://huggingface.co/datasets/mohanty/PlantVillage/tree/main/leaf_grouping). Resolve and record dataset revisions and the actual file format. For a small run, try fetching only the selected paths from the [original image repository](https://github.com/spMohanty/PlantVillage-Dataset) with properly encoded paths, caching and bounded retries. Verify a sample before a batch download. Also accept a local extracted dataset or the official data.zip. Document expected folders, download sizes and recovery from interruptions.

- Preserve the published test partition. Derive validation only from training, grouping photos of the same physical leaf together and preserving class balance where possible. Reserve separate demonstration leaves from training before fitting. Keep these out of fitting, validation and benchmark results. Save at least one genuine sample per supported class locally for the tray. Use seed 42 and save a manifest with split, class, source, leaf ID and content hash.
- Audit group overlap and exact file duplicates across splits. Quarantine conflicts, report missing group IDs and document any unresolved grouping uncertainty. Never treat all unknown IDs as one leaf. Keep augmentation confined to training. Never choose the demo images by which examples the model gets right.
- Provide a **quick** CPU profile using a balanced subset, targeting roughly 100 training images per class plus separate validation, demo and limited test samples. Provide a **full** profile for all eligible images in these classes. Report the actual counts. Label quick results as pilot results everywhere and keep the two profiles' checkpoints, manifests and results separate.
- Run the quick profile end to end during development when downloads are available. If access fails, support local import, finish all independent code and tests, and print exact recovery commands. Allow a clearly labeled sensors-only launch while the model is unavailable. Without a trained crop checkpoint, display **Model setup required**. Do not show random predictions, mock heatmaps or invented scores. The sensor monitor must still work.

## 5. Machine learning and the research question

**Research question** — How do a compact CNN trained from scratch and a transfer-learned MobileNetV3-Small compare on classification quality and CPU latency, and what is the cost of deferring uncertain predictions to a human?

1. Train a simple CNN baseline and a [MobileNetV3-Small](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html) initialized with ImageNet weights and a new four-class head. For a fast CPU run, freeze the backbone, keep frozen batch normalization in evaluation mode and cache features when compatible with the transforms. Support fine-tuning the last block for full runs. Use matching partitions and document training budgets, transforms and hyperparameters.
2. Select checkpoints using validation macro F1 only. Save weights, architecture, ordered labels, transforms, seed, dataset fingerprint, validation results and run ID. Fail clearly on incompatible artifacts. Load local weights once for inference and run in evaluation mode. ImageNet weights alone are insufficient for crop predictions.
3. Add a **Needs review** state. Choose and document a confidence rule on validation data before testing. For example, choose the threshold with the lowest accepted-case error while retaining at least 80% validation coverage, breaking ties toward higher coverage. Clearly call this a project design choice. Report the ordinary all-sample metrics and the fraction accepted, fraction deferred and error among accepted cases. Treat softmax outputs as model scores. Show unsupported-input limitations even on a confident prediction.
4. Implement [Grad-CAM](https://arxiv.org/abs/1610.02391) for the predicted class using an appropriate spatial convolutional layer. Enable gradients for this pass even if the backbone was frozen, clean up hooks and handle flat maps honestly. Align the overlay with the actual crop and orientation. Describe it as a coarse indication of influential regions. Never interpret it as damaged leaf area, severity or proof of disease.
5. Evaluate both locked models on the same untouched test examples. Save accuracy, macro precision, macro recall, macro F1, per-class metrics and support, confusion matrix, model size and CPU inference time. Report warm-up, sample count, hardware, batch size 1, median and p95 latency. Measure Grad-CAM separately. Use machine-readable outputs to populate the UI. Never hardcode results or claim an improvement without measurements.
6. Make the confusion matrix interactive. Selecting a cell should open actual examples with reference and predicted labels. Explain why results from controlled leaf photos may differ from field performance. Include source attribution and the [original PlantVillage study](https://doi.org/10.3389/fpls.2016.01419) in the model notes.

## 6. Live monitoring and transparent recommendations

Implement a validated HTTP endpoint for plot ID, device ID, event ID, timestamp, temperature in °C, relative humidity in % and soil moisture in %. Include a tiny Python sender that exercises the same ingestion path as a future device. Provide a sample request, duplicate protection and a documented way to switch data sources. Isolate simulated and real device streams. Mark all simulated charts, comparisons and exports.

- Provide a deterministic simulator with normal, high humidity, low soil moisture and disconnected scenarios. Update every two seconds. A backend process owns the sequence so opening a second tab does not double the readings. Show the latest timestamp and mark data stale after a configurable timeout. Never replace missing measurements with zeros.
- Use explicit, configurable demonstration rules. For example, normal humidity is 65% in the simulation and high humidity is 90%. Fire an alert after three consecutive samples at or above an illustrative 85% threshold. Clear after three below-threshold readings. Apply an analogous low-moisture demonstration rule. Show the threshold, current count, units and the readings that caused the event. Label the thresholds as illustrative software settings that require local agronomic validation. Keep acknowledgment separate from resolution.
- Show a short action checklist using both evidence sources. For a flagged photo, suggest inspecting the leaf and seeking expert confirmation. For a persistent sensor event, add a task to verify the reading and inspect the plot. When both occur, bring the plot to the top of the inspection queue and explain both reasons. For stale data, show that the current environment is unknown. Avoid pesticide instructions, automatic irrigation and unsupported treatment advice.
- Store the original scan and its sensor snapshot unchanged. Each comparison references the scan and a second timestamped snapshot. Never adjust the image scores in response to sensors. The sensor rules are evaluated separately with scenario tests. Do not train on invented photo–sensor pairs or claim that the simulator improves disease accuracy.

## 7. Make the interface easy to present

Design for a 1366 × 768 projector first, then check 1440 × 900 and a 390 px phone. Use a warm off-white canvas, dark forest text, a restrained green accent and amber for review. Use legible numbers, short labels and clear units. Pair every status color with text or an icon. Support keyboard operation, visible focus, chart labels and reduced motion. Avoid a marketing landing page, stock images, decorative gauges and fake farm statistics.

- **Overview** opens directly to the selected plot, source badge, data freshness, three sensor trends, active alerts and a prominent **Scan a leaf** action.
- **Leaf scan** gives the photo most of the space. Place the ranked scores, review status and next action beside it. Keep the image and controls visible together. Provide a sample tray, file picker and camera capture where available. Explain how to retake a poor photo.
- **Compare conditions** keeps the chosen scan pinned and updates the two sensor snapshots and recommendation. Show the three-reading countdown. Do not hide the source badge in presentation mode.
- **History** supports filtering, reopening a saved scan and exporting a readable one-page PDF with the leaf, overlay when available, model version, scores, timestamps, sensor source, rules triggered, actions and limitations. Verify the PDF visually.
- **Model evaluation** shows measured results, sample counts, a comparison table, the confusion matrix and a plain-language description of the review trade-off. Missing runs have a clear empty state and the exact command to generate them.

## 8. Make it repeatable and prove that it works

Create working root-level PowerShell scripts. Use an isolated Python environment, lock frontend dependencies, handle paths containing spaces and explain prerequisites. Also provide the underlying Python and npm commands in the README for other platforms or if PowerShell scripts are disabled. These commands are the intended user experience from the project root.

```powershell
.\setup.ps1
.\prepare.ps1 -Profile quick
.\check.ps1 -Profile quick
.\demo.ps1 -Profile quick
```

Setup installs dependencies and builds the UI. Prepare obtains data, trains, evaluates and prepares local demonstration photos. Check verifies the selected model, labels, sample inference, heatmap, metrics and offline assets. Demo starts the app and prints its URL. Make setup and preparation resumable. Reuse valid cached artifacts. Make the readiness check fail clearly if a required file is missing. Use the saved report and screenshot as a presentation backup if the live server fails.

Run backend tests, frontend type checking, production build and browser tests. Use Playwright if available. Inspect desktop and mobile screenshots, correct clipping or unreadable charts, and retest. Include automated checks for all of the following.

- Unsupported uploads, missing checkpoints, split leakage, label mapping, score normalization, heatmap alignment and review-threshold behavior.
- No alert after two high readings, exactly one after the third, no repeated alerts while active, recovery, stale data and duplicate events.
- The same stored image scores and heatmap survive a sensor scenario change. The advice changes, and the previous snapshot remains intact.
- A real sample goes through the same path as a user upload. Renaming the same image leaves predictions unchanged. Saving, reloading after restart and exporting a readable PDF work.
- A local rehearsal with external network calls blocked works after preparation. Clearly separate fixture-based tests from real checkpoint tests.

Write a short README, an architecture diagram, a model card, a results sheet generated from actual runs and a **DEMO.md** containing a timed three-minute spoken walkthrough, a 30-second backup explanation, preflight checks and ten viva questions with honest answers. Cover data leakage, choice of model, Grad-CAM, uncertainty, simulated versus real readings, limitations and what would be needed to validate a multimodal model in the field.

Finish by giving me the exact PowerShell commands, local URL, files created, tests actually run, measured results if available, limitations and any unverified items. Save the best real screenshot and sample PDF locally when achievable. Do not publish, deploy, send notifications externally or push to a remote repository.
