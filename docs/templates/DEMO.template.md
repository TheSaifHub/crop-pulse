# CropPulse — demo guide and viva preparation

## Before the session (preflight, ~2 min)

1. Plug in the charger; close heavy apps (browser tabs, Teams). Disconnect Wi-Fi if you want to prove offline operation.
2. In the project folder:
   ```powershell
   .\check.ps1 -Profile quick      # must end with "READY"; outbound network is blocked during the check
   .\demo.ps1 -Profile quick -Reset
   ```
3. In the browser (opens automatically at http://127.0.0.1:8000): zoom 100%, window maximised (designed for 1366×768 and up).
4. Confirm: top bar shows **Simulated sensors** and a green **Live** chip; Evaluation page shows the *Pilot results · quick profile* banner.
5. Keep a backup ready: `docs/sample-report.pdf`, `docs/screenshots/` and `docs/results-quick.md` (open them if anything fails).

If the port is busy: `.\demo.ps1 -Port 8010`. If the UI says *Model setup required*: run `.\prepare.ps1 -Profile quick` (the trained model is missing).

## Three-minute demo script

| Time | Screen and action | What to say |
|---|---|---|
| 0:00–0:20 | **Overview**, Greenhouse A | "CropPulse combines two kinds of evidence for one tomato plot: a photo of a leaf, and live temperature, humidity and soil readings. In this demo the sensors are simulated and labelled so everywhere; real devices post to the same API." |
| 0:20–0:55 | **Scan a leaf** → pick a sample from the held-out tray | "The sample tray holds leaves the model never saw in training or selection. It predicts {{MN_NAME}} scores for four classes. If the top score is below a threshold fixed on validation data, it says *Needs review* rather than pretending to be sure." Point to the score bars and review chip. |
| 0:55–1:20 | **Show model attention** | "Grad-CAM shows the coarse regions that raised this score — a 7×7 grid upsampled. It is not a map of damage or severity, and I never present it that way." Toggle *Side by side*. |
| 1:20–2:15 | **Compare conditions** → *High humidity* | "Same leaf, different conditions. The image scores are frozen. I switch the simulated greenhouse to high humidity. One reading above 85% is not an alert — a sensor blip or an open door could cause it — so the rule waits for three in a row." Wait for 1 of 3, 2 of 3, then the alert. "Now the recommendation changes: verify with a hygrometer, check ventilation — the scores have not moved." |
| 2:15–2:35 | **Save comparison** → **Export PDF** | "Both timestamped snapshots and both recommendations are saved and exported to a one-page report, with simulated data marked." |
| 2:35–3:00 | **Evaluation** → click an amber confusion cell | "Every number here is measured. Served model: {{MN_NAME}}, accuracy {{MN_ACC}} and macro F1 {{MN_F1}} on {{N}} held-out pilot images, with a 95% interval of {{MN_F1_CI}} because the sample is small. Clicking a cell opens the actual mistakes." End with *Restore normal readings*. |

## 30-second backup (if the live demo fails)

Open `docs/screenshots/desktop-1366-compare.png` and `docs/sample-report.pdf`:
"This is the same flow captured from the real system: the pinned scan with unchanged scores, the snapshot at scan time beside the one after three high-humidity readings, and the updated inspection steps. The PDF is the saved record. The measured results are in `docs/results-quick.md`."

## Numbers to remember (quick profile, measured)

| | {{MN_NAME}} (served) | {{CNN_NAME}} |
|---|---|---|
| Pilot test accuracy / macro F1 ({{N}} images) | {{MN_ACC}} / {{MN_F1}} | {{CNN_ACC}} / {{CNN_F1}} |
| 95% CI macro F1 (leaf-group bootstrap) | {{MN_F1_CI}} | {{CNN_F1_CI}} |
| Coverage / error on accepted images | {{MN_COV}} / {{MN_ACCERR}} | {{CNN_COV}} / {{CNN_ACCERR}} |
| Median CPU latency (batch 1) | {{MN_LAT}} | {{CNN_LAT}} |
| Cold training time on this laptop | {{MN_TRAIN}} | {{CNN_TRAIN}} |
| ECE (raw scores) | {{MN_ECE}} | {{CNN_ECE}} |
| Grad-CAM attention on leaf (heuristic) | {{MN_ATT}} | {{CNN_ATT}} |

McNemar exact test on the same images: p = {{MCN_P}} ({{MCN_ONLY_MN}} images only {{MN_NAME}} got right vs {{MCN_ONLY_CNN}} only {{CNN_NAME}}).
Hardware: {{CPU}}, {{RAM}} RAM, CPU only.

## Viva questions and answers

**1. Why is the official PlantVillage test set not in your headline numbers?**
The quick profile is a pilot: it trains on 100 images per class and reports on a *pilot_test* subset carved from the published training partition, by whole leaf groups. The official test list is kept untouched for the final full-profile evaluation, so no choice I made during development was influenced by it.

**2. How did you prevent data leakage?**
PlantVillage has several photos of the same physical leaf. I recovered leaf identities from the dataset metadata and assigned whole leaf groups to one split only; leaves that appear in both the published train and test lists were quarantined from the training side; exact duplicate files were removed. `prepare_data` aborts if any group crosses splits, and a test checks it.

**3. Why MobileNetV3-Small, and how was it chosen?**
I trained a compact CNN from scratch and a transfer-learned MobileNetV3-Small, and chose the served model **only** by validation macro F1 ({{MN_VALF1}} vs {{CNN_VALF1}}). Test results were computed afterwards. MobileNet also suits CPU deployment ({{MN_PARAMS}} parameters, ~{{MN_LAT}} per image).

**4. What does "Needs review" mean, and how was the threshold set?**
If the top softmax score is below a threshold, the app does not commit to an answer. The threshold was chosen on validation data: the lowest error among accepted images while still accepting at least 80% of images. On the pilot test it accepted {{MN_COV}} of images with {{MN_ACCERR}} error on those, against {{MN_FULLERR}} error if it had to answer everything. The risk–coverage curve shows the whole trade-off.

**5. Is a score of 0.99 a 99% probability of disease?**
No. Softmax scores are model outputs, not calibrated probabilities. I measured calibration: ECE {{MN_ECE}} for MobileNet (mean score {{MN_MEANCONF}} vs accuracy {{MN_ACC_PCT}}). Temperature scaling fitted on validation data changes ECE to {{MN_ECE_T}}; it is reported as an analysis, and the app shows raw scores with that caveat.

**6. What does Grad-CAM show, and what doesn't it show?**
It shows which regions at one convolutional layer increased the predicted class score — coarse (7×7 for MobileNet). It does not show lesion boundaries, damaged area or severity. A heuristic analysis found MobileNet puts {{MN_ATT}} of attention on the leaf (ratio {{MN_RATIO}} to leaf area), while the compact CNN puts most attention off the leaf on {{CNN_OFFLEAF}} of images — a warning sign of background shortcuts in these lab photos.

**7. Would this work on field photos?**
Not without further work. PlantVillage photos are single leaves on a plain background. Field photos have clutter, multiple leaves, other diseases and other cameras. Robustness tests already show sensitivity to blur (macro F1 {{MN_BLUR3}} at blur radius 3). Evaluation on PlantDoc or own field photos is listed as future work.

**8. Why three consecutive readings for an alert?**
A single out-of-range reading can be a sensor glitch, a door opening or a watering event. Requiring three consecutive readings (6 s in the simulator, minutes with real devices) suppresses one-off spikes; three normal readings clear it. The thresholds (85% RH, 25% soil) are illustrative software settings that need local agronomic validation — I don't claim they are disease thresholds.

**9. How do you keep simulated and real sensor data apart?**
Every reading is stored with a `source`; simulated device ids use a reserved prefix that real devices cannot use; each device is bound to one plot and source (conflicts return 409); the UI, alerts and PDF all label simulated data; and the demo can run with `-SensorSource device` to show real readings only.

**10. How do sensor readings affect the disease prediction?**
They don't, by design. The image model sees pixels only. Sensor rules feed a separate recommendation that combines both kinds of evidence into inspection steps — e.g. "inspect Greenhouse A first: the photo and the sensors both point here." Tests verify that scores and heatmaps are byte-identical before and after a scenario change. The system never recommends pesticides, doses or irrigation.

## Statistical honesty — say this if asked about significance

The pilot test has {{N}} images from {{GROUPS}} leaf groups. Intervals resample leaf groups, but leaves photographed in one session are still correlated, so the intervals are probably optimistic; McNemar treats images as independent pairs. The results support "MobileNet is better than the compact CNN on these controlled photos" (macro-F1 difference CI {{DIFF_CI}}), not any claim about field accuracy.
