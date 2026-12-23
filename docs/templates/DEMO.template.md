# CropPulse — demo guide and viva preparation

## Before the session (preflight, ~2 min)

1. Plug in the charger; close heavy apps (browser tabs, Teams). Disconnect Wi-Fi if you want to prove offline operation.
2. In the project folder:
   ```powershell
   .\check.ps1 -Profile quick      # must end with "READY"; outbound network is blocked during the check
   .\demo.ps1 -Profile quick -Reset
   ```
3. In the browser (opens automatically at http://127.0.0.1:8000): zoom 100%, window maximised (designed for 1366×768 and up).
4. Confirm: the Overview banner shows **Simulated sensors** and a green **Live** chip; Evaluation page shows the *Pilot results · quick profile* banner.
5. Open the `demo-images` folder in File Explorer, ready for the upload part.
6. Keep a backup ready: `docs/sample-report.pdf`, `docs/screenshots/` and `docs/results-quick.md` (open them if anything fails).

If the port is busy: `.\demo.ps1 -Port 8010`. If the UI says *Model setup required*: run `.\prepare.ps1 -Profile quick` (the trained model is missing).

## Full walkthrough (8–10 min)

Use this when you have the time; the three-minute version below is the same story, shorter.

| Step | Do this | You should see | Say |
|---|---|---|---|
| 1. Dashboard | Open **Overview**, Greenhouse A | Three live charts, latest leaf result, inspection queue | "One screen: current conditions, the last leaf result, and what to inspect first. Sensors are simulated and labelled." |
| 2. Scan | **Scan a leaf** → sample **3** | *Late blight 0.993*, above the review threshold, four checks passed | "This leaf was held out from training. The photo passes four checks before any disease score is computed." |
| 3. Reference | **Reveal reference label** | *Matches prediction* | "The label was hidden until now, so you saw the model answer first." |
| 4. Grad-CAM | **Show model attention** | Original and heat map side by side | "Warm areas raised this score most. It is a coarse 7×7 map, not a map of damage." |
| 5. Uncertainty | Sample **7** (or **2**) | *Needs review*, orange ring | "Here the top score is below the threshold, so the app asks for a person." |
| 6. Wrong crop | **Upload photo** → `demo-images/1-banana-leaf.jpeg` | *Unsupported crop*, no disease result | "Without this check, the disease model calls this banana leaf Early blight with a score of 1.000. A classifier must pick one of its classes; the check stops it first." |
| 7. Field photo | Upload `2-tomato-field-photo.jpg` | *Unable to verify*, Tomato passed, Photo style failed | "It recognises tomato, but the disease model is not reliable on field photos, so it does not guess." |
| 8. Conditions | Sample **3** again → **Compare conditions** → *High humidity* | 1, 2, 3 readings, then an alert; advice changes, scores do not | "Same leaf, different conditions. Three readings in a row are needed, about 6 seconds." |
| 9. Record | **Save comparison** → **Export PDF** | One-page PDF | "Both snapshots are frozen and exported." Then **Restore normal readings**. |
| 10. History | **History** | Accepted and rejected photos, filters, PDFs | "Rejected photos are kept too, without a disease result." |
| 11. Evaluation | **Evaluation** → an amber confusion cell | Headline figures, real mistakes, input-check table | "Every number is measured, including the weak ones." |

**Limitation to raise yourself:** upload `4-known-limitation-septoria.jpg`. Septoria is not one of the four classes, yet the leaf passes and is called Leaf mold at 0.778, flagged *Needs review*. In testing about half of tomato leaves with unsupported diseases passed the checks.

The three upload images were picked to show typical outcomes; they are not evidence of accuracy (`demo-images/README.md`).

## Three-minute demo script

| Time | Screen and action | What to say |
|---|---|---|
| 0:00–0:20 | **Overview**, Greenhouse A | "CropPulse combines two kinds of evidence for one tomato plot: a photo of a leaf, and live temperature, humidity and soil readings. In this demo the sensors are simulated and labelled so everywhere; real devices post to the same API." |
| 0:20–0:55 | **Scan a leaf** → pick a sample from the held-out tray | "The sample tray holds leaves the model never saw in training or selection. It predicts {{MN_NAME}} scores for four classes. If the top score is below a threshold fixed on validation data, it says *Needs review* rather than pretending to be sure." Point to the score bars and review chip. |
| 0:55–1:20 | **Show model attention** | "Grad-CAM shows the coarse regions that raised this score — a 7×7 grid upsampled. It is not a map of damage or severity, and I never present it that way." It opens side by side with the original. |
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
Not yet, and the app says so. PlantVillage photos are single leaves on a plain background. On 514 field photos of the four supported classes, the disease model would have been right on 32.9%, so the input check returns *Unable to verify* for almost all field photos (4 of 831 accepted). Field use needs field training data. Details: `docs/input-validation.md`.

**8. Why three consecutive readings for an alert?**
A single out-of-range reading can be a sensor glitch, a door opening or a watering event. Requiring three consecutive readings (6 s in the simulator, minutes with real devices) suppresses one-off spikes; three normal readings clear it. The thresholds (85% RH, 25% soil) are illustrative software settings that need local agronomic validation — I don't claim they are disease thresholds.

**9. How do you keep simulated and real sensor data apart?**
Every reading is stored with a `source`; simulated device ids use a reserved prefix that real devices cannot use; each device is bound to one plot and source (conflicts return 409); the UI, alerts and PDF all label simulated data; and the demo can run with `-SensorSource device` to show real readings only.

**10. How do sensor readings affect the disease prediction?**
They don't, by design. The image model sees pixels only. Sensor rules feed a separate recommendation that combines both kinds of evidence into inspection steps — e.g. "inspect Greenhouse A first: the photo and the sensors both point here." Tests verify that scores and heatmaps are byte-identical before and after a scenario change. The system never recommends pesticides, doses or irrigation.

**11. Why not just raise the confidence threshold to reject a banana leaf?**
Because softmax confidence cannot see it: the banana leaf scored 1.000. Tuned to the same loss of valid leaves, softmax confidence still accepted 86.5% of unsupported test photos. The check in use, a crop classifier plus distance to the training photos, accepted 1.7%.

**12. Could you remove the background so field photos work?**
I tested it on validation photos, with the pass mark fixed beforehand. Cropping to the leaf got 2 of 169 field photos accepted, one of them classified correctly. Replacing the background got 8 accepted, all 8 wrong, and it rejected more than half of the genuine studio leaves. I did not adopt either. This used simple colour-based segmentation; a trained segmentation model might do better.

## Statistical honesty — say this if asked about significance

The pilot test has {{N}} images from {{GROUPS}} leaf groups. Intervals resample leaf groups, but leaves photographed in one session are still correlated, so the intervals are probably optimistic; McNemar treats images as independent pairs. The results support "MobileNet is better than the compact CNN on these controlled photos" (macro-F1 difference CI {{DIFF_CI}}), not any claim about field accuracy.
