# CropPulse — Pilot results (quick profile)

_Generated from `artifacts/quick/eval/results.json` on 2026-12-22T18:06:38.256296+00:00. Do not edit by hand: re-run `.\prepare.ps1` to regenerate._

> **Pilot results.** The quick profile trains on ~100 images per class and evaluates on an independent pilot subset held out from the published training partition. The official PlantVillage test set is untouched and reserved for the full profile. Treat these numbers as indicative, with wide uncertainty.

## Setup

- Hardware: 12th Gen Intel(R) Core(TM) i5-1235U (10 cores / 12 threads), 16.8 GB RAM, Windows 11; Python 3.11.9, torch 2.5.1+cpu (10 threads), CPU only.
- Data: PlantVillage colour, Hugging Face `mohanty/PlantVillage` @ `9e9759986896`, images from GitHub `spMohanty/PlantVillage-Dataset` @ `7f7ecc7e1eac`. Seed 42. Dataset fingerprint `01166f2a5515a8fa`.
- Evaluation split: **pilot_test** — Pilot evaluation subset — leaf groups held out from the published training partition (never used for fitting, selection or thresholds).

## Dataset counts (images actually used)

| Split | Healthy | Early blight | Late blight | Leaf mold | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 101 | 100 | 100 | 100 | 401 |
| val | 25 | 28 | 28 | 28 | 109 |
| pilot_test | 51 | 52 | 53 | 52 | 208 |
| demo | 2 | 2 | 2 | 2 | 8 |

Audit:

- Leaf groups shared by the published train and test lists: 5 (training-side images quarantined: 5).
- Exact duplicate files across splits (quarantined): 0; leaf-group overlap between splits: 0.
- Images without a published leaf ID (treated as separate leaves): Early_blight 1, healthy 592, Leaf_Mold 0, Late_blight 989.
- Limitation: Leaf IDs come from the published leaf map; images without an ID are treated as separate leaves, so two photos of the same unmapped leaf could still fall into different splits.
- Limitation: Exact-duplicate checks only cover the images downloaded for this profile.

## Model comparison

| Model | Accuracy | Macro P | Macro R | Macro F1 | Val macro F1 | Latency median/p95 (ms) | Grad-CAM (ms) | Params | Size | Train time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MobileNetV3-Small (transfer) **(served)** | 0.942 | 0.946 | 0.943 | **0.942** | 0.919 | 20.1 / 23.6 | 74 | 1.52 M | 6.2 MB | 63 s |
| Compact CNN (from scratch) | 0.861 | 0.869 | 0.862 | **0.856** | 0.890 | 12.0 / 14.9 | 25 | 0.32 M | 1.3 MB | 157 s |

Latency: batch size 1, 20 warm-up runs then 200 timed runs, preprocessing (crop, resize, normalise) + forward pass + softmax. Train time is wall-clock including feature extraction (cold start).

## Per-class results

**MobileNetV3-Small (transfer)**

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| Healthy | 0.962 | 1.000 | 0.981 | 51 |
| Early blight | 0.864 | 0.981 | 0.919 | 52 |
| Late blight | 0.980 | 0.925 | 0.951 | 53 |
| Leaf mold | 0.978 | 0.865 | 0.918 | 52 |

Confusion matrix (rows = reference, columns = predicted):

|  | Healthy | Early blight | Late blight | Leaf mold |
| --- | ---: | ---: | ---: | ---: |
| Healthy | 51 | 0 | 0 | 0 |
| Early blight | 0 | 51 | 1 | 0 |
| Late blight | 0 | 3 | 49 | 1 |
| Leaf mold | 2 | 5 | 0 | 45 |

**Compact CNN (from scratch)**

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| Healthy | 0.961 | 0.961 | 0.961 | 51 |
| Early blight | 0.776 | 1.000 | 0.874 | 52 |
| Late blight | 0.892 | 0.623 | 0.733 | 53 |
| Leaf mold | 0.849 | 0.865 | 0.857 | 52 |

Confusion matrix (rows = reference, columns = predicted):

|  | Healthy | Early blight | Late blight | Leaf mold |
| --- | ---: | ---: | ---: | ---: |
| Healthy | 49 | 2 | 0 | 0 |
| Early blight | 0 | 52 | 0 | 0 |
| Late blight | 1 | 11 | 33 | 8 |
| Leaf mold | 1 | 2 | 4 | 45 |

## Needs-review trade-off (threshold fixed on validation)

| Model | Threshold | Val coverage | Test coverage | Deferred | Error (all) | Error (accepted) | Error (deferred) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MobileNetV3-Small (transfer) | 0.986 | 86.2% | 82.7% | 17.3% | 5.8% | 1.2% | 27.8% |
| Compact CNN (from scratch) | 0.578 | 85.3% | 82.7% | 17.3% | 13.9% | 5.2% | 55.6% |

Rule: Threshold on the top softmax score chosen on validation data only: lowest error among accepted images while accepting at least 80% of validation images; ties broken toward higher coverage. This is a project design choice, not a clinical standard.

## Research analyses

> Statistical limitations: the quick profile scores a small pilot subset (a few hundred images from a few hundred leaves) of controlled PlantVillage photos. Confidence intervals resample leaf groups, but leaves photographed under the same conditions are still correlated, so intervals are likely optimistic. McNemar's test treats images as independent pairs, which overstates the effective sample size when one leaf contributes several images. No analysis here measures performance on field photos. Robustness perturbations are synthetic. The attention measure uses a heuristic colour-based leaf mask, not expert lesion annotations.

### 95% bootstrap confidence intervals (resampling leaf groups)

| Model | Accuracy [95% CI] | Macro F1 [95% CI] |
| --- | ---: | ---: |
| Compact CNN (from scratch) | 0.861 [0.790, 0.919] | 0.856 [0.786, 0.910] |
| MobileNetV3-Small (transfer) | 0.942 [0.890, 0.981] | 0.942 [0.887, 0.980] |

Resamples: 2000; unit: leaf groups (79 groups, 208 images).

### McNemar's exact test (paired, same test images)

- Both correct: 170, both wrong: 3, only Compact CNN (from scratch) correct: 9, only MobileNetV3-Small (transfer) correct: 26.
- Exact two-sided p = 0.005988. The disagreement is unlikely under equal error rates (p < 0.05): MobileNetV3-Small (transfer) is more accurate on these images. Images from one leaf are not independent, so treat this as indicative.

### Risk–coverage

| Model | AURC (lower is better) | Error @100% coverage | Error @80% coverage |
| --- | ---: | ---: | ---: |
| Compact CNN (from scratch) | 0.025 | 13.9% | 4.8% |
| MobileNetV3-Small (transfer) | 0.006 | 5.8% | 1.2% |

### Calibration

| Model | ECE (15 bins) | Temperature (fit on val) | ECE after scaling | NLL | NLL after scaling |
| --- | ---: | ---: | ---: | ---: | ---: |
| Compact CNN (from scratch) | 0.085 | 0.57 | 0.048 | 0.358 | 0.313 |
| MobileNetV3-Small (transfer) | 0.037 | 2.64 | 0.040 | 0.181 | 0.170 |

Temperature scaling is an analysis only; the app shows raw softmax scores.

### Robustness to image perturbations (macro F1)

| Condition | Compact CNN (from scratch) | MobileNetV3-Small (transfer) |
| --- | ---: | ---: |
| Clean | 0.856 | 0.942 |
| Blur (radius 1.5) | 0.522 | 0.850 |
| Blur (radius 3) | 0.517 | 0.617 |
| Darker (×0.6) | 0.519 | 0.927 |
| Brighter (×1.4) | 0.727 | 0.938 |
| JPEG quality 20 | 0.837 | 0.900 |
| Gaussian noise σ=0.06 | 0.758 | 0.864 |
| Rotation 30° | 0.825 | 0.866 |
| Rotation 90° | 0.856 | 0.966 |

Synthetic perturbations applied to the original photo before the model's own crop and resize. They probe sensitivity to image quality; they are not a substitute for field photos.

### Grad-CAM attention analysis (heuristic)

| Model | Attention on leaf mask | Leaf area share | Attention / area ratio | Images with >50% attention off-leaf | n |
| --- | ---: | ---: | ---: | ---: | ---: |
| Compact CNN (from scratch) | 34.3% | 34.6% | 0.93 | 73.1% | 208 |
| MobileNetV3-Small (transfer) | 54.3% | 34.6% | 1.64 | 33.7% | 208 |

Heuristic: attention share is the fraction of the (min–max normalised, ReLU) Grad-CAM map that falls inside a colour-based leaf mask. A ratio above 1 means attention concentrates on the leaf more than its area alone would predict. The mask is not a lesion annotation, so this says nothing about whether the model looks at diseased tissue. Mask quality can be reviewed in attention-mask-check.png (16 images); the mask can miss parts of very dark leaves, which lowers the on-leaf share for those images.

## Notes and limitations

- Selection of epochs and of the served architecture used validation macro F1 only.
- The review threshold was fixed on validation data before these test examples were scored.
- Results come from controlled PlantVillage leaf photos (single leaf, plain background) and will not transfer directly to field photos with clutter, multiple leaves, other diseases or different cameras.
- Grad-CAM is a coarse indication of influential regions at one layer; it is not damaged-area segmentation, severity, or proof of disease.
- Sensor readings in the demo are simulated; the sensor rules never change image scores, and no model was trained on photo–sensor pairs.

Source: Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). Using Deep Learning for Image-Based Plant Disease Detection. Frontiers in Plant Science, 7, 1419. https://doi.org/10.3389/fpls.2016.01419 — PlantVillage images, CC BY-SA 3.0.
