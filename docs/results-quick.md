# CropPulse — Pilot results (quick profile)

_Generated from `artifacts/quick/eval/results.json` on 2026-12-22T17:15:01.488069+00:00. Do not edit by hand: re-run `.\prepare.ps1` to regenerate._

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
| MobileNetV3-Small (transfer) **(served)** | 0.942 | 0.946 | 0.943 | **0.942** | 0.919 | 31.2 / 49.7 | 72 | 1.52 M | 6.2 MB | 21 s |
| Compact CNN (from scratch) | 0.861 | 0.869 | 0.862 | **0.856** | 0.890 | 15.9 / 18.2 | 35 | 0.32 M | 1.3 MB | 214 s |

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

## Notes and limitations

- Selection of epochs and of the served architecture used validation macro F1 only.
- The review threshold was fixed on validation data before these test examples were scored.
- Results come from controlled PlantVillage leaf photos (single leaf, plain background) and will not transfer directly to field photos with clutter, multiple leaves, other diseases or different cameras.
- Grad-CAM is a coarse indication of influential regions at one layer; it is not damaged-area segmentation, severity, or proof of disease.
- Sensor readings in the demo are simulated; the sensor rules never change image scores, and no model was trained on photo–sensor pairs.

Source: Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). Using Deep Learning for Image-Based Plant Disease Detection. Frontiers in Plant Science, 7, 1419. https://doi.org/10.3389/fpls.2016.01419 — PlantVillage images, CC BY-SA 3.0.
