# Model card — CropPulse tomato leaf screener

*Generated from `artifacts/quick/eval/results.json` and `research.json` (2026-12-22 18:06:38 UTC). Do not edit by hand; edit `docs/templates/model-card.template.md`.*

## Model details

| | |
|---|---|
| Served model | MobileNetV3-Small — version `mobilenet_v3_small/quick/20261222T180633Z-840bab` |
| Alternative trained | Compact CNN (from scratch), `simple_cnn/quick/20261222T180523Z-e310fe` |
| Selection rule | highest validation macro F1 (ties: fewer parameters); test data not used (validation macro F1: MobileNetV3-Small 0.919, Compact CNN 0.890) |
| Input | One RGB photo; centre square crop → 224×224 → ImageNet normalisation |
| Output | Softmax scores over Healthy, Early blight, Late blight, Leaf mold; *Needs review* if top score < 0.986 |
| Parameters / size | 1,521,956 / 6.2 MB |
| Training mode | ImageNet init; frozen backbone (BatchNorm eval); new head trained on cached features |
| Framework | PyTorch 2.5.1+cpu (CPU) |
| Profile | **quick** — pilot figures: 100 training images per class, evaluated on a held-out pilot subset; the official test list was not used |

## Intended use

A screening aid for **one tomato leaf per photo**, to prioritise in-person inspection together with plot sensor readings. Not a diagnosis; not for treatment decisions; confirm with an agronomist or extension officer.

**Out of scope:** other crops, other tomato diseases or pests, whole plants or canopies, fruit, multiple leaves per photo, severity estimation, and any automated pesticide or irrigation action. On its own this model gives every photo confident-looking scores for the four classes, including photos that are not tomato leaves. The app therefore runs an input validator first and scores only photos verified as supported tomato leaves; its measured errors are in [input-validation.md](input-validation.md).

## Data

PlantVillage colour images (Hughes & Salathé; Mohanty et al., 2016; CC BY-SA 3.0), controlled lab photos of single detached leaves on a plain background. Revisions are pinned (see README).
Leaf groups are kept within one split; the published test list is untouched by the quick profile.

| Split | Images |
|---|---|
| train | 401 |
| val | 109 |
| pilot test | 208 |
| demo | 8 |

## Performance — pilot test (208 images, 79 leaf groups)

| Metric | MobileNetV3-Small | Compact CNN |
|---|---|---|
| Accuracy [95% CI] | 0.942 [0.890, 0.981] | 0.861 [0.790, 0.919] |
| Macro F1 [95% CI] | 0.942 [0.887, 0.980] | 0.856 [0.786, 0.910] |
| Coverage at review threshold | 82.7% | 82.7% |
| Error on accepted images | 1.2% | 5.2% |
| Error if every image is answered | 5.8% | 13.9% |
| AURC (lower is better) | 0.006 | 0.025 |
| ECE raw → temperature-scaled | 0.037 → 0.040 | 0.085 → 0.048 |
| Median / p95 CPU latency (batch 1) | 20 ms / 24 ms | 12 ms / 15 ms |
| Cold training time | 63 s | 2.6 min |

Per-class results and the confusion matrix: [`results-quick.md`](results-quick.md). Paired McNemar test: p = 0.00599. Macro-F1 difference (MobileNetV3-Small − Compact CNN) +0.086 [+0.019, +0.161].
Hardware: 12th Gen Intel(R) Core(TM) i5-1235U, 16.8 GB RAM, Windows 11.

### Robustness (macro F1, synthetic perturbations)

| Condition | MobileNetV3-Small | Compact CNN |
| --- | ---: | ---: |
| Clean | 0.942 | 0.856 |
| Blur (radius 1.5) | 0.850 | 0.522 |
| Blur (radius 3) | 0.617 | 0.517 |
| Darker (×0.6) | 0.927 | 0.519 |
| Brighter (×1.4) | 0.938 | 0.727 |
| JPEG quality 20 | 0.900 | 0.837 |
| Gaussian noise σ=0.06 | 0.864 | 0.758 |
| Rotation 30° | 0.866 | 0.825 |
| Rotation 90° | 0.966 | 0.856 |

### Grad-CAM attention (heuristic)

MobileNetV3-Small: 54% of attention on a colour-based leaf mask covering 35% of the view (ratio 1.64); peak on the leaf in 86% of images.
Compact CNN: 34% on the leaf (ratio 0.93); most attention off the leaf on 73% of images, suggesting reliance on background cues of these lab photos.
The mask is heuristic (not a lesion annotation) and can miss parts of very dark leaves; see `figures/quick/attention-mask-check.png`.

## Limitations and risks

- **Domain shift:** lab photos only; accuracy on field photos is unknown and expected to be lower.
- **Small pilot sample:** 208 test images from 79 leaves; intervals resample leaf groups but are likely optimistic; McNemar treats images as independent.
- **Closed set:** four classes; no "not a tomato leaf" class; other diseases will be forced into one of the four. The separate input validator reduces both problems but does not remove them.
- **Scores are not probabilities;** calibration is imperfect (see ECE).
- **Grad-CAM is coarse** and shows influence, not damaged tissue.
- **Sensor thresholds are illustrative** and sensor data in the demo is simulated.

## Ethical and practical considerations

The app never recommends pesticides, doses or irrigation; it orders inspection steps and asks for expert confirmation. Uploaded photos stay on the laptop; EXIF metadata is removed on upload.
