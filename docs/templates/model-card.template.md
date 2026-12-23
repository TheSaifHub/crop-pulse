# Model card — CropPulse tomato leaf screener

*Generated from `artifacts/{{PROFILE}}/eval/results.json` and `research.json` ({{GENERATED}}). Do not edit by hand; edit `docs/templates/model-card.template.md`.*

## Model details

| | |
|---|---|
| Served model | {{MN_NAME}} — version `{{MN_VERSION}}` |
| Alternative trained | {{CNN_NAME}} (from scratch), `{{CNN_VERSION}}` |
| Selection rule | {{SELECT_REASON}} (validation macro F1: {{MN_NAME}} {{MN_VALF1}}, {{CNN_NAME}} {{CNN_VALF1}}) |
| Input | One RGB photo; centre square crop → 224×224 → ImageNet normalisation |
| Output | Softmax scores over Healthy, Early blight, Late blight, Leaf mold; *Needs review* if top score < {{MN_THR}} |
| Parameters / size | {{MN_PARAMS}} / {{MN_SIZE}} |
| Training mode | {{MN_MODE}} |
| Framework | PyTorch {{TORCH}} (CPU) |
| Profile | **{{PROFILE}}** — {{PILOT_TEXT}} |

## Intended use

A screening aid for **one tomato leaf per photo**, to prioritise in-person inspection together with plot sensor readings. Not a diagnosis; not for treatment decisions; confirm with an agronomist or extension officer.

**Out of scope:** other crops, other tomato diseases or pests, whole plants or canopies, fruit, multiple leaves per photo, severity estimation, and any automated pesticide or irrigation action. On its own this model gives every photo confident-looking scores for the four classes, including photos that are not tomato leaves. The app therefore runs an input validator first and scores only photos verified as supported tomato leaves; its measured errors are in [input-validation.md](input-validation.md).

## Data

PlantVillage colour images (Hughes & Salathé; Mohanty et al., 2016; CC BY-SA 3.0), controlled lab photos of single detached leaves on a plain background. Revisions are pinned (see README).
Leaf groups are kept within one split; the published test list is untouched by the quick profile.

| Split | Images |
|---|---|
{{SPLIT_ROWS}}

## Performance — {{SPLIT}} ({{N}} images, {{GROUPS}} leaf groups)

| Metric | {{MN_NAME}} | {{CNN_NAME}} |
|---|---|---|
| Accuracy [95% CI] | {{MN_ACC}} {{MN_ACC_CI}} | {{CNN_ACC}} {{CNN_ACC_CI}} |
| Macro F1 [95% CI] | {{MN_F1}} {{MN_F1_CI}} | {{CNN_F1}} {{CNN_F1_CI}} |
| Coverage at review threshold | {{MN_COV}} | {{CNN_COV}} |
| Error on accepted images | {{MN_ACCERR}} | {{CNN_ACCERR}} |
| Error if every image is answered | {{MN_FULLERR}} | {{CNN_FULLERR}} |
| AURC (lower is better) | {{MN_AURC}} | {{CNN_AURC}} |
| ECE raw → temperature-scaled | {{MN_ECE}} → {{MN_ECE_T}} | {{CNN_ECE}} → {{CNN_ECE_T}} |
| Median / p95 CPU latency (batch 1) | {{MN_LAT}} / {{MN_P95}} | {{CNN_LAT}} / {{CNN_P95}} |
| Cold training time | {{MN_TRAIN}} | {{CNN_TRAIN}} |

Per-class results and the confusion matrix: [`results-{{PROFILE}}.md`](results-{{PROFILE}}.md). Paired McNemar test: p = {{MCN_P}}. Macro-F1 difference ({{MN_NAME}} − {{CNN_NAME}}) {{DIFF}} {{DIFF_CI}}.
Hardware: {{CPU}}, {{RAM}} RAM, {{OS}}.

### Robustness (macro F1, synthetic perturbations)

{{ROBUSTNESS_TABLE}}

### Grad-CAM attention (heuristic)

{{MN_NAME}}: {{MN_ATT}} of attention on a colour-based leaf mask covering {{MN_AREA}} of the view (ratio {{MN_RATIO}}); peak on the leaf in {{MN_PEAK}} of images.
{{CNN_NAME}}: {{CNN_ATT}} on the leaf (ratio {{CNN_RATIO}}); most attention off the leaf on {{CNN_OFFLEAF}} of images, suggesting reliance on background cues of these lab photos.
The mask is heuristic (not a lesion annotation) and can miss parts of very dark leaves; see `figures/{{PROFILE}}/attention-mask-check.png`.

## Limitations and risks

- **Domain shift:** lab photos only; accuracy on field photos is unknown and expected to be lower.
- **Small pilot sample:** {{N}} test images from {{GROUPS}} leaves; intervals resample leaf groups but are likely optimistic; McNemar treats images as independent.
- **Closed set:** four classes; no "not a tomato leaf" class; other diseases will be forced into one of the four. The separate input validator reduces both problems but does not remove them.
- **Scores are not probabilities;** calibration is imperfect (see ECE).
- **Grad-CAM is coarse** and shows influence, not damaged tissue.
- **Sensor thresholds are illustrative** and sensor data in the demo is simulated.

## Ethical and practical considerations

The app never recommends pesticides, doses or irrigation; it orders inspection steps and asks for expert confirmation. Uploaded photos stay on the laptop; EXIF metadata is removed on upload.
