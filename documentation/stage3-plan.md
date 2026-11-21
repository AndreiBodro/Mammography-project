# Stage 3 plan — patient-level split and qualitative error examples

**Status:** proposed, not implemented. Written 2026-10-31 in response to lab feedback.

## Why

The lab reviewer asked two questions and made one request:

1. Is the task only binary (normal vs. abnormal)? — Yes, and that stays for now; see §6.
2. Is the train/validation/test split patient-level? — **No, and this is a real defect.**
3. Add 1–2 correctly and 1–2 incorrectly predicted images per class to the report.

### What we found on (2)

`src/data.py::stratified_split` stratifies by class but keys on `image_id`; there is no patient
grouping. DMID publishes no patient identifier — the metadata sheet has eight columns (reference
number, view, tissue, abnormality, class, X, Y, radius), the HuggingFace mirror we use ships only
TIFFs, ROI masks and that sheet (no radiology reports), and the source paper never states a patient
count. It does state that two views are recorded per breast, so multiple images per patient
certainly exist.

Patient identity turns out to be recoverable from the image numbering. Walking `IMG001…IMG510` in
order and cutting a group whenever a view repeats (or at four images) yields **165 groups over 510
images**, ~3.1 images each, of which 81 are complete four-view sets. Validated against breast
tissue density, which is a property of the patient rather than of the image: density is constant
within **82.6%** of multi-image groups, against **57.1%** expected at random (maximum 63.9% over
2000 shuffles).

Applied to the committed split, this gives:

| | Images | Sharing an inferred patient with train |
| --- | --- | --- |
| Test | 26 | **13 (50%)** |
| Validation | 28 | 15 (54%) |

The reported test figures (accuracy 0.731, recall 0.846) are therefore optimistic, and the report's
claim in §4.5 that the split "is asserted to be leak-free" is true only at image level.

## Constraint that shapes the implementation

`data/raw/` is gitignored — only the 180 PNGs and `labels.csv` are committed — and
`download.py::write_labels` needs each TIFF's source dimensions to normalise the annotation
geometry. Those TIFFs are deleted after conversion. So `labels.csv` cannot be regenerated without
re-downloading ~2 GB of source images: the patient column must be **backfilled** into the existing
file rather than rebuilt.

## Steps

### 1. Infer and persist the patient id — `src/metadata.py`, new `src/patients.py`

`infer_patient_ids(findings)` applies the cut rule above. It must run over the **full 510-image
sheet**, not over `labels.csv`: the 180-image sample has gaps in the numbering that would break the
rule. `python -m src.patients --backfill` adds a `patient_id` column to `labels.csv`, fetching only
`Metadata.xlsx` (~100 KB) if it is absent locally. `download.py` writes the column natively from
here on. The density-consistency check ships as a test, so the proxy's justification is executable
rather than only prose.

### 2. Group-aware split — `src/data.py`

New `grouped_split()` built on `StratifiedGroupKFold`. This over `GroupShuffleSplit` because 12 of
the 114 groups present in our sample are class-mixed (one breast abnormal, the other normal), so a
group has no single class label to stratify on. `stratified_split()` stays untouched, so the
currently published numbers remain reproducible and the two splits are directly comparable.

Split sizes will drift off 126/28/26: 114 groups at ~1.58 images each puts the test split near 17
groups ≈ 27 images. The report table takes the actual counts.

### 3. Retrain and compare

Same hyperparameters, 40 epochs, seed 42, writing `artifacts/metrics_grouped.json` alongside the
existing `artifacts/metrics.json`. Accuracy is expected to fall, and that drop is itself the
deliverable: it quantifies what the leak was worth. Background run, ~20–25 min on CPU.

### 4. Optional — 5-fold grouped cross-validation

`StratifiedGroupKFold(n_splits=5)`, reported as mean ± standard deviation. This is the fix §7 of the
report already admits is needed, and it removes the noise of a single 17-group holdout. Cost ~1.5–2 h
as a background run. Recommended order: steps 1–3 first, so there is a comparable single-split
number, then this if time allows.

### 5. Qualitative figure — notebook §6, `artifacts/qualitative_examples.png`

A 2×4 grid: two each of true negative, true positive, false positive and false negative, each
annotated with true label, prediction and confidence, and with the annotation circle overlaid on the
abnormal cases. Built from the **group-aware** model, not the current one.

Risk: the current model has exactly two false negatives, so after retraining that cell may hold zero
or one. In that case the figure shows what exists and says so, rather than being padded.

### 6. Report and README edits

- §4.1 — note on patient grouping and the absent identifier.
- §4.5 — correct "asserted to be leak-free" to *image-level* leak-free; add the proxy method and its
  validation.
- §4.6 — both result sets side by side.
- §4.7 / §7 — limitations, including that the patient id is inferred rather than published.
- New figure referenced from the results section.
- `software-solution/ai/README.md` — the new `labels.csv` column and the `--backfill` command.

### 7. Not in scope here — the binary question

Binary stays for stage 3's leakage work. On the current sample the published severity field gives 42
benign / 39 malignant / 9 undefined among the 90 abnormal images, so a three-class split would leave
roughly six images per abnormal class in the test set. Moving to normal / benign / malignant requires
resampling a larger slice of DMID (510 images available, 310 abnormal) and is tracked separately.

## Verification

- Assert no `patient_id` appears in two partitions.
- Assert the 13 previously contaminated test images are no longer co-located with their group.
- Re-run in a fresh kernel to confirm the new numbers reproduce.

## Commits

One branch, six commits (step 1 backfill, step 2 split, step 3 metrics, step 5 figure, step 6 docs),
which also serves the ≥6-PR-per-member requirement. No push or PR without explicit approval.
