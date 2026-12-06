# AI — data, EDA and model training

This folder holds the intelligent part of the project: the dataset, the exploratory analysis and the
training of the classification model. The model is evaluated here; it is wired into the backend at a
later stage of the project.

## Dataset: DMID (Digital Mammography Dataset for Breast Cancer Diagnosis)

| | |
| --- | --- |
| Source | [`MyTwinLab/DMID_Breast_Cancer_Mammography_Dataset`](https://huggingface.co/datasets/MyTwinLab/DMID_Breast_Cancer_Mammography_Dataset) (HuggingFace) |
| Images | 511 TIFF mammograms (`TIFF Images/`) |
| Annotations | `Metadata.xlsx` — 647 findings over 510 referenced images |
| Extra | 269 pixel-level ROI masks (`ROI Masks/`) |
| Licence | Public research dataset, redistributed ungated on HuggingFace |

> The course project description lists MIAS, DDSM, INbreast and DBT as candidate sources. We selected
> DMID because it uses the **same annotation schema as mini-MIAS** while being reliably available —
> the official MIAS host (`peipa.essex.ac.uk`) was unreachable at the time of writing.

### Annotation schema

Per finding, `Metadata.xlsx` provides:

| Column | Meaning |
| ------ | ------- |
| 1 | Image reference number (`IMG001`, …) |
| 2 | Mammogram view — `CCRT`, `CCLT`, `MLORT`, `MLOLT` |
| 3 | Background tissue — `F` fatty, `G` fatty-glandular, `D` dense-glandular |
| 4 | Abnormality type — `CALC`, `CIRC`, `SPIC`, `MISC`, `ARCH`, `ASYM`, `NORM` |
| 5 | Class — `B` benign, `M` malignant, `N` undefined |
| 6, 7 | X, Y image coordinates of the centre of the abnormality |
| 8 | Approximate radius (px) of a circle enclosing the abnormality |

Columns 6–8 give a circle per finding, which converts directly into the normalised bounding box the
backend API already returns — so the red risk overlay in the web application is driven by the same
geometry the model is trained against.

### Class distribution (from `Metadata.xlsx`)

- **Image-level binary: 200 normal / 310 abnormal** — close to balanced
- Malignant findings on 130 images, benign on 166 (20 images carry both)
- Abnormality types: `CIRC` 178, `CALC` 80, `MISC` 76, `SPIC` 43, remainder combined/rare
- Background tissue is strongly skewed — `G` 548, `F` 78, `D` 19 — so tissue density is **not** a
  usable stratification variable and is reported descriptively only

### Verified properties

These were checked against the data rather than assumed, because getting either wrong would
silently corrupt the labels:

- **Coverage.** The sheet references 510 images and 511 TIFFs are published; all 510 referenced
  images are available, so nothing is lost to reconciliation.
- **Y origin is the top-left.** mini-MIAS measures Y from the *bottom*, and DMID copies its column
  schema, so this had to be confirmed. Comparing the annotation centre against the centroid of the
  published ROI mask for 14 single-finding images puts the top-left reading closer in **14 of 14**
  cases, with a mean error below 1% of image size. No vertical flip is applied.

### Known caveats

- TIFFs are high-resolution and uncompressed (~10.5 MB median, ~5 GB in total), so only the
  stratified subset actually used is downloaded, and it is stored as rescaled 8-bit PNGs.
- Source images vary in size (e.g. 3521x4784 and 4752x6000), so annotation geometry is normalised
  against each image's own dimensions.

### Ethics and legal

The dataset is published for research use and contains no patient identifiers. It is used here only
for an academic course assignment. This work is a prototype and is **not** a medical device.

## Layout

```
ai/
├── data/       # the subset actually used (large source files are not committed)
├── notebooks/  # EDA and training, code cells alternating with explanations
└── src/        # reusable helpers imported by the notebooks
```

---

# Stage 3 onward: the Romanian collections and the adenopathy task

Stage 3 moves off DMID onto two collections published by Adél Bajcsi, and changes the question from
*normal vs abnormal* to the one agreed with the radiologist: **given a mammogram of a breast with a
known tumour and the accompanying reports, does this patient have axillary adenopathy?**

| | Dense (RDBMC) | Adipose (RABMC) |
| --- | --- | --- |
| Kaggle | `bajcsiadel96/romanian-dense-breast-mammography-collection` | `bajcsiadel96/romanian-adipose-breast-mammogram-collection` |
| Access | public, CC BY 4.0 | private share, **licence "Unknown"** |
| Clinical metadata | `metadata.csv` in the dataset | a separate published spreadsheet |
| Breasts / patients | 448 / 244 | 532 / 297 |
| Adenopathy label | `Mass_Associated features` field | mined from Romanian free text |

Nothing derived from the adipose collection should be redistributed until its licence is confirmed.

## Three properties of this data that the code enforces

1. **Patient ids are namespaced.** Both collections number patients from `0001` and **203 of the
   4-digit ids appear in both**, while the collections are disjoint by breast density — so those are
   different people. `BreastRecord.patient_id` is `{collection}-{id}` and is the only valid
   grouping key.
2. **Reports are patient-level, not breast-level.** The two breasts of a patient carry
   byte-identical text (235/235 ultrasound, 233/235 mammography), so one narrative covers both.
   `src/reports.py` segments by laterality; without it a test row's input text is verbatim in
   training. See `documentation/adenopathy-research.md` §4.
3. **A missing label is not a negative.** The dense associated-features field is blank for all 197
   breasts with no mass, so blank means *not assessed*.

## Modules

| Module | Purpose |
| ------ | ------- |
| `paths.py` | every data location, overridable by environment variable |
| `reports.py` | laterality segmentation of the Romanian reports |
| `schema.py` | the canonical `BreastRecord` both collections map onto |
| `labels.py` | adenopathy extraction: LVI decoy, negation, hedging, specimen sections |
| `rdbmc.py` / `rabmc.py` | per-collection loaders |
| `cohort.py` | cohort assembly with explicit exclusion accounting |
| `splits.py` | `StratifiedGroupKFold` on patient, with executable leak checks |
| `fetch.py` / `fetch_images.py` | per-file Kaggle fetching |
| `images.py` | preprocessing and the image dataset |
| `text_baseline.py` | TF-IDF baselines |
| `image_baseline.py` | pretrained CNN backbones |
| `feature_probe.py` | scikit-learn probe on frozen features — the image branch's control |
| `fusion.py` | late fusion of the two branches, on the folds both of them used |
| `pooling_probe.py` | how the feature map is reduced, and the probe as a drop-in branch |
| `probe_calibration.py` | Platt and isotonic scaling of the probe, fitted inside the training split |
| `text_tuning.py` | nested and flat search of the text branch, and the selection bias it measures |
| `gradcam.py` | where the branch looks: the axilla, the tissue control, the tumour test |
| `tabular_baseline.py` | the coded tumour description (BI-RADS, shape, margin, quadrant) as a branch |
| `pathology_baseline.py` | the biopsy histopathology (Nottingham grade, receptors, HER2, Ki-67) as a branch |
| `size_baseline.py` | the tumour's diameter, pulled out of the report prose, as a branch |
| `fetch_tomo.py` | tomosynthesis previews, which are all of the tomosynthesis that can be read |
| `tomo_probe.py` | whether a second view helps, when the second view is a 425x266 preview |
| `indomain.py` | pretraining the backbone on the mammograms the cohort does not use |
| `axilla_probe.py` | cropping to the axillary corner at native resolution, against the whole breast |
| `calibration.py` | whether the fused score is a probability, and the recalibration that makes it one |
| `intervals.py` | patient-level bootstrap intervals and the subgroup breakdown |
| `text_variants.py` | character n-grams and their union with words, against the adopted word analyser |
| `export_model.py` | fits the adopted model on every breast and writes the deployment bundle |
| `predict.py` | scores one breast from a bundle: the entry point an application calls |
| `resample_probe.py` | resampling filters, their ringing and whether the classifier notices |
| `embeddings.py` | DINOv2 and Romanian text encoders against the incumbent representations |
| `figures.py` | every figure in the report, rendered from the committed artifacts |

## Reproducing

```sh
python -m src.paths              # print resolved paths; run this first on a new machine
python -m src.fetch_images       # 494 2D mammograms (~2.4 GB), skip if the data is already local
python -m src.images             # build the preprocessing cache
python -m src.run_text_baseline  # text metrics -> artifacts/text_baseline_metrics.json
python -m src.image_baseline --smoke   # prove the training loop runs before spending GPU hours
```

**No Kaggle account is needed for any of that.** The dense collection is public, images included —
verified with `HOME` pointed at an empty directory and `KAGGLE_API_TOKEN` unset. Only the adipose
collection, which is a private share, requires credentials; `fetch.py` uses a token when one is
present and never refuses locally for want of one.

Then the two runs that produce reportable numbers, and the fusion that consumes them:

```sh
python -m src.feature_probe      # control: expect ROC-AUC ~0.630 on the dense cohort
python -m src.image_baseline --backbone all --epochs 30 --trainable-blocks 0
python -m src.fusion --backbone resnet50   # joins both branches -> artifacts/fusion_metrics.json
```

Pass `--backbone` rather than letting fusion choose. Without it, the image branch is the entry with
the best mean PR-AUC, and on the committed artifact that margin is **0.0013** between convnext_tiny
and resnet50 (paired p = 0.979) — selection on noise. resnet50 is the reported configuration because
it is the one backbone significantly above the calibrated null (p = 0.004), a criterion that looks
only at the branch and so cannot bias the fusion result.

**Run `feature_probe.py` after any change to the training loop, the preprocessing or the
transforms.** Fitting a logistic regression to frozen ResNet-50 features and training an
`nn.Linear(2048, 2)` head on those same features are the *same model*, so the two must agree within
noise. For weeks they did not — the probe reached 0.630 while the trained head sat at 0.42–0.46,
below chance — and that gap was a frozen-`BatchNorm` bug (see `image_baseline.set_train_mode`). The
probe is a control, not a number to report.

`fusion.py` re-runs the text branch itself (seconds on CPU) and reads the image branch's
out-of-fold predictions from `artifacts/image_baseline_metrics.json`, so the expensive half is
never repeated. Both branches derive their folds from `splits.repeated_folds` on the same cohort
with the same seed, so the partitions coincide by construction; `fusion.py` verifies that rather
than assuming it, and refuses to run on mismatched repeats, unknown breast ids or incomplete
coverage. Give each configuration its own `MIRPR_ARTIFACT_DIR` — both scripts always write to the
same filename, so otherwise the second run overwrites the first.

## Running on a cluster

```sh
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124  # match nvidia-smi
pip install -r requirements.txt

export MIRPR_RDBMC_DIR=/path/to/RDBMC          # the directory holding metadata.csv and pngs/
export MIRPR_CACHE_DIR=/scratch/$USER/mirpr-cache
```

Point `MIRPR_RDBMC_DIR` at the inner `RDBMC/` directory the archive unzips to, not its parent.
`MIRPR_ARTIFACT_DIR` should **not** be scratch — those are the reported results.

**Pretrained weights.** `image_baseline.py` downloads ImageNet weights (~100 MB per backbone) on
first use. Compute nodes are often firewalled, so fetch them on a login node first and share the
cache:

```sh
export TORCH_HOME=$HOME/.cache/torch   # absolute, always: see below
python -c "from torchvision import models; models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)"
```

**Set `TORCH_HOME` to an absolute path; do not rely on the default.** If `XDG_CACHE_HOME` is set but
*empty* — as it is on the UBB cluster box — torch computes its cache directory as the **relative**
path `torch`, because `os.getenv("XDG_CACHE_HOME", "~/.cache")` returns `""` for a set-but-empty
variable instead of the default. Weights then land under whatever the current working directory is,
every run from a new directory re-downloads ~290 MB, and because the resulting `torch/` sits beside
`src/`, `ruff` reads `import torch` as a first-party package and reports different results depending
on where you invoke it. Check with `python -c "import torch; print(torch.hub.get_dir())"` — the
answer must be absolute.

## Results so far

Text only, 5×5 repeated patient-grouped folds, nodal sentences scrubbed:

| Cohort | n | Prevalence | ROC-AUC | PR-AUC |
| ------ | - | ---------- | ------- | ------ |
| **dense only** | 114 | 37.7% | **0.801 ± 0.085** | **0.693 ± 0.113** |
| adipose only | 86 | 50.0% | 0.709 ± 0.102 | 0.735 ± 0.115 |
| pooled | 200 | 43.0% | 0.745 ± 0.074 | 0.667 ± 0.088 |

Dense-only is the honest headline: a single collection, a curated label, and a leakage gap of
−0.003. **Pooling is not a free sample-size win** — report text identifies its own collection at
ROC-AUC 1.000, the two differ in prevalence, so collection identity alone predicts the label at
0.561, and cross-collection transfer is *below chance* (0.348 / 0.358). Per-collection figures are
the ones to quote.

Image only, dense cohort, linear probes at 30 epochs on the same folds (`--trainable-blocks 0`):

| Backbone | ROC-AUC | PR-AUC | p vs calibrated null |
| -------- | ------- | ------ | -------------------- |
| **resnet50** | **0.593 ± 0.116** | 0.552 ± 0.117 | **0.004** |
| convnext_tiny | 0.571 ± 0.137 | 0.553 ± 0.127 | 0.025 |
| efficientnet_v2_s | 0.559 ± 0.105 | 0.517 ± 0.111 | 0.055 |

The null is **0.513 ± 0.087**, calibrated over 20 label shuffles — not 0.5. The three backbones are
**not** separable from one another (pairwise paired p = 0.24–0.98, bar efficientnet-vs-resnet50 on
PR-AUC at 0.042); what the table establishes is that the branch beats chance with the first two.
Compare configurations **paired over the shared folds**, never by their means: the 30-vs-60-epoch
choice looked like a 0.005 difference in the means and was settled only by the paired test.

**Resolution is the single biggest lever found, and 768 px is where it peaks.** resnet50, 30 epochs,
same folds:

| Input | Batch | ROC-AUC | PR-AUC | Recall |
| ----- | ----- | ------- | ------ | ------ |
| 384 px | 16 | 0.593 ± 0.116 | 0.552 ± 0.117 | 0.429 |
| **768 px** | **8** | **0.645 ± 0.109** | **0.605 ± 0.119** | 0.387 |
| 768 px | 4 | 0.648 ± 0.108 | 0.607 ± 0.115 | 0.303 |
| 1536 px | 4 | 0.575 ± 0.117 | 0.534 ± 0.126 | 0.125 |

384 → 768 px is +0.055 PR-AUC paired (17/25 folds, p = 0.010); 768 → 1536 px is **−0.073 PR-AUC
(3/25 folds, p = 0.0001)**, and at 1536 px the branch no longer clears the calibrated null on PR-AUC
(13/25, p = 0.46) while its recall collapses to 0.125. Both steps were run **with the batch-size
confound controlled**, because each needed a smaller batch to fit in 8 GB: batch 16 → 8 at 384 px is
worth −0.002 PR-AUC (p = 0.40) and batch 8 → 4 at 768 px is worth +0.001 (p = 0.72), so both the gain
and the loss are resolution. **Any run that lowers the batch to fit a bigger input owes this control.**

**It is not the pooling.** That was the first hypothesis (resnet50's final map is 12 × 12 / 24 × 24 /
48 × 48 at those inputs and is only ever seen average-pooled, so bigger inputs might dilute a local
finding across more positions than they sharpen). Tested by reducing the same spatial map three ways
in one forward pass, scored with the frozen-feature probe:

| PR-AUC, frozen features | 384 px | 768 px | 1536 px |
| ----------------------- | ------ | ------ | ------- |
| average pooling | 0.597 ± 0.102 | **0.670 ± 0.125** | 0.611 ± 0.102 |
| max pooling | 0.613 ± 0.110 | 0.615 ± 0.121 | 0.551 ± 0.079 |
| both concatenated | 0.605 ± 0.107 | 0.660 ± 0.130 | 0.591 ± 0.103 |

Max pooling is worse at 768 px (−0.055, p = 0.005) and at 1536 px (−0.059, p = 0.0002), and the
768 → 1536 loss survives every scheme (−0.059 / −0.064 / −0.069, all p < 0.015). The degradation is
in the representation, not the reduction. Don't re-test pooling; a backbone trained at higher
resolution, or per-tile classification, is the untried direction.

**The probe beats the trained head at every resolution** (0.670 vs 0.605 PR-AUC at 768 px, p = 0.009)
and fusion does not improve on its own: `mean` goes 0.768 → 0.763 (p = 0.63) because it cannot rescale
a branch. **Platt-calibrating the probe in-fold fixes the scale** and lifts `mean` to 0.789, raising
the gain over text alone from +0.076 to +0.097 PR-AUC (20/25 folds, p = 0.001) — but it is only +0.021
over the adopted pipeline at **p = 0.35**, so it does not displace it. The calibrator is fitted on a
patient-grouped inner CV of the training split, never on the test fold. Platt leaves the branch's
ROC-AUC bit-identical (0.6924), which is the check; isotonic ties runs of scores at this sample size
and costs the branch 0.057 PR-AUC, so don't use it.

| Image branch at 768 px | `mean` | `stack_lr` |
| ---------------------- | ------ | ---------- |
| trained head (**adopted**) | **0.768 ± 0.082** | 0.727 ± 0.107 |
| probe, uncalibrated | 0.763 ± 0.107 | 0.772 ± 0.121 |
| probe, **Platt** | **0.789 ± 0.104** | 0.782 ± 0.112 |

Reproduce: `python -m src.pooling_probe --fusion` and `python -m src.probe_calibration`.

**Calibrating the fused score is the one change adopted since stage 4, and it is free.** The table
above calibrates a *branch*, which reorders the fused scores and so needs a significance test it
loses. Calibrating the *output* cannot reorder anything, because Platt scaling is strictly
monotone, so PR-AUC and ROC-AUC come out bit-identical and the headline stays 0.768. What it fixes
is that the fused score was never a probability: calibration slope **5.90** against a perfect 1.0,
expected calibration error **0.204**, and a mean of **0.467** against an observed prevalence of
0.377. After the map: slope **2.17**, ECE **0.121**, mean **0.377**, and the Brier score improves
on **25 of 25 folds (p < 0.00001)**. The deployment bundle carries the two coefficients and
`src.predict` applies them, except to a one-branch score, which is out of distribution and is
flagged instead. Full account in `documentation/stage5-improvements.md` §8.

Reproduce: `python -m src.calibration`, then `python -m src.export_model`.

**How precise is 0.768? Wider than the fold standard deviation suggests.** `src.intervals`
resamples **patients** rather than folds, 2000 times, because 114 breasts come from 110 patients
and a patient's two breasts are not independent. The fused PR-AUC interval is [0.610, 0.852]. More
importantly, the gain of fusion over text, which is the project's research question, is
**+0.116 [+0.002, +0.216] on PR-AUC and +0.034 [-0.028, +0.095] on ROC-AUC**: the first excludes
zero by a hair and the second does not. The paired fold test and the bootstrap answer different
questions, and both belong in the report. Reproduce: `python -m src.intervals`, about a minute on
CPU.

**Character n-grams were the last cheap text idea and they lose.** `char_wb` at 3 to 5 scores
0.665 PR-AUC against the adopted word analyser's 0.693, at 2 to 6 it scores 0.660, and the union of
words and characters 0.688; none is significant after Holm correction and all three are worse
fused. Reproduce: `python -m src.text_variants`, about two minutes on CPU.

**Grad-CAM is exact for this branch, not approximate.** A linear head on globally average-pooled
features has constant gradient `W[c,k]/(H·W)` per feature-map cell, so Grad-CAM reduces to the
original CAM; `src/gradcam.py` backpropagates anyway and asserts the two agree (max 1.1e-06).
Laterality standardisation puts the chest wall on the left, so the axilla is the upper-left corner:

| CAM mass, upper-left quadrant | n | share |
| ----------------------------- | - | ----- |
| uniform map would give | | 0.250 |
| **positives** | 48 | **0.390** |
| **negatives** | 94 | **0.327** |

Mann-Whitney **p = 0.014**. This complicates the "axilla is out of frame" reading, but do not lean on
it: a frozen-probe head on identical features produces CAMs agreeing only at median Spearman 0.340.
Overlays are patient images and are **not committed** — `python -m src.gradcam --render <dir>`.

**Tuning the text branch does not help, and measuring that gave us a selection bias.** Six settings
(`sublinear_tf`, `min_df`, `max_df`, n-gram range, stop words, `C`) were never searched. Searched two
ways over 288 configurations:

| Text branch, 25 folds | PR-AUC |
| --------------------- | ------ |
| baseline, never searched (**adopted**) | **0.6925** |
| nested CV, honest | 0.6846 |
| flat best of 288, optimistic | 0.7075 |

Nested is 0.008 *below* baseline (8/25 folds, p = 0.26), and fusing it in drops `mean` from 0.768 to
0.744. The inner selection chose **18 distinct configurations across 25 folds**, so at ~91 training
breasts it ranks differences smaller than its own noise. Keep the adopted settings.

The gap between flat and nested, **+0.023 PR-AUC**, is what one round of tuning on the reported folds
buys for free — the same size as differences this project declines to claim elsewhere. Reproduce:
`python -m src.text_tuning` (~17 min CPU, or `--flat-only` for ~3 min).

Build a cache before raising the input (`python -m src.images --size N`); the dataset now raises
rather than silently upsample from a smaller cache.

Late fusion, resnet50 at **768 px**, paired per-fold against text alone:

| Combiner | ROC-AUC | PR-AUC | Δ PR-AUC | Folds better | p |
| -------- | ------- | ------ | -------- | ------------ | - |
| text only | 0.801 ± 0.085 | 0.693 ± 0.113 | — | — | — |
| image only | 0.645 ± 0.109 | 0.605 ± 0.119 | −0.087 | 7/25 | 0.030 |
| **`mean`** | **0.829 ± 0.068** | **0.768 ± 0.082** | **+0.076** | **23/25** | **<0.001** |
| `stack_lr` | 0.811 ± 0.082 | 0.727 ± 0.107 | +0.034 | 17/25 | 0.007 |

**Imaging adds signal text does not have**, even though the image branch alone is much the weaker:
+0.076 PR-AUC on 23 of 25 folds. Quote `mean` — it fits nothing, so it is both the strongest and the
most deployable; its one weakness is that it cannot reweight a mis-scaled branch, which is why
`stack_lr` stays in the table. Improving the image branch from 384 to 768 px lifted `mean` from
+0.052 to +0.076 and left `stack_lr` at +0.034, which is what a meta-learner starved of data looks
like. `rank_mean` and `stack_lr_calibrated` are in the artifact but are **transductive** — they rank
within the test fold — so they are not deployable and are not quoted.

Artifacts: `image_baseline_metrics.json` is the three-backbone 384 px comparison,
`image_baseline_metrics_768.json` the adopted 768 px run, and `fusion_metrics.json` records which of
them it consumed under `image_source`.
