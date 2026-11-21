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

## Reproducing

```sh
python -m src.paths              # print resolved paths; run this first on a new machine
python -m src.fetch_images       # 494 2D mammograms (~2.4 GB), skip if the data is already local
python -m src.images             # build the preprocessing cache
python -m src.run_text_baseline  # text metrics -> artifacts/text_baseline_metrics.json
python -m src.image_baseline --smoke   # prove the training loop runs before spending GPU hours
```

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
export TORCH_HOME=/scratch/$USER/torch
python -c "from torchvision import models; models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)"
```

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
