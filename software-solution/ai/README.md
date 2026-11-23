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

## Stage 2 training implementations

Install the AI dependencies once from this `ai/` directory before running either trainer:

```powershell
py -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

In VS Code, reload the workspace, open a notebook, choose **Select Kernel** in the upper right,
and select the Python interpreter at `software-solution/ai/.venv/Scripts/python.exe`. The notebook
kernel must use this environment; installing packages into another Python installation will not
make them available to it.

Then run the ResNet-50 trainer with the same environment:

```powershell
.venv\Scripts\python -m src.train_resnet50 --epochs 15
```

The first training run downloads the ImageNet-pretrained model weights.

Two interchangeable image-level classifiers use the same DMID subset, seeded stratified split,
augmentations, binary labels (`normal` / `abnormal`), and evaluation metrics:

- **ViT-B/16:** `python -m src.train --epochs 15` (from this `ai/` directory). Uses the
  ImageNet-21k pretrained Hugging Face checkpoint and fine-tunes the top transformer blocks.
- **ResNet-50:** `python -m src.train_resnet50 --epochs 15` (from this `ai/` directory). Uses
  torchvision's ImageNet-pretrained ResNet-50 and fine-tunes its final residual stage by default.

Both scripts select the saved model by validation ROC-AUC and evaluate once on the held-out test
split. Their weights and metrics are saved separately under `artifacts/` so either result can be
reproduced and compared without overwriting the other.

The ResNet-50 training curves, test metrics, confusion matrix and image-level error inspection are
in `notebooks/03_resnet50_evaluation.ipynb`.

## Layout

```
ai/
├── data/       # the subset actually used (large source files are not committed)
├── notebooks/  # EDA and training, code cells alternating with explanations
└── src/        # reusable helpers imported by the notebooks
```
