# AI — data, EDA and model training

This folder holds the intelligent part of the project: the dataset, the exploratory analysis and the
training of the classification model. The model is evaluated here; it is wired into the backend at a
later stage of the project.

## Dataset: DMID (Digital Mammography Dataset for Breast Cancer Diagnosis)

| | |
| --- | --- |
| Source | [`MyTwinLab/DMID_Breast_Cancer_Mammography_Dataset`](https://huggingface.co/datasets/MyTwinLab/DMID_Breast_Cancer_Mammography_Dataset) (HuggingFace) |
| Images | 453 TIFF mammograms (`TIFF Images/`) |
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

### Known caveats

- `Metadata.xlsx` references **510** images but only **453** TIFFs are published. The EDA reconciles
  the two and works from the intersection.
- TIFFs are high-resolution and uncompressed (~10.5 MB median, ~5.2 GB in total), so only the
  stratified subset actually used is downloaded and committed.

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
