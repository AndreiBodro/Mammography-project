# AI for Women's Health: Breast Cancer Detection in Mammograms

**Technical report — MIRPR 2026–2027, Group 2**

| | |
| --- | --- |
| Project | Project 2 — *Identificarea cancerului de sân* (owner: dl. dr. Andrei Roman) |
| Team | Andrei-Darius Bodrogean, Rareș-Andrei Bogdan, Alexandra Bochiș |
| Stages covered | Stage 1 (basic application flow) and Stage 2 (intelligent algorithm + small data) |
| Repository | `software-solution/` (code and data), `documentation/` (this report) |

> **Drafting note.** This Markdown draft is the content source for the LaTeX report required by the
> course (`Report/texModel/model.tex`). All reported figures in §3.1 were taken from the papers
> themselves (via Europe PMC full text, arXiv and OpenAlex), except ViT's ImageNet top-1 figures,
> which are the widely cited values from the paper's own results tables and are worth spot-checking
> against Table 2 of arXiv:2010.11929.

---

## 1. Introduction

### 1.1 What the project does

The project builds an intelligent system that assists radiologists in the early diagnosis of breast
cancer from mammograms. The delivered system has two parts: a web application into which a clinician
drags one or more mammograms, and an AI model that classifies each image and highlights the region
responsible for its decision.

### 1.2 Why it matters

Breast cancer survival depends strongly on how early the disease is found, and screening programmes
generate far more images than radiologists can comfortably read. Interpretation is genuinely hard,
for reasons intrinsic to the imaging modality:

- **Tissue density varies between patients**, and dense glandular tissue can both mimic and conceal a
  mass.
- **A mammogram is a projection**, so overlapping anatomy creates structures that look like findings
  but are not.
- **The visual difference between benign and malignant masses is subtle** — margin shape and
  spiculation rather than anything obvious.

Manual reading is therefore time-consuming and subject to human error and fatigue, which is precisely
the case for a supporting AI system. The intent is explicitly **decision support, not replacement**:
the system must show *where* it thinks the abnormality is so a human can audit its reasoning.

---

## 2. Problem description and application functionality

### 2.1 Informal ("plastic") description

A woman has a screening mammogram. The images arrive at a radiologist who must decide, for each one,
whether anything there warrants further investigation. Our system sits beside that radiologist. The
images are dropped into a browser window; within a moment each one comes back marked either clear or
suspicious, and where suspicious, with a red region drawn over the area that caused the alarm. The
radiologist keeps the decision; the system contributes a second opinion and a pointer.

### 2.2 Formal description

Let $I \in \mathbb{R}^{H \times W}$ be a grayscale mammogram. We learn a function

$$f(I) \rightarrow (y, c, R)$$

where

- $y \in \{\text{normal}, \text{abnormal}\}$ is the image-level finding,
- $c \in [0, 1]$ is the model's confidence in that finding,
- $R = \{(x_i, y_i, w_i, h_i)\}$ is a set of axis-aligned regions of interest, with coordinates
  normalised to $[0,1]$ relative to the image dimensions, localising the abnormality.

At the current stage the learned component covers $(y, c)$; $R$ is derived from annotation geometry
and is not yet predicted (see §6).

**Inputs.** Grayscale mammogram images. The source data is high-bit-depth TIFF; the application
accepts PNG and JPEG.

**Outputs.** A binary finding per image, a confidence score, and zero or more risk regions.

**Users.** Radiologists and clinicians performing or reviewing breast cancer screening. The system is
a research prototype and is not a medical device.

**How performance is measured.** Accuracy, precision, recall and F1 on the abnormal class, plus
ROC-AUC across decision thresholds. **Recall is the primary metric.** The two error types are not
equally costly: a false negative is a missed cancer, whereas a false positive costs an additional
imaging round. A summary that weighted them equally — plain accuracy alone — would be clinically
misleading.

### 2.3 Application functionality (stage 1)

The application implements the full basic flow:

| Capability | Behaviour |
| --- | --- |
| Upload | Drag-and-drop or file picker; multiple images per submission |
| Validation | PNG and JPEG accepted; other types rejected client-side and rebuffed server-side with HTTP 415 |
| Analysis | Images posted as multipart form data to the backend, which returns one result per image |
| Verdict display | Per-image badge ("cancer detected" / "no cancer detected") with a confidence percentage |
| Risk localisation | Each returned region drawn as a red overlay on the image, positioned from normalised coordinates |
| Feedback states | Idle, analysing (with spinner and count), results, and error states |
| Safety | A permanent disclaimer that this is a research mock-up, not a diagnosis |

Per the course staging, the prediction at stage 1 is **hard-coded rather than learned**: the mocked
model returns a fixed confidence and places the risk region at the centre of the image. The learned
model developed in stage 2 is evaluated in notebooks and is integrated into the application at
stage 5.

---

## 3. Related work and technologies

### 3.1 Related work

Six works, grouped by the two architecture families the project brief directs us towards. For each
we record the data used, the method, the reported performance, the libraries and whether code is
published — the five things the course asks for.

| # | Work | Data | Method | Reported performance | Code |
| --- | --- | --- | --- | --- | --- |
| 1 | ViT (2020) | ImageNet, CIFAR-100, VTAB; pretrained on ImageNet-21k / JFT-300M | Pure transformer over 16x16 patches | 88.55% top-1 ImageNet (ViT-H/14, JFT-300M); 85.30% (ViT-L/16, ImageNet-21k) | yes |
| 2 | DeiT (2020) | ImageNet-1k only | Data-efficient training + distillation token | 83.1% top-1; up to 85.2% with distillation | yes |
| 3 | CrossViT (2021) | ImageNet-1k | Dual-branch small/large patches fused by cross-attention | +2% over DeiT on ImageNet-1k | yes |
| 4 | MammoViT (2025) | KAU-BCMD, 5662 mammograms, 4-class BI-RADS | ResNet50 features -> SMOTE -> ViT | **97.44% accuracy** (4-class) | no |
| 5 | Gutierrez-Cardenas (2024) | DDSM and INbreast mammograms | Frozen ViT features -> PCA -> MLP/SVM | **98%** acc/prec/recall/F1 (DDSM); **95%** (INbreast) | no |
| 6 | Chowa et al. (2023) | BUSI, 780 breast ultrasound images | 10 ROI features as graph nodes, Spearman-correlation edges, GNN | **99.48% accuracy**, F1 99.28% | no |

> **These numbers are not comparable to ours, and only partly to each other.** The datasets differ
> (mammography vs ultrasound), the tasks differ (binary benign/malignant, binary normal/abnormal,
> four-class BI-RADS), and the dataset sizes differ by an order of magnitude. Section 4.7 explains
> why our own figures are not yet a basis for a SOTA comparison; that is stage 3's work.

#### Transformer architectures — foundational

**1. ViT — Dosovitskiy et al. (2020), *An Image is Worth 16x16 Words*, arXiv:2010.11929**

Establishes that a pure transformer applied directly to sequences of image patches, with no
convolutions, can match or beat state-of-the-art CNNs — *and* that it does so "while requiring
substantially fewer computational resources to train." Introduces the patch-embedding + `[CLS]`
token design our model uses. The crucial finding for us is the **dependency on pretraining scale**:
ViT underperforms comparable CNNs when trained on ImageNet-1k alone and overtakes them only after
large-scale pretraining. That is the direct justification for fine-tuning a pretrained checkpoint on
180 images rather than training anything from scratch.
*Technologies:* JAX/Flax officially; PyTorch weights via HuggingFace `transformers` — which is the
route we take. *Code:* [google-research/vision_transformer](https://github.com/google-research/vision_transformer).

**2. DeiT — Touvron et al. (2020), *Training data-efficient image transformers*, arXiv:2012.12877**

The most directly relevant of the foundational papers to a small-data project. It removes ViT's
dependence on hundreds of millions of proprietary images: training on **ImageNet-1k only**, "on a
single computer in less than 3 days," an 86M-parameter reference model reaches **83.1% top-1**
(single-crop, no external data). Its teacher-student *distillation token* pushes this to **85.2%**,
competitive with convnets. The lesson we borrow is that heavy augmentation and regularisation, not
more data alone, are what make transformers viable on limited data.
*Technologies:* PyTorch, timm. *Code:* [facebookresearch/deit](https://github.com/facebookresearch/deit).

**3. CrossViT — Chen, Fan & Panda (2021), ICCV**

A dual-branch transformer that processes small-patch and large-patch tokens in separate branches and
fuses them by cross-attention, with a token-fusion module that keeps complexity **linear** rather
than quadratic. The authors report outperforming DeiT "by a large margin of 2%" on ImageNet-1k for a
small to moderate increase in FLOPs and parameters. Relevant because mammographic findings occur at
radically different scales — our own data shows lesion radii spanning 20–2355 px (§4.2) — which is
precisely the multi-scale problem CrossViT targets, and a candidate architecture for stage 4.
*Technologies:* PyTorch. *Code:* [IBM/CrossViT](https://github.com/IBM/CrossViT).

#### Transformer architectures — applied to mammography

**4. MammoViT — Al Mansour, Alshomrani, Alfahaid & Almutairi (2025), *Diagnostics* 15(3), 285, DOI 10.3390/diagnostics15030285**

The closest work to ours, and the most instructive. A **hybrid**: a pretrained **ResNet50** extracts
2048-dimensional hierarchical features, which are reshaped into non-overlapping patches with
positional encodings and passed to a **Vision Transformer** for long-range dependencies. Trained on
the **KAU-BCMD** dataset (King Abdulaziz University; 1416 patient cases, 5662 mammography images in
DICOM) for **four-class BI-RADS** classification. The class distribution is severely imbalanced —
BI-RADS 1: 1865 images, BI-RADS 3: 387, BI-RADS 4: 102, BI-RADS 5: 24 — which the authors correct
with **SMOTE**. Optimised with Keras Tuner and validated by **5-fold cross-validation** with early
stopping; images standardised to 224x224 RGB.
*Reported:* **97.44% accuracy** across four BI-RADS categories.
*Technologies:* TensorFlow/Keras, Keras Tuner, pandas, NumPy. *Data:* published on Kaggle.
*Code:* no repository provided.

**Why this matters for our design.** MammoViT does *not* feed whole downsampled mammograms to a
transformer; it puts a convolutional feature extractor in front. That is independent support for the
resolution limitation we measured in §4.7 — at 224x224, 38% of our annotated lesions are smaller
than a single ViT patch — and it points at the most promising stage 4 change.

**5. Gutierrez-Cardenas (2024), *Breast Cancer Classification Through Transfer Learning with Vision Transformer, PCA, and Machine Learning Models*, IJACSA 15(4), DOI 10.14569/ijacsa.2024.01504104**

Methodologically the closest sibling to our approach, and the lighter-weight variant of it: a ViT
pretrained on ImageNet is used as a **frozen feature extractor**, the embeddings are reduced with
**PCA**, and classification is done by a conventional **MLP or SVM** rather than a fine-tuned head.
*Reported:* the ViT + PCA + MLP combination reaches an average **accuracy, precision, recall and
F1-score of 98% on DDSM** and **95% on INbreast**, which the author describes as comparable to the
state of the art. *Code:* not stated.

This is a useful stage 3 baseline precisely because it is cheap: it isolates how much of the
performance comes from the pretrained representation alone, with no fine-tuning at all.

#### Graph neural network architectures

**6. Chowa et al. (2023), *Graph neural network-based breast cancer diagnosis using ultrasound images with optimized graph construction integrating the medically significant features*, J. Cancer Res. Clin. Oncol. 149(20), 18039–18064, DOI 10.1007/s00432-023-05464-w**

Represents the GNN branch of the brief. Classifies breast tumours as benign or malignant from
**ultrasound** (not mammography). The graph construction is the contribution: **ten features are
extracted from the ROI based on radiologists' diagnostic markers**, their significance checked with
density plots and t-tests; **each image becomes a node** and **edges are weighted by the Spearman
correlation** between feature vectors. The model is configured by ablation study and **Bayesian
optimisation**, then evaluated at several correlation thresholds to find the shallowest effective
graph, with **k-fold cross-validation** for consistency. A HOG-descriptor baseline over whole images
is used as a control.
*Data:* the public **BUSI** dataset — 780 PNG ultrasound images, average resolution ~500x500,
split normal / benign / malignant (the benign-vs-malignant task uses 647 of them).
*Reported:* at a correlation threshold of 0.95, **99.48% test accuracy, precision and recall of
100%, F1 99.28%**, while removing 85.5% of graph edges; the HOG-feature control reaches 86.91%.
*Technologies:* Spektral (GNNs in TensorFlow/Keras) is cited for the implementation; PyTorch
Geometric is the other standard in this family. *Code:* not provided; the dataset is public.

> **A caution worth recording.** As printed, these figures are mutually inconsistent: precision and
> recall of exactly 100% would imply an F1 of 100% and perfect accuracy, yet accuracy is 99.48% and
> F1 is 99.28%. The numbers are therefore rounded, per-class, or averaged in some unstated way. More
> generally, several of the medical papers above report 97–99% on datasets of a few hundred to a few
> thousand images, which is high enough to warrant checking how the splits were constructed before
> treating them as targets. We note this not to dismiss the results but because stage 3 requires us
> to compare against them, and a comparison against an unclear protocol is not a comparison.

> **Additional candidate** (if a seventh is wanted): Agyekum et al. (2025), *A comparative analysis
> of three graph neural network models for predicting axillary lymph node metastasis in early-stage
> breast cancer*, Scientific Reports 15(1), 13918.

### 3.2 Tools and technologies

| Layer | Choice | Why |
| --- | --- | --- |
| Frontend | SvelteKit 3 + Svelte 5 (runes), TypeScript | Compiled framework, minimal runtime; runes give fine-grained reactivity for the upload→analysing→results state machine |
| Styling | Tailwind CSS 4 | Utility-first; keeps the overlay positioning logic close to the markup |
| Backend | Python 3.14 + FastAPI | Async, automatic OpenAPI docs, Pydantic validation; Python keeps the API in the same language as the model |
| Validation | Pydantic | Enforces the `[0,1]` coordinate contract for risk areas at the API boundary |
| ML framework | PyTorch 2.14 | Standard for research code; CPU and GPU from the same source |
| Pretrained models | HuggingFace `transformers` | Provides ViT-Base/16 pretrained on ImageNet-21k |
| Metrics | scikit-learn | Reference implementations of all reported metrics |
| Data source | HuggingFace Hub | Per-file download, so only the sampled subset is fetched |
| Dev environment | Nix flake, Docker Compose | One reproducible toolchain; both services run with hot reload |

**Architecture.** Client–server. The browser posts images directly to the FastAPI backend (CORS
enabled); the backend runs inference and returns JSON. Nothing is persisted and there is no
authentication — appropriate for a prototype handling no real patient data.

---

## 4. The intelligent algorithm (stage 2)

### 4.1 Dataset

**DMID — Digital Mammography Dataset for Breast Cancer Diagnosis**, obtained from its
[HuggingFace mirror](https://huggingface.co/datasets/MyTwinLab/DMID_Breast_Cancer_Mammography_Dataset).

The brief lists MIAS, DDSM, INbreast and DBT. We selected DMID because it uses the **same annotation
schema as mini-MIAS** — per-finding type, severity, centre coordinates and radius — while being
reliably available: the official MIAS host (`peipa.essex.ac.uk`) was unreachable during development
(DNS resolved, port 80 timed out). DMID additionally publishes **269 pixel-level ROI masks**, which
mini-MIAS does not, and which we used to validate the annotation geometry.

| Property | Value |
| --- | --- |
| Published images | 511 TIFF mammograms |
| Annotations | 647 findings over 510 referenced images |
| Image-level classes | **200 normal / 310 abnormal** |
| Severity | 130 images with malignant findings, 166 with benign |
| Views | CC and MLO, left and right, roughly evenly distributed |
| Resolution | High, variable (e.g. 3521×4784, 4752×6000), ~10.5 MB per image |

**Annotation schema.** Per finding: image id, view, background tissue (`F`/`G`/`D`), abnormality type
(`CALC`, `CIRC`, `SPIC`, `MISC`, `ARCH`, `ASYM`, `NORM`), class (`B`/`M`/`N`), centre X and Y, and
radius in pixels.

**Ethics and legality.** The dataset is published for research use and contains no patient
identifiers. It is used solely for this academic assignment. The system is a prototype, not a
medical device, and the application states so to the user.

### 4.2 Exploratory data analysis

Full analysis in `software-solution/ai/notebooks/01_eda.ipynb`. Findings that shaped the model:

1. **The classes are near-balanced** (200/310). No resampling or class weighting is needed, and
   accuracy stays interpretable alongside precision and recall.
2. **Lesion size varies by two orders of magnitude** (radius 20–2355 px, median 252). The model must
   be scale-tolerant, which motivates scale augmentation.
3. **Background tissue is heavily skewed** (`G` 548, `F` 78, `D` 19 findings). It is reported
   descriptively but is *not* used as a stratification variable — stratifying on a variable with one
   dominant level gains nothing and shrinks the usable pool.
4. **Coverage is complete.** All 510 referenced images are published, so no annotation is wasted.

#### Two properties verified rather than assumed

Both would have silently corrupted the labels if taken on trust:

- **Metadata/image reconciliation.** Checked explicitly instead of assuming the sheet and the image
  folder agree.
- **The Y coordinate origin.** mini-MIAS, whose column schema DMID reuses, measures **Y from the
  bottom**; image arrays are indexed from the top. Had DMID inherited that convention and we ignored
  it, every risk region would have been mirrored vertically — plausible-looking and consistently
  wrong. Comparing each annotation centre against the **centroid of the published ROI mask** for 14
  single-finding images favoured the top-left reading in **14 of 14 cases**, with mean error below 1%
  of image size. **Conclusion: DMID uses the standard top-left origin; no flip is applied.**

### 4.3 Preprocessing and the small-data sample

Stage 2 calls for a small dataset, and the full TIFF set is ~5 GB. `src/download.py` therefore takes
a **seeded stratified sample of 180 images (90 per class)** and stores each as a 512×512 8-bit PNG
(~9 MB in total, small enough to commit alongside the code).

Two decisions worth recording:

- **Percentile windowing.** Mammograms use a high bit depth with most of the dynamic range unused, so
  intensities are rescaled on the 1st/99th percentiles before reduction to 8 bits. A plain cast
  washes the tissue out.
- **Normalise geometry before resizing.** Coordinates are normalised against each image's *source*
  dimensions, which vary across the dataset. In this order the geometry survives the resize, and it
  matches the `[0,1]` convention the backend API already uses for risk areas.

### 4.4 The algorithm and why it was chosen

**ViT-Base/16 pretrained on ImageNet-21k, fine-tuned with most of the backbone frozen.**

Motivation:

1. **The brief asks for Transformer or GNN architectures.** We take the Transformer branch.
2. **The dataset is tiny.** 126 training images cannot support training any deep network from
   scratch. ViT's own authors show the architecture needs large-scale pretraining to be competitive,
   so transfer learning is not merely convenient here, it is the condition under which ViT works at
   all.
3. **Self-attention suits the signal.** Attention relates distant patches directly, which fits
   findings defined partly by asymmetry and architectural distortion rather than local texture alone.
4. **It is what the comparable literature uses.** MammoViT and Gutierrez-Cardenas apply this recipe
   to mammography, so our stage 3 numbers will be comparable to published ones.

**Freezing strategy.** Fine-tuning 85.8M parameters on 126 images would overfit immediately. We
freeze the patch embedding and the lower encoder blocks and train only the **top 2 of 12 encoder
blocks, the final layer norm and the new classification head** — **14,178,818 of 85,800,194
parameters (16.5%)**. This is the standard small-data recipe and keeps training tractable on CPU.

**Augmentation**, each transform justified by the imaging domain rather than taken by default:

| Transform | Justification |
| --- | --- |
| `RandomResizedCrop(224, scale=0.8–1.0)` | Lesion radius spans 20–2355 px, so scale tolerance is required |
| `RandomHorizontalFlip()` | Left and right breasts are already mirror images in this dataset, so a flipped mammogram remains plausible |
| `RandomRotation(10)` | Views are acquired at standardised angles; only small rotations are anatomically realistic |

Validation and test apply a deterministic resize only, so reported metrics measure the model rather
than the augmentation draw.

### 4.5 Experimental methodology

**Split.** 70/15/15 train/validation/test, stratified **per class**. Stratification is not a
formality at this size: a global random split of 180 images can easily leave one class badly
under-represented in a 26-image test set, making the test metrics mostly noise. The split is seeded
and reproducible, and is asserted to be leak-free.

| Split | Images |
| --- | --- |
| Train | 126 (63 normal / 63 abnormal) |
| Validation | 28 (14 / 14) |
| Test | 26 (13 / 13) |

**Hyperparameters.**

| Hyperparameter | Value | Rationale |
| --- | --- | --- |
| Optimiser | AdamW, weight decay 0.01 | Standard for transformers; decay adds wanted regularisation |
| Learning rate | 3e-5, cosine annealed | Low, because pretrained weights are being adapted, not learned |
| Batch size | 8 | Keeps ~16 gradient steps per epoch on 126 images |
| Epochs | 40 | Training loss plateaus near 0.22 by ~epoch 30; the cosine schedule stretched over 40 epochs keeps the learning rate usefully high for longer |
| Loss | Cross-entropy, unweighted | Classes are balanced |
| Model selection | Best validation **ROC-AUC** | Threshold-free, hence stabler on 28 validation images |
| Seed | 42 | Fixed for split, initialisation and augmentation |

**Metrics.** Accuracy, precision, recall, F1 (abnormal as the positive class) and ROC-AUC, plus the
confusion matrix. Recall is read first, for the asymmetry-of-cost reason given in §2.2.

**Reproducibility.** The seed fixes the sample, the split, the model initialisation and the
augmentation stream. Re-running the training notebook in a fresh kernel reproduced every reported
metric to four decimal places and the identical confusion matrix, so the numbers in §4.6 are a
property of the pipeline rather than of one lucky run.

### 4.6 Results

Measured on the held-out test split, using the checkpoint with the best validation ROC-AUC
(epoch 13 of 40, validation AUC 0.837).

| Metric | Test value |
| --- | --- |
| Accuracy | **0.731** |
| Precision | 0.688 |
| **Recall** | **0.846** |
| F1 | 0.759 |
| ROC-AUC | 0.787 |

**Confusion matrix** (rows = true class):

| | predicted normal | predicted abnormal |
| --- | --- | --- |
| **true normal** | 8 | 5 |
| **true abnormal** | **2** | **11** |

The model catches **11 of 13** abnormal cases and misses 2. The dominant error is the opposite one:
**5 of 13 normal images are wrongly flagged**, which is why precision (0.688) trails recall (0.846).
For a screening-support tool this is the preferable direction to err — a flagged normal costs a
second look, a missed cancer does not get one — but it is a real limitation, not a design choice we
can claim credit for.

#### Effect of the training schedule

Training was first run for 15 epochs, at which point the training loss was still falling — the model
was **underfitting, not overfitting**. Extending the schedule to 40 epochs (which also stretches the
cosine learning-rate decay) improved every threshold-dependent metric:

| Metric | 15 epochs | 40 epochs | Δ |
| --- | --- | --- | --- |
| Accuracy | 0.654 | 0.731 | +0.077 |
| Precision | 0.611 | 0.688 | +0.076 |
| Recall | 0.846 | 0.846 | ±0.000 |
| F1 | 0.710 | 0.759 | +0.049 |
| ROC-AUC | 0.680 | 0.787 | +0.107 |

The gain came entirely from better separation of the *normal* class (true negatives rose from 6 to
8); recall was unchanged. Training loss converged from 0.70 to ~0.22 and plateaued by epoch 30, while
validation AUC peaked at epoch 13 and then drifted down — so the useful training window is roughly
the first 15 epochs of a 40-epoch schedule, and best-checkpoint selection on validation AUC is what
captures it. Simply training longer is not the lesson; the learning-rate schedule is.

#### ResNet-50 comparison

To compare the same Stage 2 task with a convolutional architecture, a separate ResNet-50 trainer
uses the same 180-image sample, seed, stratified 126/28/26 split, augmentations, batch size (8),
learning rate (3e-5), 15-epoch schedule and validation-AUC checkpoint selection. It starts from
ImageNet-pretrained torchvision weights, replaces the final layer with a two-class head, and
fine-tunes the final residual stage and head. Input normalization follows the ImageNet weights.
The selected checkpoint is epoch 13 (validation AUC 0.673).

| Metric | ViT-B/16, 15 epochs | ResNet-50, 15 epochs |
| --- | ---: | ---: |
| Accuracy | 0.654 | 0.615 |
| Precision | 0.611 | **0.800** |
| **Recall** | **0.846** | 0.308 |
| F1 | **0.710** | 0.444 |
| ROC-AUC | 0.680 | **0.746** |

**ResNet-50 confusion matrix** (rows = true class):

| | predicted normal | predicted abnormal |
| --- | ---: | ---: |
| **true normal** | 12 | 1 |
| **true abnormal** | **9** | 4 |

At the default 0.5 decision threshold, ResNet-50 identifies 4 of 13 abnormal images and misses 9;
it flags only 1 of 13 normal images. This gives it higher precision than ViT, but substantially
lower recall and F1 on this held-out set. Its higher ROC-AUC suggests the scores rank examples more
usefully across thresholds, but the chosen threshold yields too few positive predictions for a
screening task where missed findings are costly. Threshold selection should be tuned on validation
data only and re-evaluated with cross-validation; these 26 test cases are too few to establish that
one architecture is generally better. Training curves, confusion matrix and image-level error
inspection are in `software-solution/ai/notebooks/03_resnet50_evaluation.ipynb`; the raw metrics are
in `software-solution/ai/artifacts/metrics_resnet50.json`.

Learning curves, confusion matrix and per-image error analysis are produced in
`software-solution/ai/notebooks/02_training.ipynb`.

### 4.7 Limitations

Stated plainly, because at this sample size overclaiming would be the easiest mistake to make:

- **The test set is 26 images.** One image is worth ~3.8 percentage points of accuracy, so the
  confidence interval around every number is wide. These results establish feasibility; they are
  **not** a performance claim, and no comparison with published SOTA is meaningful yet.
- **Single split, single seed.** Stratified k-fold cross-validation would give a far more honest
  estimate and is the first thing to change at stage 3.
- **Classification only.** The model predicts *whether*, not *where*; the application still draws a
  mocked centred region.
- **Binary labels discard information.** Benign and malignant are collapsed because the subclasses
  are too small here to separate.
- **One dataset, one population.** DMID alone cannot establish generalisation.

#### The resolution ceiling — the most actionable limitation

Beyond sample size, there is a concrete architectural mismatch we were able to quantify. ViT-Base/16
divides its 224x224 input into 16x16 patches. Measuring the annotated lesions in our sample after
downsampling:

| At 224x224 input | Value |
| --- | --- |
| Median lesion radius | 9.8 px |
| Findings with radius < 8 px (smaller than one patch) | **38%** |
| Findings with radius < 3 px | 8% |

For over a third of the positive cases, the **entire lesion fits inside a single 16x16 token**, and
calcification findings (`CALC`, 27 of 117 annotated findings in the sample) are the worst affected.
Whole-image downsampling to 224 px therefore destroys much of the evidence the model would need,
which plausibly explains the performance ceiling better than dataset size alone does. This is also
what the comparable literature works around: MammoViT combines a ResNet50 feature extractor with the
transformer rather than feeding whole low-resolution images to it.

**Implication for stage 4:** the highest-value improvement is not more data or more epochs but
**higher effective resolution** — tiling each mammogram into patches at native resolution and
classifying or aggregating over them, and/or a backbone with a finer patch size.

---

## 5. Application architecture

```
┌─────────────────────────────────────┐  POST /api/v1/analyze  ┌─────────────────────────────────────┐
│ Frontend                            │ ──── multipart images ▶│ Backend                             │
│ software-solution/frontend          │                        │ software-solution/backend           │
│ SvelteKit 3 · Svelte 5 · Tailwind 4 │                        │ Python 3.14 · FastAPI               │
│ drag & drop · red risk overlay      │ ◀─── JSON results ──── │ model inference                     │
└─────────────────────────────────────┘                        └─────────────────────────────────────┘
          localhost:5173                                                 localhost:8000
                                                                                 ▲
                                                                                 │ loads trained model
                                                                    ┌────────────┴────────────┐
                                                                    │ software-solution/ai    │
                                                                    │ PyTorch · ViT           │
                                                                    │ EDA + training notebooks│
                                                                    └─────────────────────────┘
```

**API contract.** `POST /api/v1/analyze` takes multipart form field `files` (1..n PNG/JPEG) and
returns:

```json
{
  "model_version": "mock-0.1",
  "results": [
    {
      "filename": "left_cc.png",
      "has_cancer": true,
      "confidence": 0.99,
      "risk_areas": [{ "x": 0.4, "y": 0.4, "width": 0.2, "height": 0.2 }]
    }
  ]
}
```

Risk-area coordinates are normalised to `[0,1]` relative to image size — the same convention the
annotation pipeline produces, which is what will make stage 5 integration a substitution rather than
a rewrite. `GET /api/v1/health` returns `{"status": "ok"}`. Non-PNG/JPEG uploads return HTTP 415.

---

## 6. Conclusions and next steps

Stage 1 delivers the complete application flow with a hard-coded prediction, as the course staging
requires. Stage 2 delivers a real learned model: a pretrained ViT fine-tuned on 180 real mammograms,
with a verified data pipeline, a reproducible stratified split, and an evaluation that reports the
metrics appropriate to a screening task rather than accuracy alone. It reaches **73.1% accuracy and
0.846 recall** on a held-out test split, against a 50% chance baseline on this balanced task — a
modest but genuine result, and one we can explain rather than merely report (§4.7).

The most valuable outcome beyond the metrics is that **the annotation geometry has been verified
against pixel-level masks and is expressed in the same normalised coordinate system the application's
risk overlay already consumes.** Localisation is therefore an extension, not a redesign.

**Stage 3.** Retrain on the full dataset rather than the 180-image sample; adopt stratified k-fold
cross-validation (as Chowa et al. and MammoViT both do); extend to the benign/malignant
distinction; and compare against the figures collected in §3.1 — bearing in mind the caution
recorded there about their reporting protocols.

**Stage 4.** Two improvements, in priority order. First, **raise the effective resolution** — tile
each mammogram at native resolution instead of downsampling the whole image to 224 px, since 38% of
our annotated lesions are currently smaller than a single ViT patch (§4.7). This is the change most
likely to move the metrics. Second, **explainability** (Grad-CAM or attention rollout) to turn the
classifier into a localiser, which both satisfies the explainability criterion and makes the red
overlay in the application meaningful.

**Stage 5.** Replace `mock_model.predict()` with the trained model behind the existing API contract.

---

## 7. Bibliography

1. Dosovitskiy, A. et al. (2020). *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.* arXiv:2010.11929.
2. Touvron, H., Cord, M., Douze, M., Massa, F., Sablayrolles, A., & Jégou, H. (2020). *Training data-efficient image transformers & distillation through attention.* arXiv:2012.12877.
3. Chen, C. F. R., Fan, Q., & Panda, R. (2021). *CrossViT: Cross-Attention Multi-Scale Vision Transformer for Image Classification.* ICCV 2021, 357–366.
4. Al Mansour, A. G., Alshomrani, F., Alfahaid, A., & Almutairi, A. T. (2025). *MammoViT: A Custom Vision Transformer Architecture for Accurate BIRADS Classification in Mammogram Analysis.* Diagnostics, 15(3), 285. DOI 10.3390/diagnostics15030285.
5. Gutierrez-Cardenas, J. (2024). *Breast Cancer Classification Through Transfer Learning with Vision Transformer, PCA, and Machine Learning Models.* International Journal of Advanced Computer Science and Applications, 15(4).
6. Chowa, S. S., Azam, S., Montaha, S., Payel, I. J., Bhuiyan, M. R. I., Hasan, M. Z., & Jonkman, M. (2023). *Graph neural network-based breast cancer diagnosis using ultrasound images with optimized graph construction integrating the medically significant features.* Journal of Cancer Research and Clinical Oncology, 149(20), 18039–18064. DOI 10.1007/s00432-023-05464-w.
7. Agyekum, E. A. et al. (2025). *A comparative analysis of three graph neural network models for predicting axillary lymph node metastasis in early-stage breast cancer.* Scientific Reports, 15(1), 13918.
8. DMID — Digital Mammography Dataset for Breast Cancer Diagnosis. HuggingFace: `MyTwinLab/DMID_Breast_Cancer_Mammography_Dataset`.
