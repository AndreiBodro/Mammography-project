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
and is not yet predicted (see §7).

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
> why our stage-2 figures are not a basis for a SOTA comparison: a 26-image test set is a
> feasibility check. **The comparison the project can make is for the stage-3 task**, against
> entry 7, which predicts the same outcome from the same kind of label; it is made in §3.1 and
> §5.6 and it is the one a reader should hold this work to.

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

**7. Agyekum et al. (2025), *A comparative analysis of three graph neural network models for predicting axillary lymph node metastasis in early-stage breast cancer*, Scientific Reports 15(1), 13918, DOI 10.1038/s41598-025-97257-z**

**This is the closest published work to the task this project actually took on**, and it is the
one entry here whose outcome variable is ours. It was listed as an optional extra in an earlier
draft of this section, written before the stage-3 pivot made it the primary comparison.

*Task:* predict **axillary lymph node metastasis** in early-stage breast cancer, with the label
taken from **sentinel lymph node biopsy or axillary lymph node dissection**. That is our label,
determined the same way.
*Data:* a secondary analysis of the publicly released Zheng et al. (2020) cohort from Sun Yat-sen
University Cancer Center. 1342 women were screened and **584 with malignant lesions** entered the
analysis, one lesion each; **247 node-positive against 337 negative, a prevalence of 42.3%**.
Randomly split 80/20 into **466 training and 118 test** patients, with metastatic rates of 42.3%
and 42.4%.
*Input:* **not images.** Univariate selection reduced the variables to **ten**: tumour size,
tumour location, and eight coded **axillary ultrasound findings** describing the nodes themselves,
such as a long-to-short axis ratio below 2, diffuse cortical thickening above 3 mm, a focal
cortical bulge, effacement of the fatty hilum, a rounded hypoechoic node, and non-hilar cortical
blood flow on colour Doppler.
*Models:* a graph convolutional network, a graph attention network and a graph isomorphism
network, over graphs built from those ten variables.
*Reported, on the held-out test cohort:* **GCN AUC 0.77 (95% CI 0.69 to 0.84)**, GAT 0.70 (0.62 to
0.77), GIN 0.64 (0.54 to 0.72).
*Technologies:* PyTorch Geometric is the standard stack for this family. *Code:* not provided;
the underlying data is public.

**What the comparison with our §5 result is, and what it is not.** Our fused pipeline reaches
ROC-AUC **0.829** with a patient-level bootstrap interval of [0.744, 0.899], against their best
model's 0.77 [0.69, 0.84]. The intervals overlap heavily, so the honest statement is that **the
two results are not distinguishable**, and anyone reading our higher point estimate as a win
should note that their cohort is five times ours and their interval is narrower.

Three differences matter more than the AUCs:

- **They read the nodes; we are forbidden from doing so.** Eight of their ten inputs are
  sonographic descriptions of the axillary lymph nodes, which is the finding being predicted
  observed directly by a different modality. Our §5.4 deletes every sentence that mentions the
  nodes from the report before the text branch sees it, precisely to avoid that. Reaching a
  comparable AUC without nodal observations is the more interesting half of our result, and it is
  the comparison this report should make rather than the raw numbers.
- **One random split against 5 x 5 repeated grouped cross-validation.** Their 0.77 comes from a
  single held-out 118-patient split. Our figure is a mean over 25 evaluations, which is a more
  conservative estimator; on a single favourable split this project has seen the same pipeline
  move by more than the difference between 0.77 and 0.829.
- **Tabular graphs, not image graphs.** Their nodes are built from ten coded variables, so the
  network never touches a pixel. This is worth knowing before adopting the brief's GNN suggestion:
  the published GNN result on our exact task is a model over a spreadsheet, which is much closer
  to our refused `tabular_baseline` and `pathology_baseline` arms (§5.7) than to anything over
  mammograms.

> **A caution worth recording.** As printed, Chowa et al.'s figures are mutually inconsistent:
> precision and recall of exactly 100% would imply an F1 of 100% and perfect accuracy, yet accuracy
> is 99.48% and F1 is 99.28%. The numbers are therefore rounded, per-class, or averaged in some
> unstated way. More generally, several of the medical papers above report 97 to 99% on datasets of
> a few hundred to a few thousand images, which is high enough to warrant checking how the splits
> were constructed before treating them as targets. We note this not to dismiss the results but
> because stage 3 requires us to compare against them, and a comparison against an unclear protocol
> is not a comparison. Agyekum et al. is the exception in this section: its protocol is stated, its
> cohort is described, and it reports confidence intervals, which is why it is the one used as the
> comparison in §5.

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
and reproducible, and is leak-free **at image level** — no image appears in two splits.

> **Correction.** An earlier draft of this section claimed the split "is asserted to be leak-free"
> without that qualifier, which overstated it. The split keys on `image_id` and stratifies by class;
> it does **not** group by patient, because DMID publishes no patient identifier. Recovering patient
> identity from the image numbering (165 inferred groups over 510 images, validated against breast
> density, which is constant within 82.6% of multi-image groups against 57.1% expected at random)
> shows that **13 of the 26 test images (50%)** share an inferred patient with the training set, and
> 15 of 28 validation images do. The stage-2 test figures below are therefore **optimistic** and
> should be read as an upper bound rather than a clean held-out estimate. See
> `documentation/stage3-plan.md` for the full derivation. The stage-3 adenopathy pipeline does not
> inherit this defect: it uses `StratifiedGroupKFold` grouped on a namespaced patient id throughout.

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

## 5. A second task: axillary adenopathy (stage 3)

Stage 3 does not extend the stage-2 classifier. It asks a different and clinically later question on
a different dataset, for a reason given in §5.1, and it fixes the methodological defect that §4.5
admits to.

### 5.1 The question and why it changed

Stage 2 asks *is there a finding in this mammogram*. That question is already answered in the clinic
by the time it matters most: once a tumour has been found, the decision that follows is whether the
cancer has reached the **axillary lymph nodes**, because that is what separates a breast-conserving
plan from axillary surgery and changes the staging. Our task is therefore:

> Given a mammogram of a breast with a **known** tumour, plus the radiologist's Romanian-language
> report, predict whether that breast's **axilla** shows adenopathy.

Three consequences follow, and each is a design constraint rather than a preference:

- **The unit of prediction is the breast, not the image or the patient.** The axilla is
  ipsilateral, so a patient contributes two independent labels; 28 of our 114 breasts have two
  mammographic views, which must be pooled rather than counted twice (§5.3).
- **The cohort is malignant breasts only.** The question does not arise otherwise, and including
  benign and normal breasts makes "has a tumour at all" an easy shortcut to the answer.
- **Binary, no segmentation.** We predict whether, not where. The mammogram frequently does not
  even contain the axilla, which is the honest reason to expect a modest ceiling (§5.8).

### 5.2 Dataset and cohort

The **RDBMC** collection (Kaggle, CC BY 4.0, "dense" breast composition) — Romanian mammograms with
paired free-text reports, which is what makes the two-branch comparison below possible at all. Of
448 breasts, the cohort selection leaves **114 breasts from 110 patients, 43 positive (37.7%)**,
excluding **329 not malignant** and **5 whose adenopathy was not assessed**. 494 2D mammograms back
those breasts.

That last exclusion is a deliberate reading of the data, not a cleanup step: the dense
`Mass_Associated features` field is **empty for all 197 breasts that have no mass**, which means
*not assessed* rather than *no adenopathy*. Treating blank as negative would have inflated both the
sample and the apparent performance.

**The adipose (RABMC) collection is deliberately excluded from every figure below.** Report text
identifies which collection it came from at ROC-AUC **1.000**, and the two collections differ
sharply in prevalence, so any pooled figure contains a shortcut of exactly that size. Its licence is
additionally recorded as "Unknown", so nothing derived from it is redistributable here.

### 5.3 Methodology

**Splits.** 5 × 5 repeated **`StratifiedGroupKFold`**, grouped on a namespaced patient id —
25 evaluations per configuration. This is the fix for the defect §4.5 corrects: grouping is on the
patient, so no patient's two breasts can straddle the train/test boundary. The namespacing matters
because both collections number patients from `0001` and 203 of the 4-digit ids appear in both
while being different people.

**Pooling.** Models train **per image** and are scored **per breast**, by mean-pooling the two views'
probabilities. Scoring per image would let the 28 two-view breasts count twice and would silently
change the prevalence the metrics are read against.

**Primary metric: PR-AUC, not accuracy.** At 37.7% prevalence a constant predictor is already
competitive on accuracy and F1, so those numbers cannot distinguish a working model from a
degenerate one. Every table below leads with PR-AUC and ROC-AUC, both threshold-free.

**A calibrated null.** Rather than assume 0.5 is chance, the whole harness was run over 20 label
shuffles: **0.513 ± 0.087** per fold. Every claim below is made against that, which is what made the
failure in §5.5 visible.

### 5.4 The text branch

TF-IDF over the Romanian report text, with a logistic regression and a random forest.

| Model | ROC-AUC | PR-AUC | Accuracy | Recall |
| --- | --- | --- | --- | --- |
| **TF-IDF + logistic regression** | **0.801 ± 0.085** | **0.693 ± 0.113** | 0.743 | 0.729 |
| TF-IDF + random forest | 0.786 ± 0.096 | 0.637 ± 0.130 | 0.709 | 0.730 |

**These figures are after removing the answer from the input.** A radiology report routinely states
the nodal finding in words, so any sentence mentioning the nodes is scrubbed before vectorising —
replaced by an empty marker, so that neither a redaction token nor the *number* of removed sentences
can be learned. The cost of that honesty is measurable, and it is the direction that confirms the
leak was real:

| TF-IDF + logreg | ROC-AUC | PR-AUC | Recall |
| --- | --- | --- | --- |
| Nodal sentences scrubbed (**reported**) | 0.801 | **0.693** | 0.729 |
| Unscrubbed (**not** reported) | 0.797 | 0.735 | 0.548 |

Scrubbing costs **0.042 PR-AUC** while leaving ROC-AUC essentially unchanged — the removed sentences
were contributing precision on the positives specifically, which is what a direct statement of the
label looks like. We quote the scrubbed row.

#### Tuning this branch does not improve it, and measuring that was worth more than tuning

Six settings were chosen once and never searched: `sublinear_tf`, `min_df`, `max_df`, the n-gram
range, the stop-word list and `C`. Since this is the *stronger* branch, it was the obvious place to
look for a better headline. Searching it on the 25 folds we report would be the selection problem
§5.8 admits, so the search was run two ways, and the distance between them turned out to be the
useful result.

**Nested** is the honest estimate: inside each outer training split a patient-grouped inner
cross-validation picks from 288 configurations, the winner is refit on the whole training split, and
it is applied to the untouched test fold. **Flat** scores every configuration directly on the 25
outer folds and keeps the best, which is what tuning on the reported folds produces.

| Text branch, 25 folds | PR-AUC |
| --- | --- |
| Baseline, hand-chosen and never searched (**adopted**) | **0.6925** |
| Nested, honest | 0.6846 |
| Flat best of 288, optimistic | 0.7075 |

**Tuning does not help.** The nested estimate is 0.008 *below* the baseline, better on 8 of 25 folds,
p = 0.26 — indistinguishable from the settings it was meant to improve, and if anything slightly
worse. Fusing it in makes the project's central result weaker rather than stronger: `mean` falls from
0.768 to 0.744 and the gain over text alone from +0.076 (23/25 folds) to +0.059 (19/25). The adopted
settings stay.

Two things explain the failure, and both are about cohort size rather than the grid. **The inner
selection cannot identify a winner:** across 25 folds it chose **18 distinct configurations**, the
most frequent only 4 times. With ~91 training breasts, the inner estimate is noisier than the
differences it is being asked to rank, so it is choosing close to arbitrarily. And **the ceiling is
low anyway:** even the optimistic best of 288 is only +0.015 above settings that were never searched,
so the original choices were already near the best the grid contains. (They were also not arbitrary.
A reconstruction of this pipeline that omitted `sublinear_tf`, the Romanian stop-word list and Unicode
accent stripping scored 0.658, so those three are worth 0.035 PR-AUC between them.)

**The by-product is the more valuable number.** Flat best minus nested is **+0.023 PR-AUC**, which is
what one round of selection on these folds buys you for free. It is an upper bound for a large grid
rather than a per-choice figure, but it is the first direct measurement of a bias §5.8 could
previously only argue about — and it is the same size as the 0.021 difference §5.6 declined to claim
between the adopted pipeline and the calibrated one. A difference that small is the size of the
artefact a single tuning pass introduces, which is the strongest argument available for having left
the headline alone. Reproduce with `python -m src.text_tuning`.

### 5.5 The image branch, and a bug that looked like a result

All three backbones are used as **linear probes**: ImageNet weights frozen, a fresh linear head on
the pooled features (`--trainable-blocks 0`). With 114 training images per fold this is the only
defensible setting — and it must stay fixed across backbones, because unfreezing even one block
unfreezes **63.7%** of ResNet-50 against **1.6%** of EfficientNetV2-S, which is not a like-for-like
architecture comparison.

#### The failure, and what it cost to diagnose

The first runs of this branch scored **below chance**, and the project's standing explanation was
undertraining — a short smoke run had given 0.433 on roughly 14 gradient steps. That explanation was
wrong, and the way it was wrong is the most transferable thing in this report.

Running the full 5 × 5 harness at 30 and 60 epochs did not rescue the number; it confirmed the
problem. Against the calibrated null of 0.513 ± 0.087, **10 of 10** repeat-level evaluations came in
under 0.5 (range 0.406–0.494, p ≈ 0.001). A model that is merely undertrained scores *at* chance.
Scoring reliably *below* chance means the training signal is being actively inverted, which is a bug,
not a sample size.

The cause: **`requires_grad = False` does not freeze a BatchNorm layer.** A BatchNorm layer's
`running_mean` and `running_var` are *buffers*, not parameters, so the standard freezing idiom leaves
them untouched — and under `model.train()` they keep updating. ResNet-50's **53** `BatchNorm2d`
layers were therefore re-estimating themselves from 16-image mammogram batches (five epochs alone
moved `running_mean` by a median of **5.7%**), so the head trained against batch statistics and was
then evaluated, under `model.eval()`, against drifted running ones.

What isolated it was a control that should exist in any such pipeline: a logistic regression fitted
by scikit-learn on the *same* frozen features is mathematically the same model as a linear head
trained by gradient descent, so the two cannot legitimately disagree. The sklearn route scored
**0.630 ± 0.090** on identical folds. A gap of 0.2 ROC-AUC between two routes to one model is never
a finding; it localises the defect to the training loop. That control is now a committed module,
`src/feature_probe.py`, to be re-run after any change to the loop, the preprocessing or the
transforms.

| ResNet-50 linear probe, 60 epochs, 5 × 5 folds | ROC-AUC | PR-AUC |
| --- | --- | --- |
| Frozen trunk, BatchNorm still updating (**bug**) | 0.458 ± 0.108 | 0.426 |
| Genuinely frozen (`set_train_mode`) | **0.598 ± 0.116** | **0.555** |
| scikit-learn probe on the same frozen features (control) | 0.630 ± 0.090 | 0.597 |
| Calibrated null (20 label shuffles) | 0.513 ± 0.087 | — |

Two notes on severity. First, the bug is **architecture-dependent**: ResNet-50 and EfficientNetV2-S
use BatchNorm and were affected, ConvNeXt-Tiny uses LayerNorm, holds no running statistics, and was
not. Had it survived into the comparison below, it would have depressed two of three backbones and
read as a credible architecture finding. Second, the project had a careful reflex for results that
looked **too good** — the whole of §5.2 and §5.4 is leakage control — and no matching reflex for a
result that looked implausibly **bad**. A below-chance number is just as strong evidence of a
pipeline defect as a suspiciously high one.

#### How long to train

With the trunk genuinely frozen the head is 4,098 parameters against ~114 training images, so the
risk inverts from undertraining to overfitting, and the epoch count was re-measured from scratch.
Because the three runs share identical folds, they can be compared **paired**, which matters here:

| ResNet-50, 5 × 5 folds | ROC-AUC | PR-AUC | Folds below 0.5 |
| --- | --- | --- | --- |
| 15 epochs | 0.580 ± 0.127 | 0.535 ± 0.111 | 7 / 25 |
| **30 epochs** (adopted) | 0.593 ± 0.116 | 0.552 ± 0.117 | 4 / 25 |
| 60 epochs | 0.598 ± 0.116 | 0.555 ± 0.119 | 5 / 25 |

The means alone would not justify a choice — the 0.018 ROC-AUC spread across all three is about a
fifth of the fold-to-fold standard deviation. The paired test is what decides it: 15 → 30 is a real
if small PR-AUC gain (+0.017, better on 18 of 25 folds, Wilcoxon p = 0.012), while 30 → 60 is
indistinguishable from zero (+0.003, p = 0.40) for double the compute. **30 epochs** is adopted, and
no overfitting is visible beyond it.

#### Headline comparison

Three ImageNet backbones, identical protocol, identical folds, 30 epochs, head only. The right-hand
column is the comparison that matters — each backbone against the calibrated null of 0.513, paired
per fold:

| Linear probe at 384 px, 5 × 5 folds | ROC-AUC | PR-AUC | Folds above null | p vs null |
| --- | --- | --- | --- | --- |
| **ResNet-50** (adopted) | **0.593 ± 0.116** | 0.552 ± 0.117 | 19 / 25 | **0.004** |
| ConvNeXt-Tiny | 0.571 ± 0.137 | **0.553 ± 0.127** | 18 / 25 | 0.025 |
| EfficientNetV2-S | 0.559 ± 0.105 | 0.517 ± 0.111 | 18 / 25 | 0.055 |

**The architectures are not distinguishable from one another.** Every pairwise paired test is
non-significant (p = 0.24 to 0.98) except EfficientNetV2-S against ResNet-50 on PR-AUC, which is
marginal at p = 0.042. The ConvNeXt–ResNet PR-AUC difference in the table is **0.0013**, which no
protocol at this sample size can resolve.

What the table does establish is weaker and more useful: **the image branch carries real but modest
signal.** ResNet-50 clears the null convincingly (p = 0.004), ConvNeXt-Tiny clears it, and
EfficientNetV2-S does not reach significance. ResNet-50 is adopted as the image branch on that
criterion — significance against the null, which is a property of the branch alone and so cannot
bias the fusion comparison in §5.6. Choosing instead on the 0.0013 PR-AUC margin would be fitting
noise.

For context, the scikit-learn control on the same frozen ResNet-50 features reaches 0.630, slightly
above the trained head's 0.593. A linear head optimised by SGD on 114 images does not quite recover
what a closed-form regulariser extracts from the same representation, which is an argument for the
probe as the serious baseline rather than a defect in either.

As a reproducibility check, ResNet-50's 25 fold scores here are **bit-identical** to the 30-epoch
run in the epoch sweep above (maximum per-fold difference 0.0), confirming that the seeding fixes
folds, initialisation and augmentation together.

All three backbones were compared at 384 px, the resolution the preprocessing cache was built for.
The next subsection raises it, and the figures quoted for the adopted image branch from here on —
including in §5.6 — are the 768 px ones.



#### Resolution is what the image branch was short of

Every figure above uses a 384 px input. Raising it to 768 px, everything else held, is the largest
single improvement found at this stage:

| ResNet-50 linear probe, 30 epochs, 5 × 5 folds | ROC-AUC | PR-AUC | Folds above null |
| --- | --- | --- | --- |
| 384 px | 0.593 ± 0.116 | 0.552 ± 0.117 | 19 / 25 |
| **768 px** (adopted) | **0.645 ± 0.109** | **0.605 ± 0.119** | **21 / 25** |

Paired over the 25 shared folds the gain is **+0.052 ROC-AUC and +0.053 PR-AUC**, better on 18 of
25 folds (p = 0.012 and p = 0.007), and it moves the branch from clearing the null at p = 0.004 to
clearing it at p = 0.0001.

**One confound had to be removed before that could be claimed.** 768 px is four times the
activations, which did not fit in the 8 GB GPU at the original batch size, so the 768 px run used
batch 8 against the 384 px run's batch 16 — resolution and batch size moved together, and a smaller
batch means more gradient steps and noisier updates, which can act as regularisation on 114 training
images. Re-running 384 px at batch 8 separates them:

| Change, with the other held fixed | Δ ROC-AUC | Δ PR-AUC | p |
| --- | --- | --- | --- |
| Batch 16 → 8, at 384 px | −0.008 | −0.002 | 0.28 / 0.40 |
| **384 px → 768 px, at batch 8** | **+0.059** | **+0.055** | **0.006 / 0.010** |

The batch size contributes nothing — slightly negative, and far from significance. **The whole gain
is resolution**, and the batch change had been marginally *masking* it.

This is the same conclusion §4.7 reached for stage 2 by a different route and on a different
architecture: there, 38% of annotated lesions were smaller than a single ViT patch at 224 px. Two
tasks, two backbones, two kinds of evidence, one answer — up to 768 px, whole-image downsampling,
not model capacity or dataset size, is this project's binding constraint.

#### The curve turns over at 1536 px

That qualifier is there because the next step was run and it went the other way. 1536 px needs
batch 4 to fit in 8 GB, so by the rule just established it was paired with a 768 px batch-4 control.

| ResNet-50 linear probe, 30 epochs, 5 × 5 folds | ROC-AUC | PR-AUC | Recall | GPU time |
| --- | --- | --- | --- | --- |
| 384 px, batch 16 | 0.593 ± 0.116 | 0.552 ± 0.117 | 0.429 | 23 min |
| **768 px, batch 8** (adopted) | **0.645 ± 0.109** | **0.605 ± 0.119** | 0.387 | 45 min |
| 768 px, batch 4 (control) | 0.648 ± 0.108 | 0.607 ± 0.115 | 0.303 | 44 min |
| 1536 px, batch 4 | 0.575 ± 0.117 | 0.534 ± 0.126 | 0.125 | 2 h 42 min |

| Change, with the other held fixed | Δ ROC-AUC | Δ PR-AUC | Folds better | p |
| --- | --- | --- | --- | --- |
| Batch 8 → 4, at 768 px | +0.003 | +0.001 | 11/25, 12/25 | 0.88 / 0.72 |
| **768 px → 1536 px, at batch 4** | **−0.072** | **−0.073** | **2/25, 3/25** | **0.00004 / 0.0001** |

The batch size again does nothing, so the loss is all resolution. It is both larger and more
consistent than the gain it reverses: worse on 22 of 25 folds, against 768 px being better on 18 of
25. The branch is not merely weaker at 1536 px but close to degenerate — on PR-AUC it clears the
calibrated null on 13 of 25 folds (p = 0.46) against 768 px's 20 of 25 (p = 0.001), recall falls
monotonically with resolution (0.429 → 0.387 → 0.303 → 0.125), and accuracy at 1536 px (0.617) lands
just below what a constant "negative" predictor scores (0.623).

**A hypothesis, tested and rejected.** ResNet-50 downsamples by 32, so the final feature map is
12 × 12 at 384 px, 24 × 24 at 768 px and 48 × 48 at 1536 px — 144, 576 and 2304 positions — and the
model sees it only after global average pooling. The natural explanation was dilution: past some
size, averaging a locally-concentrated finding over more positions costs more than the extra detail
buys. That predicts max pooling, which keeps the strongest response per channel and so cannot
dilute, would not degrade the same way.

It does not survive the test. Extracting the spatial map once per resolution and reducing it three
ways in the same forward pass, so that every variant sees bit-identical features, and scoring each
with the frozen-feature probe of §5.5:

| Frozen ResNet-50 features, probe, 5 × 5 folds | 384 px | 768 px | 1536 px |
| --- | --- | --- | --- |
| Average pooling (2048-d) | 0.597 ± 0.102 | **0.670 ± 0.125** | 0.611 ± 0.102 |
| Max pooling (2048-d) | 0.613 ± 0.110 | 0.615 ± 0.121 | 0.551 ± 0.079 |
| Both concatenated (4096-d) | 0.605 ± 0.107 | 0.660 ± 0.130 | 0.591 ± 0.103 |

(PR-AUC. The probe's `C = 0.01` was fixed for 2048 features, so the concatenated row is secondary.)

Max pooling is **worse**, not better, at both of the resolutions that matter: −0.055 PR-AUC at
768 px (p = 0.005) and −0.059 at 1536 px (p = 0.0002), with only a marginal and non-significant edge
at 384 px (+0.016, p = 0.28). More decisively, the 768 → 1536 px loss survives inside every pooling
scheme: −0.059 with average pooling (p = 0.014), −0.064 with max (p = 0.004), −0.069 concatenated
(p = 0.003). **The degradation is in the representation, not in how it is pooled.** Whatever
ResNet-50's ImageNet features encode at 48 × 48, it is less useful for this task than what they
encode at 24 × 24, and no choice of reduction recovers it.

The standing result is therefore the measured one, now with its mechanism narrowed rather than
explained: **768 px is adopted and the resolution ladder stops there.** The fused figures in §5.6 are
unaffected, since the adopted image branch did not change.

The same experiment turned up something the pooling question had obscured, which §5.5's probe control
makes unavoidable: the probe reaches **0.670 PR-AUC at 768 px against the trained head's 0.605**, and
beats it at every resolution (0.597 against 0.552 at 384 px, 0.611 against 0.534 at 1536 px). Two
readings follow. The 1536 px collapse is *both* representational and optimisational — the
representation loses 0.059 and the trained head loses 0.073 — so the head is not merely inheriting a
worse input. And a closed-form regularised fit is a better estimator than SGD on a linear head at
every resolution we have tried, which §5.5 noted at 384 px and treated as a curiosity. §5.6 reports
what happens when the branch is swapped.

#### Where the branch looks, and whether it is the axilla

This closes the explainability criterion, and it was built to test §5.8's claim rather than to
produce pictures. That claim is that the branch partly infers nodal status from the *primary tumour*,
because a standard view often does not contain the axilla. Saliency can speak to it.

**Grad-CAM is exact here, not an approximation.** For a linear head on globally average-pooled
features, the gradient of a logit with respect to a feature-map cell is `W[c,k] / (H·W)`, constant
across positions, so Grad-CAM's channel weights reduce to the head's own weights and the method
collapses to the original CAM. The implementation backpropagates anyway and asserts agreement with
the closed form: maximum disagreement **1.1 × 10⁻⁶**. Weights are taken on the logit *difference*,
since with two logits only the difference moves the probability. Every map comes from a head fitted
without that image's fold, and the head scores ROC 0.664 / PR 0.564 on repeat 0 against the adopted
branch's 0.645 / 0.605 over all 25, so it is a fair stand-in.

After laterality standardisation the chest wall is always the left edge, so the axilla, when in
frame, is the upper-left corner. Measuring the share of CAM mass there:

| Share of CAM mass, upper-left quadrant | n | Quadrant | Upper-left ninth |
| --- | --- | --- | --- |
| A uniform map would give | | 0.250 | 0.111 |
| All images | 142 | 0.349 | 0.187 |
| **Positives** | 48 | **0.390** | 0.218 |
| **Negatives** | 94 | **0.327** | 0.170 |
| MLO views | 114 | 0.357 | 0.199 |
| CC views | 27 | 0.305 | 0.157 |

The branch does concentrate on that corner, well above uniform, and **positives significantly more
than negatives (Mann-Whitney p = 0.014)**. MLO views, where the axilla can appear, concentrate there
more than CC views, where it essentially cannot. Taken at face value this *complicates* §5.8: the
branch is not simply reading the primary tumour, and what separates its positives from its negatives
is partly attention to the region where nodes would be.

Three things stop that from being a strong claim, and they are why this subsection is hedged.

- **The map is not robust to the head.** A frozen-feature probe on identical features produces CAMs
  agreeing with the trained head's at a median Spearman of only **0.340**, and as low as −0.102 on
  some images. Two equally defensible linear readouts of the same representation disagree about where
  the evidence is, so "where the branch looks" is not a well-identified quantity at this sample size.
- **The region is a proxy, not a segmentation.** The upper-left quadrant contains the axilla when it
  is in frame, but it also contains upper chest-wall tissue. Nothing here localises a node.
- **Edge responses are visible.** Several maps put mass on the skin line and the nipple, which is a
  familiar CAM artefact rather than anatomy.

The per-example overlays are consistent with the aggregate: on the breast where the image branch
rescued a positive the text missed, mass sits upper-left (0.466); on the worst miss it sits on the
skin line instead (0.166, below uniform).

An independent version of the same test avoids saliency entirely. If nodal evidence comes from the
axilla, MLO views should outperform CC views. They do, ROC 0.646 against 0.509 — but on 27 CC
breasts holding 5 positives, which resolves nothing. The test is underpowered rather than negative,
and PR-AUC cannot be compared across those rows at all because the two subsets have different
prevalence (37.7% against 18.5%).

A small data note the project had not recorded: the 142 images are **114 MLO, 27 CC and one
tangential (TAN)** view, not two view types as assumed.

#### Does it look at the tumour? Two further measurements

The stage-4 presentation put the question the other way round. A clinician judges nodal risk from
the primary tumour and the written report, so a branch that only ever stared at the upper-left
corner would be reaching the right answer by the wrong route. Two measurements were added to test
that, and they are reported here because the first one changes how the table above should be read.

**A tissue control, which the quadrant numbers above lack.** An MLO view is not symmetric top to
bottom: the pectoral muscle and the bulk of the breast sit high in the frame and the tissue tapers
towards the inframammary fold. A saliency map that merely followed tissue would therefore already
concentrate upward, and the raw share would prove nothing. Computing the same upper-versus-lower
contrast on the thresholded tissue mask gives the baseline:

| MLO images | CAM upper share | Tissue upper share | Excess |
| ---------- | --------------- | ------------------ | ------ |
| all 114 | 0.678 | 0.540 | **+0.138** |
| positives (43) | 0.637 | 0.522 | +0.114 |
| negatives (71) | 0.703 | 0.551 | +0.152 |

The branch sits **+0.138 above the tissue it is looking at, on 99 of 114 MLO images, Wilcoxon
p = 3.2e-15**. The upward concentration is not an artefact of where the tissue is.

**It does not follow the annotated tumour.** RDBMC codes `Mass_Localization` per lesion. Only the
vertical component of a quadrant code projects into an oblique view, since inner and outer are not
separable in a single projection, so each breast is labelled upper or lower conservatively: upper
only if none of its lesions sits low. That gives 75 upper and 14 lower MLO images, with prevalence
flat across the two groups (38.7% against 42.9%), so the annotation is not a disguised label. Both
regions exclude the chest-wall third, so a map piled onto the axilla cannot drive the comparison.

| MLO images | n | CAM upper share |
| ---------- | - | --------------- |
| tumour coded upper | 75 | 0.686 |
| tumour coded lower | 14 | 0.655 |

Mann-Whitney **p = 0.51**. The two groups are indistinguishable, and they differ by 0.031 on a
scale where the branch's own deviation from tissue is 0.138. This test is underpowered: 14
lower-coded images can reveal a large effect and not a subtle one, so it is weak evidence rather
than a refutation. Taken with the two rows above, the reading is that the branch attends the upper
and chest-wall region of the frame, more than tissue explains, independently of where the tumour
actually is.

**Supplying the tumour directly does not help.** If the tumour is where the answer should be, the
coded description is the cheapest way to hand it over: BI-RADS, breast composition, mass shape,
margin and quadrant, plus age. All are mammographic descriptions recorded before any nodal
specimen existed, and `Mass_Associated features`, which is the label, is excluded at the loader.
One borderline case is recorded rather than hidden: a single cohort breast has its mass localised
to the `axilla`, and it is a negative.

| Branch | PR-AUC | vs text alone | Folds better | p |
| ------ | ------ | ------------- | ------------ | - |
| coded tumour description alone | 0.476 | | | |
| text + coded tumour | 0.576 | -0.117 | 7/25 | 0.0007 |
| text + image (adopted) | 0.768 | +0.076 | 23/25 | < 0.001 |
| text + image + coded tumour | 0.639 | -0.053 | 9/25 | 0.059 |

On its own the branch reaches ROC-AUC 0.551 against the calibrated null of 0.513, and adding it to
the adopted pipeline costs 0.117 PR-AUC. It is rejected. The useful part is what that implies: the
structured description of the tumour carries almost no nodal signal in this cohort, so whatever the
text branch is reading is not recoverable from the coded fields describing the same examination.
`python -m src.tabular_baseline --fusion` reproduces the table.

Overlays are written to a directory of the caller's choosing and are **not committed**, because they
are patient images; regenerate with `python -m src.gradcam --render <dir>`.

### 5.6 Does imaging add anything to text? (fusion)

This is the question the stage was built to answer. Both branches produce out-of-fold predictions on
the **same** 25 folds, so they can be combined and compared per fold, paired. Four combiners: `mean`
and `rank_mean` fit nothing at all, while `stack_lr` and `stack_lr_calibrated` fit a two-feature
logistic regression **inside each training fold**.

| Combiner (ResNet-50 at 768 px) | ROC-AUC | PR-AUC | Δ PR-AUC vs text | Folds better | p |
| --- | --- | --- | --- | --- | --- |
| Text only | 0.801 ± 0.085 | 0.693 ± 0.113 | — | — | — |
| Image only | 0.645 ± 0.109 | 0.605 ± 0.119 | −0.087 | 7 / 25 | 0.030 |
| **`mean`** (quoted) | **0.829 ± 0.068** | **0.768 ± 0.082** | **+0.076** | **23 / 25** | **<0.001** |
| `stack_lr` | 0.811 ± 0.082 | 0.727 ± 0.107 | +0.034 | 17 / 25 | 0.007 |
| `rank_mean` | 0.809 ± 0.071 | 0.740 ± 0.096 | +0.047 | 16 / 25 | 0.101 |
| `stack_lr_calibrated` | 0.816 ± 0.073 | 0.741 ± 0.096 | +0.048 | 20 / 25 | 0.003 |

**Imaging adds signal the report does not contain, and this is the stage's main result.** The image
branch alone remains clearly the weaker of the two — 0.087 PR-AUC behind text, losing on 18 of 25
folds — yet averaging the two beats text alone by **+0.076 PR-AUC on 23 of 25 folds (p < 0.001)**.
A weak branch that is wrong in *different places* from a strong one is still worth having, which is
the whole argument for fusion; here it is measured rather than assumed.

Three honest qualifications:

- **The combiner that fits nothing wins, and the gap widened as the image branch improved.** Plain
  probability averaging gains +0.076 where the fitted meta-learner gains +0.034. Measured against the
  384 px image branch, those figures were +0.052 and +0.037 — so improving the image branch helped
  `mean` substantially and left `stack_lr` almost unchanged. At this size that ordering is what one
  should expect: `stack_lr` spends ~90 breasts per fold estimating two coefficients it barely needs,
  and that estimation cost does not shrink when the inputs get better. `mean` is quoted as primary
  because it is both the strongest and the most deployable — it fits nothing, so there is no
  meta-learner to transfer and no dependence on the test fold.
- **`mean` is not scale-invariant, which is the price of fitting nothing.** Averaging two
  probabilities assumes they are on roughly comparable scales; it has no coefficient with which to
  reweight a branch that is systematically over- or under-confident. It works here because both
  branches emit calibrated-ish probabilities from the same 25 folds. A branch on a different scale
  would need `stack_lr`, which is the argument for keeping both in the table.
- **Two combiners are not deployable and are reported only for completeness.** `rank_mean` and
  `stack_lr_calibrated` rank or calibrate *within the test fold*, so a breast's score depends on
  which other breasts happen to share its fold. That is not label leakage — no labels cross the
  boundary — but it is transductive, and a deployed system scoring one breast at a time could not
  reproduce it. `stack_lr_calibrated` reaching +0.048 (p = 0.003) is therefore not a result we claim.

**Robustness to the backbone choice.** Since §5.5 could not separate the three backbones, the fusion
result should not depend on which one feeds it. It does not — measured at 384 px, where all three
backbones were run:

| Image branch (384 px) | Δ PR-AUC (`stack_lr`) | Folds better | p |
| --- | --- | --- | --- |
| ResNet-50 | +0.037 | 20 / 25 | 0.005 |
| ConvNeXt-Tiny | +0.031 | 17 / 25 | 0.017 |
| EfficientNetV2-S | +0.026 | 15 / 25 | 0.080 |

The gain keeps its sign and rough size with all three, and reaches significance with the two that
themselves clear the null. With the weakest backbone it does not, which is the result one would
expect if the gain is real rather than an artefact of one lucky representation.

Verification of the fusion code itself, since a fusion harness is easy to get silently wrong: the
per-fold scores of `text_only` and `image_only` reproduce each branch's own reported folds exactly
(maximum difference 0.0); fusing a branch with itself returns that branch unchanged; and a branch of
pure noise produces no gain.

#### A better branch that does not make a better fusion

§5.5 found the frozen-feature probe to be the stronger image branch, by 0.065 PR-AUC on 16 of 25
folds (p = 0.009). Feeding it to the same combiners, on the same folds, does **not** improve the
result this report quotes:

| Combiner | With the trained head (adopted) | With the frozen probe | Δ, paired | p |
| --- | --- | --- | --- | --- |
| Image branch alone | 0.605 ± 0.119 | **0.670 ± 0.125** | +0.065 | 0.009 |
| **`mean`** | **0.768 ± 0.082** | 0.763 ± 0.107 | −0.005 | 0.63 |
| `stack_lr` | 0.727 ± 0.107 | 0.772 ± 0.121 | +0.045 | 0.090 |
| `rank_mean` (transductive) | 0.740 ± 0.096 | 0.779 ± 0.090 | | |
| `stack_lr_calibrated` (transductive) | 0.741 ± 0.096 | 0.782 ± 0.105 | | |

A 0.065 better branch buys **nothing** through `mean` and most of its value through `stack_lr`, whose
gain over text rises from +0.034 to +0.079. That is the scale-invariance limitation stated three
paragraphs above, arriving as a measurement rather than a caveat: the probe is a logistic regression
at `C = 0.01` with balanced class weights, so its probabilities sit on a different and flatter scale
than a softmax head's, and `mean` has no coefficient with which to reweight them while `stack_lr`
does. The prediction that paragraph made was correct, which is some evidence the account is right.

The adopted pipeline is therefore **unchanged**: `mean` over the trained head, 0.768 PR-AUC. Quoting
the probe's `stack_lr` at 0.772 instead would be trading a result significant at p < 0.001 for one at
p = 0.022, on a branch swap that is itself only p = 0.090, and the two transductive rows are not
quotable at all for the reasons given above. But the diagnosis points at a fix, which the next
subsection carries out.

#### How precise is any of this? A patient-level bootstrap

Every number above is a mean over 25 folds with a fold standard deviation beside it. That pair
answers "how much does the score move when the split moves". It is not a confidence interval, and
it says nothing about the question a reader of this report actually has, which is how much the
score would move if the study had recruited a different 110 patients.

`src.intervals` answers that by resampling **patients** with replacement, 2000 times, taking all
of each drawn patient's breasts. The unit is the patient and not the breast because a patient's
two breasts share her reports, her scanner session and her pathology; resampling breasts would
treat those as independent and return an interval that is too narrow.

**The estimator here is not the headline estimator, and the two must not be mixed.** The headline
0.768 is the mean of 25 per-fold PR-AUCs. The bootstrap scores the repeat-averaged out-of-fold
vector, one prediction per breast pooled over the five repeats, which is a different statistic and
lands in a different place. Both are honest. Quoting an interval from one beside a point estimate
from the other would not be.

| Branch | ROC-AUC [95% CI] | PR-AUC [95% CI] | fold-mean PR-AUC |
| ------ | ---------------- | --------------- | ---------------- |
| text | 0.792 [0.705, 0.873] | 0.625 [0.487, 0.781] | 0.693 |
| image | 0.641 [0.525, 0.747] | 0.592 [0.443, 0.721] | 0.605 |
| **fusion, `mean`** | **0.826 [0.744, 0.899]** | **0.741 [0.610, 0.852]** | **0.768** |

The intervals are wide, which is the correct result for 114 breasts and is worth saying plainly:
the fused PR-AUC is consistent with anything from 0.61 to 0.85. One caution on reading the PR-AUC
column at all. Its baseline is the prevalence, and resampling patients moves the prevalence from
0.287 to 0.464 across draws, so part of that spread is the base rate moving rather than the model.
ROC-AUC is prevalence-invariant and is the cleaner interval of the two.

**The research question, resampled, is where this gets uncomfortable.** The gain of fusion over
text is computed within each resample, so the cohort variation both branches share cancels:

| Gain of fusion over text | Point | 95% CI | |
| ------------------------ | ----- | ------ | - |
| PR-AUC | +0.116 | [+0.002, +0.216] | excludes zero, barely |
| ROC-AUC | +0.034 | [-0.028, +0.095] | **includes zero** |

**The project's central claim survives on PR-AUC and does not survive on ROC-AUC.** Both statements
need to be in this report, and the second one has not been said before.

The reconciliation is not that one test is wrong. The paired Wilcoxon of §5.6, which gives
+0.076 PR-AUC on 23 of 25 folds at p < 0.001, asks whether fusion beats text **on these patients**
when the split changes. The bootstrap asks whether it would beat text **on other patients drawn
from the same population**. The second question is harder, it is the one that matters for anyone
who wants to use this, and at 110 patients the answer on ROC-AUC is that we cannot tell. The PR-AUC
lower bound of +0.002 is positive by a margin that would not survive one patient moving between
classes, so it should be read as "the sign is probably right" and not as a precise effect.

**Against the closest published work, the two results are not distinguishable.** Agyekum et al.
(2025), bibliography entry 7, predict the same outcome with the same label source and report a
best ROC-AUC of **0.77 [0.69, 0.84]** on 584 patients; ours is **0.826 [0.744, 0.899]** on 110.
The intervals overlap across most of their range. What is worth claiming is not the higher point
estimate, which five times fewer patients does not entitle us to, but the input: eight of their
ten variables are sonographic descriptions of the axillary nodes themselves, while §5.4 deletes
every nodal sentence from our reports before the model sees them. §3.1 sets out the three
differences that matter.

This does not retract the fusion result. It bounds it, and the bound is the most useful new number
in this section: **the imaging branch adds something, and 114 breasts cannot say how much.** It is
also the fifth independent arrival at the same conclusion, which §5.8 lists. Figure
`intervals.png` draws both panels. Reproduce with `python -m src.intervals`.

**The headline also carries a selection-optimism correction.** §5.7 measures that choosing one
configuration out of a large grid on these same folds is worth **+0.023 PR-AUC**. The global
choices behind 0.768, which are the epochs, the resolution and the backbone, were each made by
looking at these folds. A fully nested protocol would have to re-make all three inside every outer
fold, at 25 times the GPU cost of the entire stage, which is not affordable here. The honest
substitute is to carry the measured bound explicitly: **read the headline as 0.768 with an
optimism of up to about 0.023**, so roughly 0.745 as a conservative floor, rather than as a clean
0.768.


#### Calibrating the branch, which is the right fix and not quite enough

If the obstacle is that the two branches speak different scales, the thing to repair is the scale,
not the combiner. Platt scaling does that: a logistic regression on the logit of the probe's
probability, which is strictly monotone and so cannot alter the branch's own ranking.

**Where it may be fitted is the whole question.** Not on the test fold, which is what makes
`stack_lr_calibrated` transductive and unquotable. Not on the probe's own in-sample training
predictions either, because those are better separated than out-of-sample ones, so a calibrator
fitted on them learns a mapping that is too confident. So within each outer training split we run a
second, **patient-grouped** cross-validation, take the probe's out-of-fold predictions from it, and
fit the calibrator on those. The inner loop is grouped for the same reason as the outer one.

| Image branch, 768 px, same 25 folds | `mean` | `stack_lr` | Branch alone, ROC-AUC |
| --- | --- | --- | --- |
| Trained head (**adopted**) | **0.768 ± 0.082** | 0.727 ± 0.107 | 0.645 |
| Probe, uncalibrated | 0.763 ± 0.107 | 0.772 ± 0.121 | 0.6924 |
| Probe, **Platt** | **0.789 ± 0.104** | 0.782 ± 0.112 | 0.6924 |
| Probe, isotonic | 0.773 ± 0.116 | 0.773 ± 0.112 | 0.6818 |

Two checks before the result. Platt leaves the branch's ROC-AUC **bit-identical** at 0.6924, which is
what a pure scale fix must do and is the evidence that nothing but the scale changed. Isotonic
regression does not: it is monotone *non-decreasing*, so on ~91 training breasts it ties long runs of
scores together and costs the branch real discrimination, dropping its PR-AUC from 0.670 to 0.613.
Platt is used; isotonic is a trap worth recording.

**The fix works as predicted and still does not earn the headline.** Calibration lifts `mean` from
0.763 to 0.789, and it closes the gap between `mean` and `stack_lr` that §5.6 opened, which is what
the scale account predicts should happen. Against text alone the gain rises from +0.076 to
**+0.097 PR-AUC on 20 of 25 folds (p = 0.001)**, the largest the project has measured from a
non-transductive pipeline. But against the adopted pipeline it is **+0.021 at p = 0.35**, which this
cohort cannot resolve.

So the quoted headline stays **0.768**. Adopting 0.789 would mean promoting a configuration on a
p = 0.35 margin, which is the exact move this report refused when ConvNeXt-Tiny led ResNet-50 by
0.0013 at p = 0.979 (§5.5). The rule has to apply when it costs us something, or it is not a rule.
What can be said is narrower and still worth saying: there is a better-motivated construction, built
from the significantly better branch (p = 0.009) with the mechanically correct scale fix, that
measures 0.021 higher and is **indistinguishable from the adopted one at this sample size**. On a
larger cohort it is the one to test first. Reproduce with
`python -m src.probe_calibration`.


#### Calibrating the output, which is the fix that is adopted

The subsection above calibrates a *branch* and cannot quite justify itself, because calibrating one
input of an average reorders the average and so has to win a significance test it loses. There is a
second place to put the same correction, and it turns out to be both the better-motivated one and
the one the deliverable needs: on the **fused score itself**.

**The problem this exposes was invisible to every metric the project reports.** ROC-AUC and PR-AUC
depend only on the order of the scores. Neither can see whether the number is a probability, and
for a system that writes a threshold into a deployment bundle and shows a figure to a clinician,
that is the property that matters. Measured over the same 25 folds, the adopted pipeline's fused
score has a **calibration slope of 5.90** against a perfect 1.0, an expected calibration error of
**0.204**, and a mean predicted probability of **0.467** against an observed prevalence of 0.377.
The scores are compressed into a narrow band and they over-state risk by nine points. This is the
scale mismatch of the previous subsection seen from the other end: averaging two probabilities
produces something systematically shrunk toward the middle.

**Why this version can be adopted when the branch-level one could not.** A Platt map on the final
score is strictly monotone, so it cannot reorder breasts, so ROC-AUC and PR-AUC are unchanged *by
construction*. There is no significance test to lose. `src.calibration` asserts the invariant
rather than assuming it: all 25 folds come out bit-identical on both ranking metrics. The rule for
adoption was fixed before the run, on the criterion the change is actually for: adopt if the Brier
score improves at p < 0.05 paired over the 25 folds, the slope moves toward 1 and the calibration
error falls.

| Fused score, same 25 folds | Brier | ECE | Slope | Mean predicted | PR-AUC |
| --- | --- | --- | --- | --- | --- |
| Adopted pipeline, as measured above | 0.2129 | 0.204 | 5.90 | 0.467 | 0.7681 |
| **Recalibrated output** | **0.1785** | **0.121** | **2.17** | **0.377** | **0.7681** |

The Brier score improves by 0.0344, **better on 25 of 25 folds, p < 0.00001**, and the mean
predicted probability lands on the observed prevalence to three decimals. The rule is met and the
change is adopted into `src.export_model`, which writes a slope and an intercept into the
deployment bundle. **The quoted headline is unchanged at PR-AUC 0.768**, which is the point: this
is the first change the project has adopted that improves the deliverable without touching the
number it reports.

Three things are worth keeping from it. First, **branch-level calibration barely improves the
fused score's calibration**, slope 4.58 and ECE 0.180, which confirms by measurement that
calibrating an input of an average does not calibrate the average. Second, the best-calibrated
construction measured is the calibrated probe with a calibrated output, slope 1.39, and it is still
not adopted, because it would change the ranking for a PR-AUC difference of 0.005 at p = 0.63.
Third, accuracy and F1 at a **fixed 0.5 threshold** get worse, by 0.053 and 0.153, and that is not
a cost: calibration correctly shrinks scores toward the base rate, so 0.5 stops being a sensitive
cut, and the bundle's own 90%-sensitivity threshold moves with it from 0.450 to 0.263. Since the
ranking is identical, the two pipelines select exactly the same breasts at any matched sensitivity.
What the drop really shows is that the accuracy, precision, recall and F1 columns this report has
printed at a 0.5 cut since §4.6 were never meaningful for an uncalibrated model.

The full account, including the audit of where the calibrator may be fitted cheaply, is
`documentation/stage5-improvements.md` §8. Reproduce with `python -m src.calibration`.


### 5.7 Responding to the stage-4 presentation, and the branch it opened

Four observations came out of presenting the above. The saliency ones are answered in §5.5; the
two that concern how the inputs are represented are recorded here. The full account, including the
ringing measurement and the figures, is `documentation/presentation-followup.md`.

**Bicubic resampling: measurable at the pixel level, invisible to the trained branch.** The
pipeline resizes twice, the original to a 1024px cache and the cache to the 768px input, and the
first used LANCZOS. A windowed-sinc kernel rings at strong edges, which here means the skin line
and the pectoral border. Ringing is measurable without a model, since an area average is bounded
by the values it averages: LANCZOS puts **3.54%** of pixels outside the local range of a
box-downsampled reference, bicubic **1.78%**, box **0.00%** by construction. The frozen probe
prefers bicubic by **+0.0105 PR-AUC (17/25, p = 0.0088)**. The trained branch, run with the
adopted configuration and only the cache changed, does not: **-0.0022 PR-AUC, 9/25, p = 0.94**.
LANCZOS is kept, because the two are indistinguishable for the deployed branch. The most likely
explanation is that 30 epochs of `RandomResizedCrop` and intensity jitter resample the image again
and overwrite the difference, which would mean the suggestion was sound and the pipeline had
already absorbed the problem. It is also a caution about this report's own method: the frozen probe
has been used throughout as a cheap screen, and here it moved where the trained branch did not.

**Neural embeddings lose to both incumbents.** Each was tested as a drop-in frozen feature matrix
under the same probe and the same folds.

| Representation | PR-AUC | vs incumbent | Folds better | p |
| -------------- | ------ | ------------ | ------------ | - |
| **TF-IDF (adopted)** | **0.700** | | | |
| multilingual E5 base | 0.637 | -0.064 | 7/25 | 0.0067 |
| Romanian BERT | 0.613 | -0.088 | 4/25 | 0.0002 |
| multilingual MiniLM | 0.611 | -0.089 | 3/25 | < 0.0001 |
| **ImageNet ResNet-50 (adopted)** | **0.670** | | | |
| DINOv2 base | 0.617 | -0.053 | 8/25 | 0.055 |

The reports are a median of 39 words and their discriminative content is specific lexical tokens
and measurements, which TF-IDF represents directly and a mean-pooled sentence vector averages away;
114 breasts is also too few to fit over 768 dense dimensions when 429 sparse ones are available.
DINOv2 ran at 756px rather than 768, because its patch is 14px and 768 is not a whole number of
patches; that is 1.6% smaller than the adopted branch, far below the resolution effects measured in
§5.5.

**Feature-level fusion, which §6.5 of the research review recommended, matches late fusion rather
than beating it.** Concatenating the 2048-d image embedding with the TF-IDF matrix, with the
vectoriser refitted inside every training split, reaches **0.777 PR-AUC** against the adopted
0.768: **+0.0086, better on 13 of 25 folds, p = 0.87**. The reference study's advantage does not
reproduce at this sample size. Late fusion is kept because it fits nothing and needs no joint
feature matrix at inference. One number from that experiment is worth carrying into §5.8: fitting
the vectoriser on all 114 breasts rather than inside each fold is worth **+0.010 PR-AUC** with no
label leak at all, which is the same magnitude as the effects this stage spends its folds trying to
resolve.

#### The pathologist's description of the tumour, which nobody had read

The presentation's third observation was that the model should be reading the tumour and the
doctor's notes. §5.5 answered the saliency half of it and the coded mammographic fields answered
the other half by losing 0.117 PR-AUC. Both of those read the **radiologist's** account of the
tumour. RDBMC also publishes the **pathologist's**, in 49 columns of which this project had opened
about fifteen: Nottingham grade and its three components, ER and PR expression, HER2, Ki-67,
E-cadherin, tumour-infiltrating lymphocytes, cellularity, invasiveness and histological type. These
are the inputs of the published sentinel-node nomograms, so they ask this report's question from
pathology instead of from pixels.

Admissibility turns on timing rather than on content, and the argument is worth stating because the
naive reading is that it fails. The label is an *imaging* feature recorded at the mammogram, and a
biopsy happens afterwards. But cohort membership requires biopsy-confirmed malignancy, so the
biopsy has already happened for every breast the model is ever asked about, and the decision this
supports, sentinel-node biopsy against axillary dissection, is taken at exactly that point. Grade is
not adenopathy, the one `metastasis`-coded breast is a negative, and RDBMC's `Biopsy` column is a
boolean rather than a narrative, so the text branch has never seen any of this. What the sheet does
not settle is whether these values come from the core biopsy or the resection specimen; that is a
question for the collection's authors and is recorded as the one open caveat.

Three arms were run, because 41 features on about 91 training breasts is its own confound:

| Arm | Features | ROC-AUC | PR-AUC | Fused with text | vs text | p |
| --- | -------- | ------- | ------ | --------------- | ------- | - |
| `grade_only` | 2 | **0.677 ± 0.105** | 0.567 | **0.749** | +0.057, 18/25 | **0.039** |
| `nomogram` | 10 | 0.604 ± 0.131 | 0.586 | 0.688 | -0.004, 13/25 | 0.833 |
| `full` | 41 | 0.581 ± 0.108 | 0.540 | 0.626 | -0.067, 10/25 | 0.080 |

Nottingham grade runs 28.1% positive at grade 1, 46.2% at grade 2 and **78.6%** at grade 3, which is
a far cleaner gradient than any mammographic field produced. The signal is the grade itself and not
its missingness: grade alone scores 0.673 while the missing-value indicator alone scores 0.538,
inside the calibrated null band.

Added to the adopted fusion, the three-way reaches **0.779 PR-AUC**, the highest figure in this
report, on 17 of 25 folds at **p = 0.41**. It is therefore recorded and not claimed, on the same
grounds as the 0.789 calibrated-probe result in §5.6. The `nomogram` and `full` arms are refused,
the latter at p < 0.0001.

**The comparison worth carrying forward is not the gain.** Used the same way, as a second branch
beside the same text branch on the same folds, the image branch beats two columns copied off a
spreadsheet by **+0.019 PR-AUC on 12 of 25 folds, p = 0.44**. A frozen ResNet-50 over 142
mammograms is statistically indistinguishable here from `Nottingham grade` and a missingness flag,
at a cost of roughly 45 minutes of GPU time per run against none at all.
`documentation/stage5-improvements.md` is the full account and
`documentation/figures/pathology.png` the figure.

#### Tumour size, which the reports carry and the sheet does not

The same audit raised a second candidate. Tumour diameter is the strongest classical predictor of
nodal spread and RDBMC publishes no size column, but the reports state it in millimetres for 109 of
the 114 breasts. The text branch reads those reports already, so the question is whether the
magnitude adds anything to a bag of words in which `22` is a token like any other.

Extraction has to avoid a trap. 118 of the measurement-bearing clauses in this cohort describe
lymph nodes rather than the tumour, so a feature defined as the largest number of millimetres in
the report can state the label instead of predicting it. The project's existing redaction deletes
whole sentences, which is correct for bag-of-words input and wrong here: a Romanian report
routinely puts the mass and the axilla in one sentence, so it removes the diameter exactly for the
breasts that have adenopathy, leaving 71 of 114 breasts with a measurement and the 43 without one
at 53.5% positive. The branch therefore drops clauses rather than sentences, which keeps 109
breasts and leaves the 5 without a size at 40.0%, which is the prevalence.

The positive rate climbs 27.8%, 38.9% and 45.9% across size tertiles, so the association is real.
The branch still fails. Against text alone it costs **0.038 PR-AUC, better on 9 of 25 folds,
p = 0.034**, every three-way combination is below the adopted pipeline, and a stricter extractor
agrees at -0.033, so this is a verdict on tumour size rather than on one regular expression. The
mechanism is the one §5.6 described for the coded mammographic fields: `mean` fusion is unweighted,
so a branch hovering at the null drags the average down even when its own gradient is monotone.

Two readings are worth keeping. Combining size with grade gives ROC 0.695, the best standalone
tabular arm in the project, ahead of grade's own 0.677, and yet fused it reaches 0.714 against
grade's 0.749: a better branch that makes a worse fusion, which §5.6 already recorded once for the
calibrated probe. And the pathology result above should not be generalised. Grade matches the image
branch at p = 0.44; size does not come close, the image branch beating it by **+0.113 PR-AUC on 22
of 25 folds, p < 0.0001**.

#### Tomosynthesis, and why the one-view problem has no cheap fix

The audit's largest single finding was that the pipeline reads 142 of the collection's 494
mammograms and none of its 1752 tomosynthesis series, while 86 of the 114 cohort breasts have
exactly one 2D view. Joining the image index to the cohort confirmed the opportunity: 113 breasts
have a reconstruction and 79 of the single-view breasts would gain a second projection from it.

The files do not permit it. A published reconstruction is a Hologic Selenia Dimensions original
whose standard `PixelData` holds one **425 x 266** preview, while the 39 to 79 reconstructed slices
sit in the private block `(7E01,1010)` in a `GITT` / `HLXS` container that no open library decodes.
Five files from five patients were checked, and the projections are stored the same way. Against
the 3328 x 4096 of the 2D images, what tomosynthesis offers this project is a thumbnail.

Measured anyway, because for a breast with one acquisition a blurry second projection is the only
one available, and on identical folds over the 113 breasts that carry every arm: the 2D branch
scores PR-AUC 0.679, the previews alone 0.550, every view pooled together 0.581, and previews added
only where a second view is missing 0.572. That last arm is the hypothesis in its fairest form and
it is **-0.107 PR-AUC, better on 1 of 25 folds, p < 0.0001**. The previews alone sit at ROC 0.590,
inside the calibrated null band.

The honest reading is narrower than "a second view does not help". The experiment cannot separate a
second projection from an eighth of the resolution, because in this collection the two arrive
together. What it establishes is that **at the only resolution RDBMC makes available, a second view
hurts**, through the familiar mechanism of an unweighted mean letting a weak member pull the result
down. The one-view limitation therefore stands, with no cheap fix inside this collection, and the
remaining routes are a request to the collection's authors for decoded reconstructions or the
adipose sibling collection, both of which are the same category as "more breasts".

#### In-domain pretraining, and the end of the representation idea

Both branches run on the oldest representation available for their modality, and §5.6 and the
stage-5 work have now tried three ways to replace them. DINOv2 and three Romanian or multilingual
sentence encoders all lost, but each of those tested a *better* backbone rather than a *closer*
one. The collection leaves 352 same-scanner mammograms unused, carrying BI-RADS, density and
malignancy labels that say nothing about the axilla, so the closer backbone could be built.

Only 227 of those images are usable without an argument: the rest belong to patients who also have
a cohort breast, and a backbone that has seen a test patient's contralateral side is a transduction
this project refuses elsewhere. The 227 come from 132 patients that share nobody with the cohort,
which makes the comparison clean. What they do not share is the population. The pretraining pool is
146 benign, 78 healthy and 3 malignant breasts, mostly BI-RADS 1 and 2; the cohort is 114 malignant
breasts, 95 of them BI-RADS 5.

Two arms were run. The first only recomputes the backbone's BatchNorm running statistics on the
in-domain images, changing no weight, which asks whether ImageNet's activation statistics are
simply wrong for mammograms. The second additionally fine-tunes `layer4` and three binary heads on
the auxiliary labels for 30 epochs. The auxiliary task demonstrably learned: training loss fell
from 0.655 to 0.095 and on held-out patients the heads reached AUC 0.714 for mass present and 0.731
for benign against healthy.

| Frozen features, same folds | ROC-AUC | PR-AUC | vs ImageNet | p |
| --------------------------- | ------- | ------ | ----------- | - |
| ImageNet ResNet-50 (adopted) | 0.694 | 0.672 | | |
| BatchNorm adaptation | 0.656 | 0.621 | -0.050, 6/25 | 0.017 |
| fine-tuned `layer4` | 0.540 | 0.480 | **-0.192, 2/25** | < 0.0001 |

Fine-tuning takes the branch into the calibrated null band, and fused with text it reaches 0.590
against 0.765 and wins on 1 of 25 folds. There is no early-stopping point concealed in that: one
epoch returns -0.156 and thirty return -0.192, so the damage grows monotonically with the amount
of pretraining. The learning of the auxiliary task is
what destroys the features, which is the whole result.

The BatchNorm arm is the more informative half, because it used no labels and still lost 0.050.
Even the activation statistics of 227 mostly normal dense breasts are a worse match for this cohort
than ImageNet's. What is refused here is therefore not in-domain pretraining as an idea but
in-domain pretraining *on the images this collection leaves over*, which are too few and drawn from
the wrong end of the BI-RADS scale. Three attempts at a better representation have now failed, and
the conclusion the project draws is that the representation is not what limits this model.

#### Cropping to the axilla, which refuses the change and confirms the finding

The saliency work in §5.5 said the branch looks high in the frame and toward the chest wall, and
resolution is the only intervention that has ever improved this branch. Together those argue for
cropping to the axillary corner before the downsample, so that the 768px input is spent on the
region where nodes are rather than on the whole breast. The crop is taken from the published
3328 x 4096 image and applies to MLO views only, 114 of the cohort's 142 images; a CC projection
does not contain the axilla, so those pass through whole in every arm and both arms hold the same
breasts on the same folds.

The control reproduced exactly: the uncropped arm's cache is byte for byte identical to the
adopted one and scores the documented 0.670.

| Arm | Share of frame | ROC-AUC | PR-AUC | vs whole | p |
| --- | -------------- | ------- | ------ | -------- | - |
| whole image (adopted) | all | 0.692 | 0.670 | | |
| **axillary third** | about 1/9 | 0.690 | 0.638 | -0.032, 10/25 | **0.353** |
| breast minus that corner | about 4/9 | 0.558 | 0.517 | -0.153, 2/25 | < 0.0001 |
| axillary half | about 1/4 | 0.547 | 0.496 | -0.174, 4/25 | < 0.0001 |

**The change is refused**, since nothing beats the whole image. The second row is the result all
the same: discarding about 89% of the image loses nothing this cohort can detect, while discarding
only the axillary corner and keeping four times as much breast costs 0.153. The evidence the image
branch uses is concentrated in that corner, and this establishes it **without any saliency
method**, which matters because §5.5's Grad-CAM result carried the caveat that two defensible
linear readouts disagreed about where the evidence sat.

Two honest qualifications. Cropping raises magnification as well as narrowing the field of view,
so the arms cannot separate the two, and the half crop at 0.496 is worse than both the tighter
crop and the whole image, which is not monotone in anything; with fold standard deviations near
0.10 and a measured selection optimism of 0.023, this cohort may simply be unable to order arms
that sit within 0.1 of each other.

### 5.8 Limitations

Stated as plainly as §4.7, and the first two are structural rather than fixable by better
modelling:

- **The axilla is frequently not in the image.** A standard CC or MLO view is taken to show the
  breast; the axillary nodes are at the edge of the field or outside it. The image branch is
  therefore partly being asked to infer nodal status from the *primary tumour's* appearance — a real
  signal, since size and spiculation correlate with nodal spread, but an indirect one. It is a
  property of the data, not of the backbone. Several results complicate any claim that this *fully*
  explains the ceiling. If the branch were limited only by the axilla being absent from the frame,
  sharpening the frame should not have helped as much as it did. The saliency analysis in §5.5
  finds CAM mass concentrated on the upper-left corner, where the axilla would be, significantly
  more for positives than negatives (p = 0.014) — though that map is only weakly robust to which
  linear head produces it, so it qualifies the claim rather than overturning it. Against a tissue
  control the branch also sits +0.138 higher in the frame than the tissue it is looking at, on 99
  of 114 MLO images, and its attention is unrelated to the annotated tumour quadrant (p = 0.51).
  So the branch is not quietly reading the primary tumour instead, which is the reading this
  paragraph originally assumed. The complementary test points the same way: handed the coded
  description of that tumour as an explicit third branch, the pipeline gets **worse** by 0.117
  PR-AUC, so the tumour's recorded appearance is not where the missing signal is either.
- **The result has never been shown to hold in a subgroup, and now it has been looked at.**
  `src.intervals` splits the cohort three ways. By BI-RADS the fused PR-AUC is 0.773 in the 95
  BI-RADS 5 breasts and 0.533 in the 19 BI-RADS 4 breasts, but the second stratum holds **three
  positives**, so that number carries no information and is printed only so that the three is
  visible beside it. By density the result is stable, 0.750 in the 85 BI-RADS C breasts against
  0.759 in the 29 D breasts. By age it is not: the fusion gain over text is +0.250 in the 39
  breasts of women 53 and over, +0.064 in the middle band, and **-0.033 in the 38 breasts of women
  under 44**, where fusion is slightly worse than text alone. With 14 positives in that youngest
  band this is a hypothesis and not a finding, and the honest reading is that the project cannot
  rule out the imaging branch being useless or harmful in younger, denser breasts, which is
  precisely the population the collection was assembled to study. A cohort that could resolve it
  is the prerequisite, not a better model.
- **114 breasts, 43 positive.** One breast is worth roughly 0.9 percentage points, so every interval
  quoted here is wide. The patient-level bootstrap in §5.6 puts that into numbers: the fused
  PR-AUC interval runs [0.610, 0.852], and the gain over text that this project exists to measure
  runs [+0.002, +0.216] on PR-AUC and **[-0.028, +0.095] on ROC-AUC, which includes zero**. The 5 × 5 repeated protocol and the calibrated null are what make modest
  differences interpretable at all, and they are the reason this report quotes paired tests rather
  than means wherever two configurations are compared.
- **Selection optimism is now measured, not argued.** Every global choice in §5.5 and §5.6 was made
  by looking at the same 25 evaluations the headline comes from, and there is no held-out set that was
  touched once. §5.4 puts a number on what that is worth: selecting the best of 288 text
  configurations on these folds inflates the estimate by **+0.023 PR-AUC** over the nested estimate.
  Our pipeline made four such choices among two or three options each, so the bias here should be
  smaller than that bound — but it is of the same order as several differences this report discusses,
  and the fused 0.768 is better read as the top of a plausible range than as its centre.
- **The text branch's ceiling is a human, not a model.** The report was written by the radiologist
  who also determined the label, from the same examination. Even with nodal sentences scrubbed, the
  text records that reader's impression of the tumour, so the 0.801 is best read as *how much of an
  expert's assessment survives in their prose*, not as an independent predictor. It is not available
  before a radiologist has read the case, which limits what it could ever be deployed to do.
- **One collection, one population, no external validation.** The adipose collection is excluded for
  the confound and licence reasons in §5.2, so nothing here speaks to generalisation. Its labels are
  additionally mined from free text where the dense labels come from a curated field, so a
  cross-collection test would conflate domain shift with a change in what the label means.
- **Resolution mattered more than anything else we tried, and it is now exhausted.** 384 px → 768 px
  gained +0.055 PR-AUC with the batch-size confound controlled (§5.5), more than any other single
  change at this stage and consistent with §4.7's independent finding at stage 2. 768 px → 1536 px
  then *lost* 0.073 PR-AUC on 22 of 25 folds, and the loss survives every pooling scheme we tried, so
  it is the representation and not the reduction (§5.5). We can say where the useful range ends for
  this backbone; we cannot say why ImageNet features stop helping above 768 px, and nothing here rules
  out a backbone trained at higher resolution behaving differently.
- **The image branch is not the best estimator available on its own features, and we cannot prove the
  better one is better end to end.** A closed-form regularised fit beats the trained head at every
  resolution tried, by 0.065 PR-AUC at the adopted 768 px (p = 0.009). Calibrating it in-fold then
  lifts the fused result to 0.789 against the adopted 0.768 — but at p = 0.35, so the two pipelines
  are indistinguishable here (§5.6). We quote the lower number because the margin is unresolvable,
  not because we think it is the better pipeline. This is the clearest case in the project of the
  cohort size, not the modelling, setting the limit on what can be concluded.
- **Nothing here shows the imaging branch earning its cost.** It contributes +0.076 PR-AUC over
  text on 23 of 25 folds and that result stands. But a two-column branch built from `Nottingham
  grade` and a missingness flag, at no compute cost, is indistinguishable from it as a second
  branch beside the same text branch (+0.019 in the image branch's favour, 12 of 25 folds,
  p = 0.44, §5.7). So the pipeline's most expensive component is the one whose necessity is least
  demonstrated, and a reader is entitled to ask whether the mammogram is doing anything a
  pathology report could not. We cannot answer that here: the cohort cannot separate the two, and
  separating them is the clearest thing a larger cohort would buy.

- **Still binary, still no localisation.** As at stage 2, the model predicts whether, not where.

---

## 6. Application architecture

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

## 7. Conclusions and next steps

Stage 1 delivers the complete application flow with a hard-coded prediction, as the course staging
requires. Stage 2 delivers a real learned model: a pretrained ViT fine-tuned on 180 real mammograms,
with a verified data pipeline, a reproducible stratified split, and an evaluation that reports the
metrics appropriate to a screening task rather than accuracy alone. It reaches **73.1% accuracy and
0.846 recall** on a held-out test split, against a 50% chance baseline on this balanced task — a
modest but genuine result, and one we can explain rather than merely report (§4.7). Stage 3 then
changes the question rather than the model, and in doing so delivers the project's first measured
multi-modal result (§5.6).

The most valuable outcome beyond the metrics is that **the annotation geometry has been verified
against pixel-level masks and is expressed in the same normalised coordinate system the application's
risk overlay already consumes.** Localisation is therefore an extension, not a redesign.

**Stage 3 (delivered, §5).** Rather than retrain the stage-2 classifier, stage 3 takes on the
clinically later question — **axillary adenopathy** in a breast with a known tumour — on a dataset
with paired Romanian reports, and replaces the single stratified split with **5 × 5 repeated
`StratifiedGroupKFold` grouped on the patient**, which removes the leakage this report corrects in
§4.5. Three results stand out:

- **Text reaches 0.801 ± 0.085 ROC-AUC / 0.693 ± 0.113 PR-AUC** after scrubbing every sentence that
  mentions the nodes, so the number is not a restatement of the label.
- **Combining text with imaging beats text alone** — **+0.076 PR-AUC on 23 of 25 folds (p < 0.001)**
  — even though the image branch alone (0.645) remains clearly the weaker of the two. This is the
  stage's central finding, and the combiner that achieves it fits nothing at all.
- **Input resolution, not architecture or sample size, is the binding constraint.** The three
  ImageNet backbones are statistically indistinguishable from one another, while simply moving from
  384 px to 768 px gained +0.055 PR-AUC with the batch-size confound controlled — the largest single
  improvement at this stage, and the same conclusion §4.7 reached independently for stage 2.

The methodological lesson is worth more than any of the three. The image branch first scored *below*
chance, which was initially attributed to undertraining; it was in fact a bug — frozen BatchNorm
layers still updating their running statistics — and it was caught only by a control comparing two
mathematically equivalent routes to the same model (§5.5). We had a careful reflex for results that
looked too good and none for a result that looked implausibly bad.

**Stage 4.** Resolution is spent as a lever and we know it: 384 px → 768 px gained more than any
other change tried, 1536 px then *lost* 0.073 PR-AUC on 22 of 25 folds, and swapping average pooling
for max or for both concatenated does not recover it (§5.5). Three things replace it, in priority
order, and the order changed because the cheap modelling ideas are now spent. First, **more
breasts.** This is no longer a preference but the binding constraint: §5.6 produced a 0.021 PR-AUC
difference the cohort cannot resolve, §5.4 produced a 0.023 PR-AUC selection bias of the same
magnitude, and §5.4's tuning failed because 91 training breasts cannot support model selection at
all. The adipose collection would take the cohort from 114 to about 200, and the obstacle is a licence
marked "Unknown" plus a collection confound, not an experiment (§5.2). Nothing else on this list will
change what can be concluded. Second, **explainability** (Grad-CAM or attention rollout) to turn the
classifier into a localiser, which satisfies the explainability criterion and makes the red
overlay in the application meaningful.

**Stage 5.** Replace `mock_model.predict()` with the trained model behind the existing API contract.

---

## 8. Bibliography

1. Dosovitskiy, A. et al. (2020). *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.* arXiv:2010.11929.
2. Touvron, H., Cord, M., Douze, M., Massa, F., Sablayrolles, A., & Jégou, H. (2020). *Training data-efficient image transformers & distillation through attention.* arXiv:2012.12877.
3. Chen, C. F. R., Fan, Q., & Panda, R. (2021). *CrossViT: Cross-Attention Multi-Scale Vision Transformer for Image Classification.* ICCV 2021, 357–366.
4. Al Mansour, A. G., Alshomrani, F., Alfahaid, A., & Almutairi, A. T. (2025). *MammoViT: A Custom Vision Transformer Architecture for Accurate BIRADS Classification in Mammogram Analysis.* Diagnostics, 15(3), 285. DOI 10.3390/diagnostics15030285.
5. Gutierrez-Cardenas, J. (2024). *Breast Cancer Classification Through Transfer Learning with Vision Transformer, PCA, and Machine Learning Models.* International Journal of Advanced Computer Science and Applications, 15(4).
6. Chowa, S. S., Azam, S., Montaha, S., Payel, I. J., Bhuiyan, M. R. I., Hasan, M. Z., & Jonkman, M. (2023). *Graph neural network-based breast cancer diagnosis using ultrasound images with optimized graph construction integrating the medically significant features.* Journal of Cancer Research and Clinical Oncology, 149(20), 18039–18064. DOI 10.1007/s00432-023-05464-w.
7. Agyekum, E. A., Kong, W., Ren, Y. Z., Issaka, E., Baffoe, J., Xian, W., Tan, G., Xiong, C., Wang, Z., Qian, X., & Shen, X. (2025). *A comparative analysis of three graph neural network models for predicting axillary lymph node metastasis in early-stage breast cancer.* Scientific Reports, 15(1), 13918. DOI 10.1038/s41598-025-97257-z. **The closest published work to this project's stage-3 task**; see §3.1 entry 7 and the comparison in §5.6.
8. DMID — Digital Mammography Dataset for Breast Cancer Diagnosis. HuggingFace: `MyTwinLab/DMID_Breast_Cancer_Mammography_Dataset`.
9. **RDBMC — Romanian Database of Mammographic Images, dense breast composition.** Kaggle. Licensed **CC BY 4.0**; used for the stage-3 adenopathy task (§5). The companion adipose collection (RABMC) is excluded from this report — see §5.2.
