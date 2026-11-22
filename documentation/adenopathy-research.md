# Predicting axillary adenopathy from mammography — literature and method review

**Task under study:** given a mammogram of a breast with a known tumour (contoured in green) and the
accompanying radiology report, classify whether that patient has **axillary adenopathy** —
lymph-node involvement — at the time of surgery. Binary classification. No segmentation.

This document exists because the data is blocked. It is not filler: every section below changes a
decision we would otherwise have made badly, and §7 lists the four findings that already altered the
project design.

---

## 1. Why a breast tumour causes axillary adenopathy: the mechanism

This matters because it tells us *which* parts of the image and report carry signal, and therefore
what the model should be allowed to look at.

**Drainage anatomy.** The breast parenchyma drains through the subareolar lymphatic plexus (Sappey's
plexus). Roughly three quarters of that flow goes to the **axillary** nodes; most of the remainder
goes to the internal mammary chain. The axillary nodes are grouped by their relation to the
pectoralis minor muscle: Level I lateral to it, Level II behind it, Level III medial/apical.

**How spread happens.** Tumour cells invade lymphatic capillaries at the tumour margin: this is
**lymphovascular invasion (LVI)**, a histopathology finding and are carried to the first draining
node, the *sentinel* node. Metastatic deposits seed the **subcapsular sinus** first, which sits in
the node's **cortex**. The cortex therefore thickens before anything else changes, and as the
deposit grows it displaces and finally effaces the node's normal **fatty hilum**, and the node rounds
out from its usual oval shape.

**This is exactly what the radiologist's sentence encodes.** The note from the meeting records
*"ganglion suspect cu corticala de 5.5mm"*: a suspicious node with a 5.5 mm cortex. Normal nodal
cortex is thin; the literature puts suspicion thresholds between 2.0 and 3.0 mm, and a cortex
**>5 mm together with hilum effacement** showed the strongest association with malignancy in the
sonographic series. A 5.5 mm cortex is thus not an incidental measurement, it is the single most
informative number in the whole report, and it is a direct statement of the label. See §4 on why
that makes it radioactive as an input feature. Reviews of axillary imaging stress that **morphology
beats size**: cortical thickening, hilar effacement and non-hilar blood flow identify metastases
better than node diameter, and eccentric cortical thickening is more suspicious than diffuse.

**Why the primary tumour predicts nodal status at all.** Two independent routes, and our model can
exploit both:

1. *Direct visualisation.* Axillary nodes are frequently visible on the mammogram itself, in the
   **MLO** projection. An enlarged, round, non-fatty node in the axilla can be seen and graded.
2. *Biological proxy.* The probability of nodal spread rises with properties of the primary tumour:
   larger size, higher grade, LVI present, high Ki-67, multifocality, and upper-outer quadrant
   location (a shorter lymphatic route to the axilla). Those properties have **mammographic
   correlates**: a spiculated or indistinct margin, architectural distortion, larger measured
   extent. So the tumour's appearance is an indirect read on its aggressiveness.

Published nomograms confirm the predictor set. An axillary-ultrasound-plus-tumour-features nomogram
found **LVI, nodal cortex thickness and an obliterated fatty hilum** independent predictors; a 2026
nomogram used **nuclear grade, LVI and tumour spatial indicators**; a PET/CT model found nodal
SUVmax, unclear cortico-medullary delineation and PR-positivity independent. Note what is repeatedly
*not* significant: age, BMI, lesion side, ER, HER2 and molecular subtype.

**Consequence for our design.** The field of view can contain the axilla, and it must be an MLO
view. Cropping tightly to the green contour discards route 1 entirely and keeps only the weaker
proxy.

---

## 2. Directly comparable prior work

### 2.1 Abel et al. 2022: axillary nodes on mammograms, the closest paper to our task

> Abel F, Landsmann A, Hejduk P, Ruppert C, Borkowski K, Ciritsis A, Rossi C, Boss A.
> *Detecting Abnormal Axillary Lymph Nodes on Mammograms Using a Deep Convolutional Neural Network.*
> **Diagnostics** 2022;12(6):1347.
> [doi:10.3390/diagnostics12061347](https://doi.org/10.3390/diagnostics12061347) ·
> [full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC9221636/)

This is the paper to anchor the report on, because its scale is almost identical to ours.

| | Abel et al. | Ours (RDBMC) |
| --- | --- | --- |
| Patients | 74 | 244 (≈119 malignant breasts) |
| Images | 107 MLO mammograms | 2235 images, 448 breasts |
| Positive cases | 43 suspicious-node mammograms | ~30–60 estimated |
| Unit classified | image patch (351×280) | breast |

Design: **MLO views only** the authors state axillary nodes are commonly visible in that
projection and that CC views were never tested. Nodes were manually labelled with rectangular ROIs
taken from the radiology reports, giving 1477 patches expanded to 5385 by augmentation. Three
classes: breast tissue / benign node / suspicious node, defined morphologically (benign = normal
size, oval, fatty hilum; suspicious = enlarged, irregular or round, non-fatty). A 12-conv + 3-dense
CNN in Keras, 120 epochs, batch 16. Sliding-window inference produced heatmaps at 3–5 hours each.

Reported: ~98% overall test accuracy, macro-F1 0.98, MCC 0.97, Cohen's κ 0.93–0.97 against two
radiologists.

authors'
own stated limitations:

- *Patient-level bias.* They note augmentation "may have introduced redundancy and patient-level
  bias". With 1477 patches from 74 patients split 70/20/10 at the **patch** level, patches from one
  patient are near-certainly spread across train, validation and test. That is precisely the defect
  our stage-3 work identified in our own DMID pipeline. **A 98% accuracy on 74 patients should be
  read as an upper bound inflated by leakage, not as a target to beat.**
- *Labels from reports, not histology.* Histological proof was missing in several cases, so the model
  learned to reproduce the radiologist's impression rather than ground truth.
- *MLO only*, no CC views, and no intramammary or prepectoral nodes.

Our project can state all three as its own contributions: patient-grouped splitting, an explicit
choice of label source, and honest confidence intervals.

### 2.2 Full-breast mammography + clinicopathological fusion

> *Deep learning on routine full-breast mammograms enhances lymph node metastasis prediction in
> early breast cancer.* **npj Digital Medicine** 2025.
> [s41746-025-01831-8](https://www.nature.com/articles/s41746-025-01831-8)

Multicentre, clinically node-negative early breast cancer. Deep learning on **full-breast**
mammograms combined with clinicopathological predictors significantly improved preoperative
prediction of axillary nodal metastasis, and the authors argue >40% of patients could be identified
as candidates for *abstention* from sentinel node biopsy. Two things to take: full-breast rather than
tumour-crop input (consistent with §1), and image+tabular fusion as the winning configuration.

### 2.3 Multimodal radiomics + deep learning — our realistic performance band

> *Predicting axillary lymph node metastasis in breast cancer using a multimodal radiomics and deep
> learning model.* 2024. [PMC11671510](https://pmc.ncbi.nlm.nih.gov/articles/PMC11671510/)

270 women, **117 (43.3%) node-positive** — the prevalence figure that validates our estimate of
roughly 40% positives among malignant breasts. Mammography (CC + MLO) plus MRI. **ROI was the primary
tumour, not the node**, outlined in ITK-SNAP. PyRadiomics produced 6222 features (4291 surviving
ICC > 0.9); a pretrained 3D ResNet-18 with a single-channel input and the final FC layer removed
produced 3072 deep features. Selection: univariate → Spearman filter (r > 0.9) → mRMR → LASSO,
leaving 18 radiomics / 21 deep / 20 combined features. Eight classifiers compared.

Test-set AUC: **radiomics 0.759, deep learning 0.712, combined 0.846** (DeLong p=0.043 vs radiomics,
p=0.038 vs DL). Averaging probabilities performed *worse* than feature-level fusion.

**Two cautions.** Their "clinical variables" include `MG ALNM` and `MRI ALNM` — the radiologist's own
nodal call — which is label leakage of exactly the kind §4 is about. And adding clinical features did
not improve test performance. Also: a single random 7:3 split, SMOTE for balance, no external
validation.

**Use these numbers as our target band: AUC 0.70–0.85, not 0.98.**

### 2.4 Other modalities, for the related-work section

| Work | Modality | Takeaway |
| --- | --- | --- |
| [PMC7060275](https://pmc.ncbi.nlm.nih.gov/articles/PMC7060275/) | Ultrasound | DL radiomics predicts axillary node status in early-stage disease |
| [PMC11956454](https://pmc.ncbi.nlm.nih.gov/articles/PMC11956454/) | Breast MRI | Systematic review + meta-analysis of DL for ALNM |
| [PMC12177086](https://pmc.ncbi.nlm.nih.gov/articles/PMC12177086/) | — | **Multi-task + multi-instance** framework for ALNM — architecturally closest to §5.4 |
| [PMC11049657](https://pmc.ncbi.nlm.nih.gov/articles/PMC11049657/) | CT | Clinical-implication-applied preprocessing |
| [s13244-014-0367-8](https://link.springer.com/article/10.1007/s13244-014-0367-8) | Review | *A practical approach to imaging the axilla* — background behind §1 |
| [AJR.09.3122](https://ajronline.org/doi/10.2214/AJR.09.3122) | Ultrasound | Node-to-node correlation of sonographic classes with surgical histology |

### 2.5 Nomograms — the interpretable baseline we must beat

| Work | Predictors identified |
| --- | --- |
| [PMC9148964](https://pmc.ncbi.nlm.nih.gov/articles/PMC9148964/) | LVI, nodal cortex thickness, obliterated fatty hilum |
| [srep21196](https://www.nature.com/articles/srep21196) | Transverse nodal diameter, cortical thickness, hilum status |
| [s12957-026-04192-y](https://link.springer.com/article/10.1186/s12957-026-04192-y) | Nuclear grade, LVI, tumour spatial indicators |
| [PMC10351098](https://pmc.ncbi.nlm.nih.gov/articles/PMC10351098/) | Ultrasound nodal staging added to a clinical nomogram |
| [PMC12659588](https://pmc.ncbi.nlm.nih.gov/articles/PMC12659588/) | Nomogram model comparison |

A logistic-regression nomogram on the permitted tabular fields is cheap, interpretable, and the
honest benchmark. If our deep model cannot beat it at n≈119, that is the finding, and reporting it is
better science than hiding it.

---

## 3. The dataset we are waiting on

**Romanian Dense Breast Mammography Collection (RDBMC)**, Adél Bajcsi, CC BY 4.0, 51.1 GB.
[Kaggle](https://www.kaggle.com/datasets/bajcsiadel96/romanian-dense-breast-mammography-collection)

244 patients · 250 examinations · 448 breasts · 2235 images · ages 29–82 · all dense (BI-RADS C/D) ·
breast-level classification healthy 29.0% / benign 44.4% / malignant 26.6% · lesions: mass 62.6%,
calcifications 29.9%, asymmetry 6.2%, architectural distortion 1.2%.

**There is no Excel file.** The clinical metadata is `metadata.csv`. Files: `img/` (DICOM 2D +
tomosynthesis), `pngs/` (NPZ + PNG, 2D only), `image_counts.csv`, `image_types.csv`, `metadata.csv`,
`README.md`. Naming: `{patientID}_{session}_{class}_{side}_{view}_{type}.dcm`.

`Code` is `patient_session_class_side` (e.g. `0001_1_M_L`) — the unit of annotation is the **breast**,
which suits us since the axilla is ipsilateral. Split on the 4-digit patient prefix, never on `Code`.

**Where the label lives.** `Mass_Associated features` is multi-categorical over {skin retraction,
nipple retraction, **axillary adenopathy**, architectural distortion, calcifications}. The
biopsy-confirmed version is in `Cancer type` ∈ {primary, metastasis, satellite} and
`Histopathological diagnosis`, the latter holding the *metastază limfoganglionară de carcinom mamar
NST* value we were told not to use.

**Open question for the data owner:** for a breast with no mass, is `Mass_Associated features` blank
(unassessed) or an explicit negative? The label definition for ~250 non-mass breasts depends on it.

---

## 4. Label leakage — the central methodological risk

Seven columns restate the answer. All must be removed from the inputs:

| Column | Why it leaks |
| --- | --- |
| `Mass_Associated features` | contains the label token *axillary adenopathy* |
| `Histopathological diagnosis` | holds the forbidden lymph-node-metastasis value |
| `Cancer type` | `metastasis` is the label restated |
| `Mammography report_Original` / `_English` | free text; will say *adenopatie axilară* |
| `Ultrasound report_Original` / `_English` | **worst case.** Ultrasound is where nodes get measured; *"ganglion suspect cu corticala de 5.5mm"* is a near-perfect label |
| `Biopsy` (bool) | weakly leaky — a node biopsy only happens on suspicion |

The report fields cannot simply be dropped, because they are the whole point of the multimodal angle.
They need **sentence-level scrubbing** before tokenisation: remove any sentence matching
`ganglion|limfoganglion|adenopat|axilar|cortical|nodul limfatic` and the English equivalents, then
hand-check a sample, because Romanian radiology phrasing is inconsistent and a regex will miss cases.

**Negation is the subtle half of this.** *"fără adenopatii axilare"* (without axillary adenopathy)
and *"adenopatie axilară prezentă"* share every keyword and carry opposite labels. Keyword matching
inverts the label on roughly half the mentions. Negation and uncertainty detection via the
**ConText/NegEx** algorithm is mandatory — see §6.3.

**The green contour is a leak too.** If the green outline is burned into the pixels and appears only
on breasts that have a tumour, then "is there a green line?" is a perfect cancer detector, and since
adenopathy correlates with cancer, nodal scores would look excellent for entirely the wrong reason —
invisible in the metrics. Mitigation: detect the green (a saturated green channel is unambiguous
against grayscale mammography), extract the polygon, **inpaint it out of the image**, and pass the
geometry separately as a crop box or an extra mask channel. Localisation benefit kept, annotation
shortcut removed.

**Report the before/after AUC gap.** That gap is the evidence we did not cheat, and it is a result in
its own right.

---

## 5. Candidate models — image side

### 5.1 Why not a plain fine-tuned classifier on the full image

Mammograms are ~3500×2800. A lesion or a node occupies a tiny fraction of that. Downsampling to
224×224 destroys the cortical-thickening signal that §1 says carries the information. Either work at
high resolution on crops, or use an architecture built for the resolution mismatch.

### 5.2 Generic backbones (the baselines)

| Model | Note |
| --- | --- |
| ResNet-50 / ConvNeXt-T / EfficientNetV2-S, ImageNet-pretrained | Mandatory baselines. At n≈119, freeze most of the backbone and train a small head |
| ViT-B/16 | What our pipeline already uses for DMID — reuse gives continuity with stages 1–2, but ViTs are the most data-hungry option here |

> **"Freeze the backbone" has a trap that cost us a wrong conclusion.** Setting
> `requires_grad = False` on every backbone parameter does **not** freeze a BatchNorm layer:
> `running_mean` and `running_var` are buffers, not parameters, so under `model.train()` they keep
> updating and the layer normalises by the current batch rather than by the pretrained statistics.
> On our data this was the dominant effect — ResNet-50's 53 `BatchNorm2d` layers re-estimated
> themselves from 16-image mammogram batches, and breast-level ROC-AUC sat at **0.42–0.46**, below
> the calibrated null, for weeks under the mistaken label "undertraining". Holding frozen
> normalisation layers in eval mode during training gives **0.593 ± 0.116** (30 epochs, 25 folds),
> in line with the **0.630** a scikit-learn probe reaches on the identical frozen features.
>
> Two consequences for the comparison in this table. First, the bug is **architecture-dependent**:
> ResNet-50 and EfficientNetV2-S use BatchNorm, ConvNeXt-Tiny uses LayerNorm and holds no running
> statistics, so an uncorrected run would have reported a spurious architecture effect. Second, the
> general lesson is that *two routes to the same frozen features must agree* — a linear probe fitted
> by scikit-learn and a linear head trained by SGD are the same model, and a 0.2 AUC gap between
> them is a bug, never a finding.

### 5.3 Mammography-specific and medical-pretrained

| Model | Why relevant |
| --- | --- |
| **GMIC** — Globally-Aware Multiple Instance Classifier (Shen et al., *Medical Image Analysis* 2021, [arXiv:2002.07613](https://arxiv.org/abs/2002.07613)) | Purpose-built for full-resolution mammograms with small lesions. Coarse global pass → selects informative high-res patches → aggregates. Weakly supervised, produces saliency maps. The best-matched architecture to our problem |
| **Mirai** (Yala et al., *Science Translational Medicine* 2021) | Mammography risk model; its multi-view aggregation design is worth borrowing |
| **BiomedCLIP** (Microsoft) | Biomedical vision-language pretraining; gives an image encoder already aligned to text, useful for §6.5 |
| **MAM-CLIP** ([arXiv:2605.19359](https://arxiv.org/pdf/2605.19359)) | Vision-language pretraining on mammography atlases for BI-RADS classification |
| RSNA Screening Mammography Kaggle solutions | Practical high-resolution training recipes (ConvNeXt/EfficientNet at 1536px and above) |

### 5.4 Multiple-instance learning — the right framing for our unit

A breast is a **bag** of 2–5 images (CC + MLO, possibly several sessions). The label is on the bag.
That is textbook MIL, and it also solves the two-stream problem from §1 naturally.

| Model | Reference |
| --- | --- |
| **ABMIL** — attention-based MIL | Ilse et al. 2018, [arXiv:1802.04712](https://arxiv.org/abs/1802.04712) |
| **CLAM** — clustering-constrained attention MIL | Lu et al., *Nature Biomedical Engineering* 2021 |
| **TransMIL** — transformer-based correlated MIL | [arXiv:2106.00908](https://arxiv.org/abs/2106.00908) |
| Multi-task + multi-instance for ALNM | [PMC12177086](https://pmc.ncbi.nlm.nih.gov/articles/PMC12177086/) |

Attention weights are a free interpretability deliverable: they show whether the model attended to
the axilla or to the tumour, which is directly checkable against §1.

**Proposed architecture.** Two streams per breast — (a) a tumour patch from the inpainted green
contour, (b) the full MLO frame or an upper-outer axillary crop that actually contains the nodes —
encoded by a shared backbone, pooled by ABMIL attention, concatenated with the permitted tabular and
text features, then a small MLP head.

### 5.5 Radiomics as a strong, small-n-friendly alternative

PyRadiomics (van Griethuysen et al., *Cancer Research* 2017) on the contoured tumour, following the
§2.3 recipe: ICC filtering → univariate → Spearman → mRMR → LASSO → classical classifier. At n≈119
this often **beats** deep learning (0.759 vs 0.712 in that study) and every feature is nameable in a
report. Worth running as a parallel track, not an afterthought.

---

## 6. Candidate models — text and tabular side

### 6.1 The decisive local finding

> Moroz-Dubenco C, Andreica A. *Automated Classification of Romanian Mammography Reports.*
> **InnoComp 2025**, Cluj-Napoca, October 2025.
> [doi:10.1007/978-3-032-12478-4_14](https://doi.org/10.1007/978-3-032-12478-4_14)

**This paper is on our exact dataset, and its first author is the contact in our project notes.**
It defines two tasks on RDBMC free-text Romanian reports — healthy/benign/malignant, and BI-RADS
severity — and reports **TF-IDF + Random Forest at ~80% accuracy on diagnosis and ~73% on BI-RADS**.
English translations scored *slightly* higher than the Romanian originals, but the gap was small.

Three consequences, all of which save us weeks:

1. **TF-IDF + Random Forest is the established baseline on this text.** Start there, not with a
   transformer. It is also the number our teacher will compare against.
2. **The English translation columns are usable** and work at least as well — so we are not confined
   to the thin Romanian clinical-NLP ecosystem and can use well-supported English biomedical models.
3. There is a citable, local, same-dataset reference for the related-work section, and its author is
   reachable for the §3 open question.

### 6.2 Language models

**Romanian**

| Model | Note |
| --- | --- |
| [`dumitrescustefan/bert-base-romanian-cased-v1`](https://huggingface.co/dumitrescustefan/bert-base-romanian-cased-v1) | Romanian BERT ([arXiv:2009.08712](https://arxiv.org/abs/2009.08712)). The default Romanian encoder; the cased variant performs best |
| RoBERT-base/large (`readerbench/RoBERT-base`) | Alternative Romanian encoder ([arXiv:2112.12650](https://arxiv.org/abs/2112.12650)) |
| [`BSC-NLP4BIA/multiclinner-ro-procedure-bert-ro-cased`](https://huggingface.co/BSC-NLP4BIA/multiclinner-ro-procedure-bert-ro-cased) | Romanian BERT fine-tuned for clinical PROCEDURE NER (MultiClinAI shared task) |
| mBERT domain-adapted on Romanian biomedical text | [arXiv:2510.27552](https://arxiv.org/pdf/2510.27552); evaluated on **MoNERo**, the Romanian medical NER corpus |
| John Snow Labs `ner_clinical_bert_ro` | Clinical entity extraction, Romanian. **Licensed/commercial** — check terms before relying on it |

Note the gap: **there is no public Romanian *biomedical* BERT trained from scratch.** The closest
options are the adapted mBERT above, or fine-tuning Romanian BERT ourselves.

**English (viable because of the translation columns)**

| Model | Note |
| --- | --- |
| `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext` | formerly PubMedBERT; strong biomedical encoder |
| `emilyalsentzer/Bio_ClinicalBERT` | trained on MIMIC-III clinical notes |
| `UFNLP/gatortron-base` | large-scale clinical encoder |
| XLM-RoBERTa | multilingual; lets one model consume both language columns |

### 6.3 Rule-based and structured extraction — do this first

At n≈119 reports, a hand-built extractor is likely to beat a fine-tuned transformer, and it is
auditable, which matters for a clinical task.

| Tool | Use |
| --- | --- |
| **medspaCy** ([arXiv:2106.07799](https://arxiv.org/abs/2106.07799)) | Clinical NLP on spaCy. Ships **ConText**, the negation/uncertainty algorithm. This is the §4 negation fix |
| **NegEx / ConText** (Chapman et al. 2001) | The underlying algorithm; needs a Romanian trigger lexicon — *fără*, *nu se evidențiază*, *absent*, *în limite normale* |
| spaCy `EntityRuler` + regex | Pattern extraction for measurements: cortical thickness in mm, lesion size, BI-RADS score |
| **LLM structured extraction** (Claude/GPT with a JSON schema) | Zero-shot field extraction from the Romanian reports. No training data needed, handles phrasing variation, reads diacritics correctly. Validate against a hand-labelled sample of 30–50 reports |

Precedent for BI-RADS extraction from reports:
[Percha et al. 2011](https://web.stanford.edu/group/rubinlab/pubs/amiajnl-2011-000607.pdf) (regex,
>99% on density), [Clinical Radiology 2023](https://www.clinicalradiologyonline.net/article/S0009-9260(23)00423-3/abstract)
(>74% on category assignment), [PMC5108519](https://pmc.ncbi.nlm.nih.gov/articles/PMC5108519)
(extracted information used for decision support), and a 2026 study comparing
[GPT-4o, Claude 3 Opus and DeepSeek-R1 on BI-RADS 4 reports](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12784141/).

### 6.4 Tabular models

Permitted features: `Age`, `Breast composition`, `BI-RADS score`, all `Mass_*` descriptors (shape,
margin, localization), `Asymmetry_*`, `Isolated architectural distortion_*`, `Calcifications_*`,
`Postoperative cicatrices_*`, `Invasiveness`, `Nottingham classification_*`, `Hormone receptors_*`
(ER/PR/Ki67/HER2/E-cadherin/CK15), `TILS`, `Tumor cellularity`.

| Model | Verdict at n≈119 |
| --- | --- |
| L1/L2 logistic regression | **Start here.** Interpretable, nomogram-comparable, hard to overfit |
| Random Forest | Robust default; matches §6.1's baseline choice |
| XGBoost / LightGBM / CatBoost | Fine with shallow trees and heavy regularisation; tune by nested CV only |
| TabNet / FT-Transformer | **Avoid.** Deep tabular models need thousands of rows and will memorise this one |

Caveat worth stating in the report: `Nottingham classification_*` and `Hormone receptors_*` exist
only for biopsy-confirmed malignant cases, so using them *forces* the malignant-only cohort. That is
the right cohort anyway (see §7), but the two decisions are linked, not independent.

### 6.5 Fusion

Taxonomy from Cui et al. ([arXiv:2203.15588](https://arxiv.org/pdf/2203.15588)), a review of 34
image + non-image medical fusion works: operation-based, subspace-based, tensor-based, graph-based.
Broader context in the [multimodal biomedical scoping review](https://arxiv.org/html/2307.07362v3)
and the [radiology report generation survey](https://arxiv.org/abs/2405.12833v2) (*Medical Image
Analysis* 2025, 103:103627).

Practical ordering for our n:

1. **Late fusion** — train image, text and tabular models separately, then stack their probabilities
   with a logistic regression fitted *inside* the CV folds. Most robust, easiest to debug, and each
   branch is independently reportable.
2. **Feature-level concatenation** + a small MLP. §2.3 found this *better* than averaging
   probabilities, so test both rather than assuming.
3. **Cross-attention / co-attention.** Mention in future work. It will overfit at n≈119, and
   claiming otherwise would not survive a question from the lab.

---

## 7. What this research already changed

Four concrete design decisions, each traceable to a source above:

1. **Cohort = malignant breasts only (~119), with the all-448 run kept as an ablation.** §1 says the
   clinical question only arises once a tumour is found; §6.4 says the histopathology features only
   exist for malignant cases; §4 says the green contour becomes a catastrophic shortcut on a mixed
   cohort. The gap between the two runs quantifies how much of a naive setup's apparent skill is just
   malignancy detection.
2. **Do not crop to the tumour.** §1 route 1 and §2.1/§2.2 all require a field of view containing the
   axilla, and MLO views specifically. Two streams, not one crop.
3. **Realistic target is AUC 0.70–0.85.** §2.3 gives 0.712 / 0.759 / 0.846 on a comparable cohort
   with 43.3% prevalence. §2.1's 98% is patch-level-split inflated. Promising 95%+ would be a red
   flag, not an ambition.
4. **Text pipeline starts with TF-IDF + Random Forest on the English translations**, not a
   transformer — §6.1, on this exact dataset — with ConText negation handling and the §4 scrubber
   applied first.

And one number still gates everything: the count of adenopathy-positive breasts in `metadata.csv`.
Estimated 30–60 from the 43.3% prevalence in §2.3; it could be as low as 20. Repeated stratified
**group** cross-validation (5×5, grouped on the 4-digit patient id) with bootstrap confidence
intervals on AUC-PR is the only defensible evaluation at that scale. No single train/val/test number
anywhere in the report.

---

## 8. Reading order if time is short

1. Abel et al. 2022 (§2.1) — the comparable task, and a lesson in how leakage inflates results
2. Moroz-Dubenco & Andreica 2025 (§6.1) — our dataset, our baseline, local author
3. PMC11671510 (§2.3) — the realistic performance band and the fusion recipe
4. npj Digital Medicine 2025 (§2.2) — full-breast + clinical fusion, and the clinical payoff
5. *A practical approach to imaging the axilla* (§2.4) — the radiology background behind §1
