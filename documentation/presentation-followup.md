# What the stage-4 presentation asked for, and what measuring it returned

Four observations came out of the stage-4 presentation. Three are changes to try, one is a change
to how results are shown. This document records what each one turned into, what it measured and
what was adopted. Every comparison is paired over the same 25 folds as the rest of the project,
because at 114 breasts the fold-to-fold spread is larger than any effect measured here.

| Observation | What it became | Verdict |
| ----------- | -------------- | ------- |
| try bicubic resizing, for the noise level | a four-filter screen at both resize stages | the ringing is real and the frozen probe prefers bicubic, but the trained branch does not; LANCZOS kept |
| a better model from a smarter embedding | DINOv2, three Romanian text encoders, feature-level fusion | all four neural embeddings lose; feature-level fusion matches late fusion at p = 0.87 |
| it looks at the axilla when it should read the tumour | a tissue-controlled saliency test plus a coded-tumour branch | confirmed, and the tumour has less in it than expected |
| show results as graphs, not just numbers | a figure module rendering from the committed artifacts | eleven figures, all reproducible from `artifacts/` |

**Nothing in the adopted pipeline changed.** That is the honest summary of three of the four, and
it is worth saying at the top rather than at the end: the headline stays at PR-AUC 0.768 from
`mean` fusion over the 768px ResNet-50 branch and the TF-IDF text branch. What did change is what
is known about the model, and the saliency result in §3 is the one a reader should take away.

## 1. Resampling and noise

The pipeline resizes twice: the original mammogram of about 3300x4100 down to a 1024px cache, then
the cache down to the 768px model input. The first used LANCZOS and the second bilinear. The
suggestion applies to both, so both were tested.

### The filters differ at the pixel level, and in the expected direction

A windowed-sinc kernel like LANCZOS keeps the most high-frequency contrast and pays for it with
ringing, a bright overshoot and a dark undershoot at every strong edge. In a mammogram that means
the skin line and the pectoral border, and the Grad-CAM overlays already showed those artefacts.
Ringing is measurable without a model: an area average is bounded by the values it averages, so
any pixel falling outside the local range of a box-downsampled image of the same size is overshoot
the filter invented.

| Cache filter | Ringing | Immerkaer noise sigma |
| ------------ | ------- | --------------------- |
| LANCZOS (was adopted) | 3.54% | 2.18 |
| **bicubic** | **1.78%** | 1.85 |
| bilinear | 0.17% | 1.32 |
| box (reference) | 0.00% | 2.61 |

Box scores exactly zero, which is the check that the measure is right rather than a number that
happens to look plausible. Bicubic halves the ringing of LANCZOS.

The noise sigma column disagrees with the ringing column and should not be quoted on its own. On a
downsampled image the Immerkaer estimator sums noise, aliasing and surviving detail and cannot
separate them: box rings zero yet scores the highest sigma of the four, because a flat box kernel
has poor stopband attenuation and folds high frequencies back down as aliasing. Reading the sigma
alone would have ranked bilinear best and box worst, the reverse of the ringing result.

### Whether the classifier notices

Each cache was screened with the frozen ResNet-50 probe at 768px, one forward pass per arm, scored
on the 25 folds and compared to the adopted arm paired. The probe is the right screen here: it is
minutes rather than 45, it is deterministic, and it already beats the trained head at every
resolution, so an arm that cannot move the probe will not be rescued by training a head on it.

| Arm (cache filter / input filter) | PR-AUC | vs adopted | Folds better | p |
| --------------------------------- | ------ | ---------- | ------------ | - |
| LANCZOS / bilinear (adopted) | 0.670 | | | |
| **bicubic / bilinear** | **0.680** | **+0.0105** | **17/25** | **0.0088** |
| bilinear / bilinear | 0.672 | +0.0018 | 12/25 | 0.96 |
| box / bilinear | 0.655 | -0.0152 | 11/25 | 0.071 |
| LANCZOS / bicubic | 0.669 | -0.0013 | 13/25 | 0.75 |
| bicubic / bicubic | 0.662 | -0.0075 | 12/25 | 0.46 |

The adopted arm reproduced its documented 0.670 exactly, which is what makes the other rows
readable.

**Bicubic helps, and only at the first resize.** Changing the input-stage filter does nothing in
either direction, which fits the ringing measurement: the 4100 to 1024 step is where ringing is
generated, and 1024 to 768 is a mild reduction with little to overshoot.

**Two reasons to hold the result lightly.** Five arms were compared against one baseline, so a
Bonferroni threshold is 0.01 and p = 0.0088 only just clears it. More importantly the effect is
+0.0105, and this cohort's own measured selection optimism is +0.023, which is twice as large. By
the rule that refused a +0.021 calibration gain at p = 0.35 and ConvNeXt's 0.0013 lead at p = 0.979,
a probe-level effect this size is a reason to run the confirmation, not a reason to claim a gain.

### The trained branch does not confirm it

The confirmation ran the adopted configuration unchanged apart from the cache it reads: ResNet-50,
30 epochs, `--trainable-blocks 0`, 768px input, batch 8, the same 25 folds.

| ResNet-50, 30 epochs, 768px | ROC-AUC | PR-AUC |
| --------------------------- | ------- | ------ |
| LANCZOS cache (adopted) | 0.645 | 0.605 |
| bicubic cache | 0.643 | 0.603 |

Paired: **-0.0022 PR-AUC, better on 9 of 25 folds, p = 0.94**. Nothing.

**LANCZOS is kept.** Not because bicubic is worse, which the test cannot say either, but because
the two are indistinguishable for the branch that is actually deployed and the project does not
change an adopted pipeline on an unresolvable difference.

The disagreement between the two measurements is the interesting part, and it has a plausible
cause worth stating as plausible rather than established. The probe sees one deterministic forward
pass through the evaluation transform, so the cache's pixels reach the backbone almost untouched.
The trained head sees 30 epochs of `RandomResizedCrop`, small affine jitter and brightness and
contrast jitter, and the crop resamples the image a second time. Augmentation plausibly overwrites
a 1.8-point difference in the fraction of ringing pixels. If that reading is right, the suggestion
was sound and the pipeline it was aimed at had already absorbed the problem.

This is also a methodological result for the project. The frozen probe has been used all stage as a
cheap screen on the assumption that it predicts the trained branch, and it beat the trained head at
every resolution. Here it moved by +0.0105 at p = 0.0088 while the trained branch moved by -0.002
at p = 0.94. **A probe-level gain is a reason to run the confirmation, not a substitute for it.**

## 2. A smarter embedding

Both branches use the oldest representation available for their modality: ImageNet-supervised
ResNet-50 features for the images, TF-IDF for the text. Three replacements were tested, each as a
drop-in frozen feature matrix scored by the same probe over the same folds.

### Neural text encoders lose to TF-IDF, three times over

| Text representation | PR-AUC | vs TF-IDF | Folds better | p |
| ------------------- | ------ | --------- | ------------ | - |
| **TF-IDF (adopted)** | **0.700** | | | |
| multilingual E5 base | 0.637 | -0.064 | 7/25 | 0.0067 |
| Romanian BERT | 0.613 | -0.088 | 4/25 | 0.0002 |
| multilingual MiniLM | 0.611 | -0.089 | 3/25 | < 0.0001 |

All three lose and all three lose significantly. Three things plausibly explain it, and the
cohort cannot separate them. The reports are short, a median of 39 words. The discriminative signal
is specific lexical tokens, measurements and phrases such as *contur spiculat*, which TF-IDF
represents directly and a mean-pooled sentence vector averages away. And 114 breasts is too few to
fit a classifier over 768 dense dimensions when 429 sparse interpretable ones are available.

### DINOv2 loses to ImageNet features

| Image representation | PR-AUC | vs ResNet-50 | Folds better | p |
| -------------------- | ------ | ------------ | ------------ | - |
| **ImageNet ResNet-50, 2048d (adopted)** | **0.670** | | | |
| DINOv2 base, 1536d | 0.617 | -0.053 | 8/25 | 0.055 |

Not significant at 0.05, but the direction is clear and nothing suggests pursuing it. One
difference is recorded rather than buried: DINOv2's patch is 14px, so a 768px input is not a whole
number of patches and the arm ran at 756px. That is 1.6% smaller than the adopted branch, far below
the resolution effects this project has measured, where doubling 384 to 768 was worth +0.055.

### Feature-level fusion is the one open case

`adenopathy-research.md` §6.5 recommends concatenating the image embedding with the text features
rather than averaging two probabilities, and reports that the reference study found it better. The
project had only ever averaged probabilities. It is now built and measured.

Two versions were run, and the difference between them is itself a result. The first fits one
TF-IDF vectoriser on all 114 breasts. No labels leak, but the vocabulary and the IDF weights see
the test rows, and the adopted text branch gets no such advantage. The second refits the vectoriser
inside every training split, which is the only version comparable with anything else in this
project. A frozen sentence encoder fits nothing at all, so its rows are already leak-free and only
the TF-IDF arm needed refitting.

| Concatenated branch | PR-AUC | vs text alone | Folds better | p |
| ------------------- | ------ | ------------- | ------------ | - |
| text alone, in-fold | 0.693 | | | |
| **ResNet-50 ++ TF-IDF, in-fold** | **0.777** | **+0.084** | **18/25** | **0.014** |
| ResNet-50 ++ E5 | 0.756 | +0.064 | 17/25 | 0.014 |
| DINOv2 ++ TF-IDF, in-fold | 0.755 | +0.063 | 15/25 | 0.085 |
| DINOv2 ++ E5 | 0.713 | +0.020 | 14/25 | 0.51 |

Beating text alone is not the claim worth testing, because the adopted pipeline already does that.
The claim is whether concatenating features beats averaging probabilities:

| | PR-AUC |
| --- | ------ |
| late fusion, mean of two probabilities (adopted) | 0.768 |
| feature-level concatenation, in-fold | 0.777 |
| paired difference | **+0.0086, better on 13 of 25 folds, p = 0.87** |

**Feature-level fusion matches late fusion and does not beat it.** The reference study's advantage
does not reproduce here. A +0.009 difference of means that wins on 13 folds out of 25 is exactly
the case the project's paired rule exists for, and the means alone would have waved it through.

One number worth keeping from this. Fitting the vectoriser on all 114 breasts rather than inside
each fold is worth **+0.010 PR-AUC**. That is not a label leak and it would be easy to defend as
harmless, yet it is the same size as the entire bicubic effect in §1 and half the measured
selection optimism. Transduction on this cohort buys about as much as the improvements being
chased.

Late fusion is kept, on the grounds it was chosen for: it fits nothing, it needs no joint feature
matrix at inference, and it now has a measured equal that offers no reason to switch.

## 3. Does the model look at the tumour?

The observation from the presentation was that the branch appears to hunt the axilla, when a
clinician judges nodal status from the primary tumour and the written report. Stage 4 had already
measured the first half of that: positives put more CAM mass in the axillary corner than negatives,
0.390 against 0.327, Mann-Whitney p = 0.014. What was missing was the other half, whether the
attention goes anywhere near the tumour. RDBMC codes `Mass_Localization` per lesion, so it can be
tested rather than argued.

### The test

Only the vertical component of a quadrant code projects into an MLO view, because inner and outer
are not separable in a single oblique projection. So each breast is labelled upper, lower, mixed or
unlocalised from its lesion rows, conservatively: a breast counts as upper only if none of its
lesions sits low. That gives 75 upper and 14 lower MLO images. Prevalence is flat across the two
groups, 38.7% against 42.9%, so the annotation is not a disguised label. The statistic is the share
of the breast's CAM mass in its upper half, with the chest-wall third excluded from both halves so
that a map piled onto the axilla cannot drive the result.

### Three findings, and the middle one is the control

| Measurement | Result |
| ----------- | ------ |
| CAM mass in the axillary corner, positives against negatives | 0.390 against 0.327, p = 0.014 |
| CAM upper share against tissue upper share, MLO | 0.678 against 0.540, excess +0.138 on 99 of 114 images, p = 3.2e-15 |
| CAM upper share, tumour coded upper against coded lower | 0.686 against 0.655, p = 0.51 |

The control matters. An MLO view is not symmetric top to bottom, so a saliency map that merely
followed tissue would already score above 0.5 and the raw upper share would prove nothing. Against
the tissue it is looking at, the branch sits +0.138 higher, on 99 of 114 MLO images.

**The observation from the presentation is correct, and now measured.** The branch looks up and
toward the chest wall, further up than the tissue distribution explains, and where it looks is
unrelated to where the tumour actually is. The tumour test is underpowered, 14 lower-coded images
can only reveal a large effect, so it is weak evidence rather than a refutation. The two groups
differ by 0.031 on a scale where the branch's own deviation from tissue is 0.138.

### Giving it the tumour directly does not help either

If the tumour is where the answer should be, the coded tumour description is the cheapest possible
way to supply it: BI-RADS, breast composition, mass shape, margin and quadrant, plus age. These are
mammographic descriptions of the primary tumour, written before any nodal specimen existed. The
adenopathy label lives in `Mass_Associated features`, which never enters a feature here. One
borderline case is recorded rather than hidden: a single cohort breast has its mass localised to
the axilla, and it is a negative.

| Branch | PR-AUC | vs text alone | Folds better | p |
| ------ | ------ | ------------- | ------------ | - |
| coded tumour description alone | 0.476 | | | |
| text + coded tumour | 0.576 | -0.117 | 7/25 | 0.0007 |
| text + image (adopted) | 0.768 | +0.076 | 23/25 | < 0.0001 |
| text + image + coded tumour | 0.639 | -0.053 | 9/25 | 0.059 |

The branch scores ROC-AUC 0.551 on its own, against a calibrated null of 0.513. Adding it to the
adopted pipeline costs 0.117 PR-AUC. It is rejected.

That result is worth more than its sign. The structured description of the tumour, as the
radiologist coded it, carries almost no nodal signal in this cohort, and the in-sample coefficients
point at mass shape and a `dispersed` localisation rather than at BI-RADS or spiculation, with
spiculated margin carrying a negative weight where clinical expectation says positive. So "look at
the tumour instead of the axilla" is right about what the model is doing and does not by itself
supply a better model. Whatever the text branch is reading, it is not recoverable from the coded
fields describing the same examination.

## 4. Showing results as graphs

`python -m src.figures` renders every figure from the committed artifacts, so a figure that
disagrees with the report is a bug with a traceback rather than a stale export. matplotlib was not
previously installed on the cluster box; it is now in `requirements.txt`.

| Figure | What it shows |
| ------ | ------------- |
| `branches_per_fold.png` | all 25 folds per branch, with chance drawn as prevalence and as the calibrated null |
| `paired_delta_fusion_vs_text.png` | the research question: fusion minus text on each shared fold |
| `roc_pr_curves.png` | ROC and precision-recall, one curve per repeat with the mean on top |
| `calibration.png` | reliability of each branch, which is what `mean` fusion depends on |
| `confusion_matrix.png` | the adopted pipeline at threshold 0.5 against a constant-negative predictor |
| `resolution_ladder.png` | the 384 to 768 to 1536px ladder and where it turns over |
| `cohort.png` | the 114 breasts and the exclusions that produced them |
| `where_the_branch_looks.png` | the three saliency measurements of §3 |
| `text_embeddings.png` | TF-IDF against the three neural encoders |
| `fusion_strategies.png` | concatenating features against averaging probabilities |

Two choices in there are deliberate. Fold distributions are drawn as points rather than bars,
because the means differ by less than the spread and a bar chart of means is the visual form of the
mistake the whole stage was built to avoid. And the paired delta gets a figure of its own, because
it is the only view in which the result is visible at all: fusion and text differ by 0.076 in the
mean against a fold sd of 0.11, so the unpaired view suggests nothing is there while the paired
view shows 23 of 25 folds above zero.

Patient images stay out of the repository. The Grad-CAM overlays are mammograms and are written
only to a directory passed on the command line, never committed; every figure here is metrics.
