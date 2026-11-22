# Stage 4: improving the intelligent algorithm

This document answers the stage-4 brief: what was changed to improve the model, how each change was
measured, how the resulting models compare on performance, cost and transparency, and which model is
carried into the application at stage 5.

The task is the one defined in report §5: predict **axillary adenopathy** at breast level from a
mammogram of a breast with a known malignant tumour, plus the Romanian radiology report. Binary, no
segmentation. The cohort is 114 breasts over 110 patients, 43 positive (37.7% prevalence), all from
the RDBMC dense collection.

Two notes on scope before the results.

First, a fair amount of the work the brief asks for was done while stage 3 was being built, not
after it, because the first image branch was broken and diagnosing it required exactly this
sequence of controlled experiments. Rather than re-run it under a new heading, this document
reorganises that evidence against the stage-4 criteria and marks clearly what is new here. The
reference point for "before" is the first configuration that worked end to end: ResNet-50 linear
probe at 384 px, batch 16, 30 epochs, fused with the text branch by averaging. Section 8 compares
against it directly.

Second, the last experiment to finish was the one that changed the conclusion: pushing the input to
1536 px makes the image branch significantly *worse*, not better, which closes a question §5.4 had
left open and redirects the planned work in §10.

## 1. Summary of the changes

Every row is measured on the same 25 evaluations (5 x 5 repeated `StratifiedGroupKFold`), compared
**paired over the shared folds** with a Wilcoxon signed-rank test. Deltas are in PR-AUC unless
stated.

| # | Change | Kind | Effect | p |
| --- | --- | --- | --- | --- |
| 1 | Stop frozen BatchNorm layers from updating their running statistics | correctness fix | 0.458 -> 0.598 ROC-AUC | n/a, a bug |
| 2 | Training length 15 -> 30 epochs | hyperparameter | +0.017, better on 18/25 folds | 0.012 |
| 3 | Training length 30 -> 60 epochs (rejected) | hyperparameter | +0.003 | 0.40 |
| 4 | Backbone: ResNet-50 vs ConvNeXt-Tiny vs EfficientNetV2-S | architecture | not separable, 0.0013 spread on the top two | 0.24 to 0.98 |
| 5 | Input resolution 384 -> 768 px | preprocessing | **+0.053** (+0.055 with the batch confound removed) | 0.007 |
| 6 | Batch size 16 -> 8 at fixed resolution (control for #5) | hyperparameter | -0.002 | 0.40 |
| 7 | Late fusion of the text and image branches by averaging | ensembling | **+0.076 over text alone**, better on 23/25 folds | <0.001 |
| 8 | Late fusion by a stacked logistic regression | ensembling | +0.034, better on 17/25 folds | 0.007 |
| 9 | Input resolution 768 -> 1536 px (rejected) | preprocessing | **-0.073**, worse on 22/25 folds | 0.0001 |
| 10 | Batch size 8 -> 4 at 768 px (control for #9) | hyperparameter | +0.001 | 0.72 |
| 11 | Max pooling instead of average, at 1536 px (rejected) | architecture | -0.059 | 0.0002 |
| 12 | Frozen-feature probe instead of the trained head | architecture | +0.065 **as a branch**, +0.004 fused | 0.009 / 0.98 |
| 13 | Platt calibration of the probe, fitted in-fold | ensembling | +0.097 over text, +0.021 over the adopted pipeline | 0.001 / **0.35** |
| 14 | Hyperparameter search of the text branch, nested CV (rejected) | hyperparameter | **-0.008** against settings never searched | 0.26 |
| 15 | The same search scored on the reported folds | *measurement of bias* | +0.015, of which **+0.023 is selection optimism** | |
| 16 | Grad-CAM on the adopted image branch | explainability | positives put more CAM mass on the axillary corner than negatives | 0.014 |

Changes 1, 2, 5 and 7 are adopted. 3, 6, 9, 10 and 11 are rejected on the evidence above. 4 is
reported as a negative result, and the backbone is chosen on a different criterion (§5.3). 8 is kept
in the table but not quoted as the headline (§5.8).

Changes 9 to 13 are the arc of this stage and they are worth reading as one. Resolution had been the
project's most reliable lever through two stages; 1536 px shows it has a ceiling between 768 and
1536 px (9), the batch size is not responsible (10), and the pooling explanation we first offered for
that ceiling is wrong (11). The same experiments found a significantly better image branch (12) whose
advantage the adopted combiner cannot use, and calibrating it in-fold (13) recovers that advantage
against text alone, raising the project's central result from +0.076 to +0.097 PR-AUC, while still
not measurably beating the adopted pipeline end to end. Four of the five are negative results, and
they are the most informative part of the stage.

Changes 12 and 13 are **not adopted**, and §5.4 gives the reasoning: the calibrated pipeline measures
0.021 higher at p = 0.35, and promoting it would mean selecting on a margin this cohort cannot
resolve. Change 14 is not adopted either, for the stronger reason that it is not an improvement at
all. Change 15 is not a change but a measurement, and it is arguably the most useful thing in this
table: it puts a number on the bias §9 could previously only argue about.

The single most important methodological point: **nothing here is decided by comparing means.** The
fold-to-fold standard deviation is around 0.11 PR-AUC, so differences of 0.02 are invisible to a
comparison of means and the means would have given the wrong answer on the epoch count, on the
backbone, and on whether the batch size mattered. The folds are identical by construction across
runs, so every configuration can be compared per fold instead, and that is what the p-values above
are.

Chance is also not 0.5. Running the whole harness over 20 label shuffles gives a calibrated null of
**0.513 +/- 0.087** PR-AUC per fold, and claims about the image branch are made against that.

## 2. How the data is split

5 x 5 repeated `StratifiedGroupKFold`, grouped on a namespaced patient id, giving 25 train/test
evaluations per configuration.

- **Grouped on the patient**, so a patient's left and right breast cannot land on opposite sides of
  the split. Without this the axilla's ipsilateral anatomy would leak between train and test.
- **Stratified on the label**, because at 43 positives a random 5-way split can easily produce a
  fold with 4 positives in it.
- **Repeated five times** under different shuffles, so the reported spread includes split variance
  and not only model variance.
- Per fold this is roughly 91 train and 23 test breasts, or 114 train and 28 test images.

There is **no separate validation split**, and this is deliberate rather than an oversight. At 114
breasts, carving out a third partition would leave about 17 breasts to select on, which is less
reliable than the choice it would be informing. Instead no per-run model selection happens at all:
training runs for a fixed number of epochs and the final weights are used, with no best-checkpoint
picking. The epoch count itself was fixed once, globally, by the sweep in §5.2.

The honest cost of that design is stated in §9: the global choices (epochs, resolution, backbone)
were made by looking at the same 25 folds that are reported, so the headline figures carry some
selection optimism. The amount is small, because only four such choices were made and each was
decided on a pre-stated criterion, but it is not zero.

This also fixes a defect in the stage-2 pipeline, which split at image level without patient
grouping; report §4.5 carries the correction, and about half of that stage's test images shared an
inferred patient with its training set.

## 3. Metrics

**PR-AUC leads, ROC-AUC second.** At 37.7% prevalence, a model that predicts "negative" for
everything already scores 0.623 accuracy, so accuracy cannot distinguish a working model from a
degenerate one and is reported only for completeness. Both headline metrics are threshold-free,
which matters because the predicted probabilities are poorly spread (§7).

Also reported: accuracy, precision, recall and F1 at a 0.5 threshold, the number of folds above the
calibrated null, and the paired p-value against whatever the comparison is.

**Pooling.** Models train per image and are scored **per breast**, by averaging the two views'
probabilities. Scoring per image would let the 28 two-view breasts count twice and would change the
prevalence the metrics are read against.

## 4. Hyperparameters

Image branch, as adopted:

| Hyperparameter | Value | Why |
| --- | --- | --- |
| Backbone | ResNet-50, ImageNet weights | §5.3 |
| Trainable blocks | 0 (linear probe) | 114 training images per fold; also the only like-for-like setting across backbones, since unfreezing one block releases 63.7% of ResNet-50 against 1.6% of EfficientNetV2-S |
| Head | `Dropout(0.3)` then `Linear(2048, 2)` | 4,098 trainable parameters |
| Optimiser | AdamW, weight decay 0.01 | |
| Learning rate | 3e-4, cosine annealed over the full schedule | Higher than stage 2's 3e-5 because only the head is being learned, not adapted |
| Epochs | 30 | §5.2 |
| Batch size | 8 at 768 px, 16 at 384 px | 8 GB of GPU memory; the confound this creates is controlled in §5.4 |
| Loss | Cross-entropy, **class-weighted** by inverse frequency | 37.7% prevalence; see §5.9 |
| Input | 768 px square, cached at 1024 px | §5.4 |
| Seed | 42, fixing folds, initialisation and the augmentation stream | |

Text branch, as adopted:

| Hyperparameter | Value |
| --- | --- |
| Features | TF-IDF, `min_df=2`, `max_df=0.9`, unigrams and bigrams, 883 features on this cohort |
| Classifier | Logistic regression, `C=1.0`, `class_weight="balanced"` |
| Input | Report text with every sentence mentioning the nodes removed, replaced by an empty marker so that neither a redaction token nor the count of removed sentences is learnable |

Preprocessing, which turned out to matter more than any of the above:

- Laterality standardised by flipping right breasts, so the chest wall is always on the same image
  edge and the axilla is in a consistent place.
- Background cropped to the breast's bounding box before resizing, so tissue keeps a far larger
  share of the output pixels.
- Intensity windowed on the 1st and 99th percentiles.
- Grayscale expanded to three channels and normalised with ImageNet statistics.

Augmentation (training only; evaluation is a deterministic resize):

| Transform | Parameters |
| --- | --- |
| `RandomResizedCrop` | scale 0.85 to 1.0, aspect ratio 0.95 to 1.05 |
| `RandomAffine` | rotation +/- 8 degrees, translation 3% |
| `ColorJitter` | brightness 0.12, contrast 0.12 |
| Horizontal flip | **not used** |

The flip is omitted on purpose. Laterality standardisation has already put every breast in the same
orientation, so flipping would undo it and reintroduce the problem the standardisation solves. This
is the opposite of the stage-2 pipeline, where flipping was safe because nothing there depended on
anatomical side. Rotation and translation stay small because mammographic positioning is itself
standardised, so large geometric jitter would produce images that do not occur.

## 5. The improvements, one at a time

### 5.1 A correctness fix that had to come first

The image branch scored 0.42 to 0.46 ROC-AUC for some time, below the calibrated null, and this was
initially read as undertraining. It was a bug. Setting `requires_grad=False` freezes a BatchNorm
layer's *parameters*, but `running_mean` and `running_var` are buffers, not parameters, and they keep
updating under `model.train()`. The "frozen" trunk was therefore drifting away from its pretrained
statistics on batches of 8 to 16 mammograms.

Fixing it (putting normalisation layers that hold running statistics into `eval()` mode while leaving
the head in `train()`) moved ResNet-50 from 0.458 to 0.598 ROC-AUC over the same 25 folds at 60
epochs, and to 0.593 at the adopted 30.

Two things are worth keeping from this. The bug is architecture-dependent: ResNet-50 and
EfficientNetV2-S use BatchNorm, while ConvNeXt-Tiny uses LayerNorm, which holds no running
statistics and was never affected. And it was found by disagreement between two routes to the same
model: a scikit-learn logistic regression on the same frozen features reached 0.630 while the trained
head sat at 0.42, and since those are mathematically the same model they had to agree within noise.
That probe is now kept as a permanent control rather than as a reported baseline, to be re-run after
any change to the training loop or the preprocessing.

No tuning result from before this fix is quoted anywhere; those runs are archived separately and
marked invalid.

### 5.2 Training length

With the trunk genuinely frozen, the head is 4,098 parameters against about 114 training images, so
the risk inverts from undertraining to overfitting and the epoch count had to be re-measured.

| ResNet-50, 384 px, 25 folds | ROC-AUC | PR-AUC | Folds below 0.5 | Wall clock |
| --- | --- | --- | --- | --- |
| 15 epochs | 0.580 +/- 0.127 | 0.535 +/- 0.111 | 7 / 25 | 12 min 16 s |
| **30 epochs** (adopted) | 0.593 +/- 0.116 | 0.552 +/- 0.117 | 4 / 25 | 23 min 26 s |
| 60 epochs | 0.598 +/- 0.116 | 0.555 +/- 0.119 | 5 / 25 | 46 min 19 s |

The spread across all three is 0.018 ROC-AUC, about a fifth of the fold standard deviation, so the
means alone justify nothing. Paired: 15 to 30 is a real if small gain (+0.017 PR-AUC, better on 18 of
25 folds, p = 0.012), while 30 to 60 is indistinguishable from zero (+0.003, p = 0.40) for double the
compute. 30 epochs is adopted and no overfitting appears beyond it.

### 5.3 Architecture

Three ImageNet backbones, identical protocol, identical folds, head only.

| 384 px, 30 epochs, 25 folds | ROC-AUC | PR-AUC | Folds above null | p vs null |
| --- | --- | --- | --- | --- |
| **ResNet-50** (adopted) | **0.593 +/- 0.116** | 0.552 +/- 0.117 | 19 / 25 | **0.004** |
| ConvNeXt-Tiny | 0.571 +/- 0.137 | 0.553 +/- 0.127 | 18 / 25 | 0.025 |
| EfficientNetV2-S | 0.559 +/- 0.105 | 0.517 +/- 0.111 | 18 / 25 | 0.055 |

The architectures are **not distinguishable from one another**. Every pairwise paired test is
non-significant (p = 0.24 to 0.98) except EfficientNetV2-S against ResNet-50 on PR-AUC, which is
marginal at p = 0.042. ConvNeXt-Tiny's PR-AUC lead over ResNet-50 is 0.0013, which no protocol at
this sample size can resolve.

This is a negative result and it is useful as one: at 114 breasts, swapping ImageNet backbones is not
where the gains are, and a report claiming otherwise would be reading noise. ResNet-50 is adopted on
a criterion that cannot be confused with its fusion performance, namely that it is the one backbone
clearly above the calibrated null (p = 0.004). Choosing on the 0.0013 margin instead would have
picked the backbone *less* clearly above chance.

The fusion result is checked against this uncertainty in §5.8: it holds with all three backbones.

### 5.4 Input resolution, and the confound that nearly got through

Raising the input from 384 to 768 px, with everything else held, is the largest single improvement
found at this stage.

| ResNet-50, 30 epochs, 25 folds | ROC-AUC | PR-AUC | Folds above null | Wall clock |
| --- | --- | --- | --- | --- |
| 384 px, batch 16 | 0.593 +/- 0.116 | 0.552 +/- 0.117 | 19 / 25 | 23 min 26 s |
| **768 px, batch 8** (adopted) | **0.645 +/- 0.109** | **0.605 +/- 0.119** | **21 / 25** | 45 min 25 s |

Paired over the shared folds: +0.052 ROC-AUC and +0.053 PR-AUC, better on 18 of 25 folds
(p = 0.012 and p = 0.007). The branch moves from clearing the null at p = 0.004 to clearing it at
p = 0.0001.

That claim was not available from those two rows alone. 768 px is four times the activations and did
not fit in 8 GB at batch 16, so the 768 px run used batch 8: resolution and batch size moved
together, and a smaller batch means more and noisier gradient steps, which can act as regularisation
on 114 training images. A third run at 384 px and batch 8 separates them.

| Change, other factor held fixed | delta ROC-AUC | delta PR-AUC | p |
| --- | --- | --- | --- |
| Batch 16 -> 8, at 384 px | -0.008 | -0.002 | 0.28 / 0.40 |
| **384 -> 768 px, at batch 8** | **+0.059** | **+0.055** | **0.006 / 0.010** |

The batch size contributes nothing, slightly negative and far from significance, so the whole gain is
resolution, and the batch change had been marginally masking it. The rule this establishes for the
project: **any run that lowers the batch size to fit a larger input owes this control**, which is why
the 1536 px experiment below ships with a 768 px batch-4 run beside it.

This is the same conclusion report §4.7 reached independently at stage 2 by a different route, where
38% of annotated lesions were smaller than a single ViT patch at 224 px input. Two tasks, two
architectures, two kinds of evidence, one answer: up to 768 px, whole-image downsampling is this
project's binding constraint, ahead of model capacity and ahead of cohort size.

The qualifier in that sentence is new, and the next subsection is why.

#### Where the resolution curve turns over

The obvious next step was 1536 px, and the obvious expectation was more of the same. It is the
opposite. 1536 px needs batch 4 to fit in 8 GB, so by the rule just established it was run with a
768 px batch-4 control beside it.

| ResNet-50, 30 epochs, 25 folds | ROC-AUC | PR-AUC | Accuracy | Recall | Wall clock |
| --- | --- | --- | --- | --- | --- |
| 384 px, batch 16 | 0.593 +/- 0.116 | 0.552 +/- 0.117 | 0.589 | 0.429 | 23 min |
| **768 px, batch 8** (adopted) | **0.645 +/- 0.109** | **0.605 +/- 0.119** | 0.635 | 0.387 | 45 min |
| 768 px, batch 4 (control) | 0.648 +/- 0.108 | 0.607 +/- 0.115 | 0.655 | 0.303 | 44 min |
| 1536 px, batch 4 | 0.575 +/- 0.117 | 0.534 +/- 0.126 | 0.617 | 0.125 | 2 h 42 min |

Decomposed paired over the shared folds:

| Change, other factor held fixed | delta ROC-AUC | delta PR-AUC | Folds better | p |
| --- | --- | --- | --- | --- |
| Batch 8 -> 4, at 768 px | +0.003 | +0.001 | 11/25, 12/25 | 0.88 / 0.72 |
| **768 -> 1536 px, at batch 4** | **-0.072** | **-0.073** | **2/25, 3/25** | **0.00004 / 0.0001** |

The batch size again contributes nothing, so the loss is entirely resolution. It is also larger than
the 384 to 768 gain and far more consistent: 1536 px is worse on 22 of 25 folds, where the gain at
768 px was better on 18 of 25.

Two further readings confirm the branch is not merely weaker at 1536 px but degenerate. Against the
calibrated null on PR-AUC, the project's primary metric, 768 px sits above it on 20 of 25 folds
(p = 0.0012) while 1536 px sits above it on 13 of 25 (p = 0.46), which is indistinguishable from
chance. And recall falls monotonically as resolution rises, 0.429 at 384 px, 0.387 at 768 px, 0.303
at 768 px with batch 4, and 0.125 at 1536 px, while accuracy at 1536 px (0.617) lands just under what
a constant "negative" predictor scores (0.623). At 1536 px the model has largely stopped predicting
the positive class at all.

**A hypothesis, and the experiment that killed it.** ResNet-50 downsamples by 32, so its final
feature map is 12 x 12 at 384 px, 24 x 24 at 768 px and 48 x 48 at 1536 px, which is 144, 576 and
2304 positions, and the model sees that map only after global average pooling. The natural
explanation was dilution: raising resolution gives the convolutional stack finer detail but also
averages it over more positions, so past some size a finding occupying a small part of the breast is
washed out faster than it is sharpened. That predicts max pooling, which keeps the strongest response
per channel and therefore cannot dilute, would not degrade the same way.

The test extracts the spatial map once per resolution and reduces it three ways in the same forward
pass, so that every variant sees bit-identical features, then scores each with the frozen-feature
probe:

| PR-AUC, frozen ResNet-50 features, 25 folds | 384 px | 768 px | 1536 px |
| --- | --- | --- | --- |
| Average pooling (2048-d) | 0.597 +/- 0.102 | **0.670 +/- 0.125** | 0.611 +/- 0.102 |
| Max pooling (2048-d) | 0.613 +/- 0.110 | 0.615 +/- 0.121 | 0.551 +/- 0.079 |
| Both concatenated (4096-d) | 0.605 +/- 0.107 | 0.660 +/- 0.130 | 0.591 +/- 0.103 |

The prediction fails in both directions. Max pooling is *worse* at the two resolutions that matter,
by 0.055 PR-AUC at 768 px (p = 0.005) and 0.059 at 1536 px (p = 0.0002), with only a marginal
non-significant edge at 384 px (+0.016, p = 0.28). And the 768 to 1536 px loss survives inside every
pooling scheme: -0.059 average (p = 0.014), -0.064 max (p = 0.004), -0.069 concatenated (p = 0.003).

**The degradation is in the representation, not in how it is reduced.** Whatever ImageNet features
encode at 48 x 48 is less useful for this task than what they encode at 24 x 24, and no choice of
pooling recovers it. The measured result stands with its mechanism narrowed rather than explained:
**768 px is the adopted input and the resolution ladder stops there.** What would still be worth
trying is a backbone trained at higher resolution, or tiling with a classifier per tile, neither of
which is the same claim as "change the pooling".

**The same experiment found a better image branch, which turned out not to help.** Across all three
resolutions the frozen-feature probe beats the trained head: 0.597 against 0.552 at 384 px, 0.670
against 0.605 at 768 px, 0.611 against 0.534 at 1536 px. So the 1536 px collapse is both
representational and optimisational, since the representation loses 0.059 where the head loses 0.073,
and a closed-form regularised fit is the better estimator at every resolution tried. Swapping it into
the fusion, on the same folds, nonetheless leaves the headline where it was:

| Combiner | Trained head (adopted) | Frozen probe | Δ, paired | p |
| --- | --- | --- | --- | --- |
| Image branch alone | 0.605 +/- 0.119 | **0.670 +/- 0.125** | +0.065 | 0.009 |
| **`mean`** | **0.768 +/- 0.082** | 0.763 +/- 0.107 | -0.005 | 0.63 |
| `stack_lr` | 0.727 +/- 0.107 | 0.772 +/- 0.121 | +0.045 | 0.090 |

A branch 0.065 better returns nothing through `mean` and most of its value through `stack_lr`, whose
gain over text rises from +0.034 to +0.079. This is §5.8's scale-invariance point arriving as a
measurement instead of a caveat: the probe is a logistic regression at `C = 0.01` with balanced class
weights, so its probabilities are on a flatter scale than a softmax head's, `mean` has no coefficient
with which to rescale them and `stack_lr` does. The caveat predicted this, which is some evidence it
is the right account.

Taking the probe's `stack_lr` at 0.772 would trade a result significant at p < 0.001 for one at
p = 0.022, on a branch swap only significant at p = 0.090. But the diagnosis names a fix, so the fix
was tried.

#### Calibrating the branch: the right repair, and still not enough

If the obstacle is two branches on different scales, repair the scale rather than the combiner. Platt
scaling is a logistic regression on the logit of the probe's probability, strictly monotone and so
unable to alter the branch's ranking. **Where it is fitted is the whole question.** Not on the test
fold, which is what makes `stack_lr_calibrated` transductive. Not on the probe's in-sample training
predictions either, since those are better separated than out-of-sample ones and would teach the
calibrator to be over-confident. So within each outer training split a second, patient-grouped
cross-validation supplies the probe's out-of-fold predictions there, and the calibrator is fitted on
those alone.

| Image branch at 768 px, same 25 folds | `mean` | `stack_lr` | Branch alone, ROC-AUC |
| --- | --- | --- | --- |
| Trained head (**adopted**) | **0.768 +/- 0.082** | 0.727 +/- 0.107 | 0.645 |
| Probe, uncalibrated | 0.763 +/- 0.107 | 0.772 +/- 0.121 | 0.6924 |
| Probe, **Platt** | **0.789 +/- 0.104** | 0.782 +/- 0.112 | 0.6924 |
| Probe, isotonic | 0.773 +/- 0.116 | 0.773 +/- 0.112 | 0.6818 |

Platt leaves the branch's ROC-AUC bit-identical at 0.6924, which is what a pure scale fix must do and
is the evidence nothing but the scale moved. Isotonic regression does not: monotone *non-decreasing*
on ~91 training breasts ties long runs of scores together and costs the branch real discrimination,
0.670 to 0.613 PR-AUC. Platt is used; isotonic is a trap worth recording.

**It works as predicted and still does not take the headline.** `mean` goes 0.763 to 0.789, and the
gap between `mean` and `stack_lr` closes, which is what the scale account says should happen. Against
text alone the gain rises from +0.076 to **+0.097 PR-AUC on 20 of 25 folds (p = 0.001)**, the largest
this project has measured without a transductive step. Against the adopted pipeline it is **+0.021 at
p = 0.35**, which 114 breasts cannot resolve.

So the quoted headline stays 0.768. Promoting 0.789 would mean selecting on a p = 0.35 margin, the
exact move this project refused when ConvNeXt-Tiny led by 0.0013 at p = 0.979 (§5.3); a rule that
only applies when it is free is not a rule. The defensible statement is narrower: a
better-motivated pipeline, built from the significantly better branch with the mechanically correct
scale fix, measures 0.021 higher and is indistinguishable from the adopted one at this sample size.
It is the first thing to test on a larger cohort.

A useful consequence is that the fusion result needs no re-running. Each earlier resolution step
moved the fused headline, but the adopted image branch did not change this time, so §5.8 stands as
measured.

A practical hazard was found while setting up the 1536 px run and is worth recording. The
preprocessing cache is keyed by size, and the dataset previously hardcoded the cache it read, so
asking for a 1536 px input while a 1024 px cache was on disk would have silently upsampled: the run
completes, the numbers look plausible, and the experiment measures nothing. The dataset now raises
rather than upsample, and the cache in use is printed at startup.

### 5.5 Regularisation

The model is 4,098 trainable parameters on roughly 114 images, so regularisation is doing real work.
What is in place, in rough order of how much it contributes:

- **Freezing the trunk.** This is the dominant regulariser. Only 0.017% of ResNet-50's parameters are
  trained; the alternative was tested at stage 3 and is not defensible at this sample size.
- **Dropout 0.3** before the linear head.
- **Weight decay 0.01** in AdamW.
- **Augmentation** as in §4, which is weaker than a natural-image recipe on purpose, because
  mammographic acquisition is standardised and the useful jitter is intensity rather than geometry.
- **Strong L2 in the scikit-learn control** (`StandardScaler` then `C=0.01`). With 2048 features and
  about 91 training breasts, anything weaker memorises. That this heavily regularised closed-form fit
  reaches 0.630 ROC-AUC where the SGD-trained head reaches 0.593 says something about which estimator
  suits this sample size, and it is an argument for the probe as a serious baseline rather than a
  defect in either route.

No separate ablation of dropout or weight decay was run. Given that the backbone comparison could
not resolve 0.0013 and the epoch sweep needed a paired test to resolve 0.017, an ablation of a single
regularisation constant at this sample size would almost certainly return "no detectable difference",
and the compute was spent on resolution instead, where the effect size is five times larger. This is
a deliberate allocation, not a gap.

### 5.6 Optimiser

AdamW with cosine annealing, for both the probe and the stage-2 model. AdamW rather than Adam for the
decoupled weight decay, which is the regularisation entry above. The learning rate is 3e-4, an order
of magnitude higher than the 3e-5 stage 2 used, because here only a fresh head is being learned from
scratch rather than pretrained weights being nudged.

No optimiser comparison was run, for the same reason as §5.5: the resolvable effects at this sample
size are larger than the difference between modern adaptive optimisers on a 4,098-parameter convex-ish
head.

### 5.7 Dimensionality

The image branch's representation is 2048-dimensional per image, against about 91 training breasts
per fold, so the dimensionality question is real. Two things address it:

- The linear head maps 2048 features to 2 outputs directly, with dropout and weight decay rather
  than an explicit reduction step.
- The scikit-learn control standardises and applies strong L2, which is shrinkage toward a
  low-effective-dimension solution rather than a hard projection.

PCA before the classifier was not used, and t-SNE is a visualisation technique rather than a step in
a classifier, so it has no place in this pipeline's inference path. The one place an explicit
reduction is likely to earn its keep is feature-level fusion of the two branches, where concatenating
2048 image dimensions with 883 text dimensions on 91 training breasts would need both sides reduced to
roughly 10 to 20 dimensions first. That is listed in §10 as planned work, not reported here as done.

### 5.8 Ensembling, which is where the gain is

This is the stage's main result and the question the project was built to answer. Both branches
produce out-of-fold predictions on the **same** 25 folds, so they can be combined and compared per
fold. Four combiners: `mean` and `rank_mean` fit nothing at all, while `stack_lr` and
`stack_lr_calibrated` fit a two-feature logistic regression inside each training fold.

| Combiner, ResNet-50 at 768 px | ROC-AUC | PR-AUC | delta PR-AUC vs text | Folds better | p |
| --- | --- | --- | --- | --- | --- |
| Text only | 0.801 +/- 0.085 | 0.693 +/- 0.113 | | | |
| Image only | 0.645 +/- 0.109 | 0.605 +/- 0.119 | -0.087 | 7 / 25 | 0.030 |
| **`mean`** (adopted) | **0.829 +/- 0.068** | **0.768 +/- 0.082** | **+0.076** | **23 / 25** | **<0.001** |
| `stack_lr` | 0.811 +/- 0.082 | 0.727 +/- 0.107 | +0.034 | 17 / 25 | 0.007 |
| `rank_mean` | 0.809 +/- 0.071 | 0.740 +/- 0.096 | +0.047 | 16 / 25 | 0.101 |
| `stack_lr_calibrated` | 0.816 +/- 0.073 | 0.741 +/- 0.096 | +0.048 | 20 / 25 | 0.003 |

The image branch alone is clearly the weaker of the two, 0.087 PR-AUC behind text and losing on 18 of
25 folds. Averaging the two still beats text alone by 0.076 PR-AUC on 23 of 25 folds. A weak branch
that is wrong in different places from a strong one is worth having, and here that is measured rather
than assumed.

Four qualifications, all of which matter for the stage-5 choice:

- **The combiner that fits nothing wins, and its lead grew as the image branch improved.** Averaging
  gains +0.076 where the fitted meta-learner gains +0.034. Measured against the 384 px image branch
  those figures were +0.052 and +0.037, so improving the branch helped `mean` substantially and left
  `stack_lr` almost unchanged. At this size that ordering is expected: `stack_lr` spends about 91
  breasts per fold estimating two coefficients it barely needs, and that estimation cost does not
  shrink when its inputs get better.
- **Averaging is not scale-invariant, which is the price of fitting nothing.** It has no coefficient
  with which to reweight a branch that is systematically over- or under-confident. It works here
  because both branches emit comparable probabilities from the same folds. A branch on a different
  scale would need `stack_lr`, which is why both stay in the table.
- **Two combiners are not deployable.** `rank_mean` and `stack_lr_calibrated` rank or calibrate
  within the test fold, so a breast's score depends on which other breasts share its fold. No labels
  cross the boundary, so this is not leakage, but it is transductive and a deployed system scoring one
  breast at a time could not reproduce it. `stack_lr_calibrated` reaching +0.048 at p = 0.003 is
  therefore not a result claimed anywhere.
- **The gain does not depend on which backbone feeds it**, which it should not, given that §5.3 could
  not separate them. Measured at 384 px, where all three were run, with `stack_lr`:

| Image branch at 384 px | delta PR-AUC | Folds better | p |
| --- | --- | --- | --- |
| ResNet-50 | +0.037 | 20 / 25 | 0.005 |
| ConvNeXt-Tiny | +0.031 | 17 / 25 | 0.017 |
| EfficientNetV2-S | +0.026 | 15 / 25 | 0.080 |

The gain keeps its sign and rough size with all three and reaches significance with the two that
themselves clear the null. With the weakest backbone it does not, which is what one would expect if
the gain is real rather than an artefact of one representation.

The fusion code was verified before any of this was believed, since a fusion harness is easy to get
silently wrong: each branch's per-fold scores reproduce its own reported folds exactly, fusing a
branch with itself returns that branch unchanged, and fusing a branch with pure noise produces no
gain.

### 5.9 Tuning the text branch, and what the attempt measured

The text branch is the stronger of the two at 0.693 PR-AUC and the only component whose
hyperparameters were never searched: `sublinear_tf`, `min_df`, `max_df`, the n-gram range, the
stop-word list and `C` were set once and left. §5.8 shows the fused result tracks branch quality, so
the dominant branch was the obvious place to look for a better headline.

Searching it on the folds this document reports would be the problem §9 admits, scaled up from four
global choices to the best of 288. So it was searched twice. **Nested**: a patient-grouped inner
cross-validation picks the configuration inside each outer training split, the winner is refit on the
whole split and applied to the untouched test fold. **Flat**: every configuration scored directly on
the 25 outer folds, best kept.

| Text branch, 25 folds | PR-AUC |
| --- | --- |
| Baseline, never searched (**adopted**) | **0.6925** |
| Nested, honest | 0.6846 |
| Flat best of 288, optimistic | 0.7075 |

**Tuning does not improve it.** Nested is 0.008 below the baseline, better on 8 of 25 folds, p = 0.26.
Fused, it makes the central result worse: `mean` falls 0.768 to 0.744 and the gain over text alone
from +0.076 (23/25 folds) to +0.059 (19/25). The adopted settings stay.

Both reasons are about cohort size, not the grid. The inner selection chose **18 distinct
configurations across 25 folds**, the most frequent only 4 times, so with ~91 training breasts it is
ranking differences smaller than its own noise and picking close to arbitrarily. And the ceiling is
low regardless: the optimistic best of 288 is only +0.015 above settings nobody tuned. Those settings
were not arbitrary either. A reconstruction omitting `sublinear_tf`, the Romanian stop-word list and
Unicode accent stripping scored 0.658, so those three are worth 0.035 between them.

**The by-product is the better result.** Flat best minus nested is **+0.023 PR-AUC**: what one round
of selection on these folds buys for nothing. It is an upper bound for a large grid rather than a
per-choice figure, and §9 uses it as one.

### 5.10 Class imbalance

Prevalence is 37.7%, which is mild. It is handled by **class weighting** rather than resampling:
inverse-frequency weights in the image branch's cross-entropy, and `class_weight="balanced"` in both
text classifiers.

SMOTE was not used. It interpolates between feature vectors, which is defensible for tabular data and
much less so for a 2048-dimensional frozen CNN representation, where the midpoint of two breasts'
features corresponds to no mammogram. With imbalance this mild, reweighting the loss achieves the
same end without inventing examples.

## 6. Comparing the models on three criteria

### 6.1 Performance

| Model | ROC-AUC | PR-AUC | Accuracy | Recall | Above null |
| --- | --- | --- | --- | --- | --- |
| Constant "negative" predictor | 0.500 | 0.377 | 0.623 | 0.000 | no |
| Calibrated null, 20 label shuffles | 0.513 | 0.513 +/- 0.087 | | | |
| TF-IDF + random forest (text) | 0.786 +/- 0.096 | 0.637 +/- 0.130 | 0.709 | 0.730 | yes |
| TF-IDF + logistic regression (text) | 0.801 +/- 0.085 | 0.693 +/- 0.113 | 0.743 | 0.729 | yes |
| ResNet-50 probe, 384 px (image) | 0.593 +/- 0.116 | 0.552 +/- 0.117 | 0.589 | 0.429 | p = 0.004 |
| ResNet-50 probe, 768 px (image) | 0.645 +/- 0.109 | 0.605 +/- 0.119 | 0.635 | 0.387 | p = 0.0001 |
| ResNet-50 probe, 1536 px (rejected) | 0.575 +/- 0.117 | 0.534 +/- 0.126 | 0.617 | 0.125 | not on PR-AUC |
| Frozen features + sklearn, 768 px | 0.692 +/- 0.119 | 0.670 +/- 0.125 | | | yes |
| Average of text and the frozen probe | 0.795 +/- 0.094 | 0.763 +/- 0.107 | | | yes |
| Average of text and the **calibrated** probe | 0.825 +/- 0.089 | 0.789 +/- 0.104 | | | yes |
| **Average of text and 768 px image** | **0.829 +/- 0.068** | **0.768 +/- 0.082** | | | yes |

### 6.2 Size and speed

Measured, not estimated. Training times are wall clock for a full 25-fold evaluation on one GTX 1080;
inference times are single-item forward passes on CPU with four threads, which is the relevant number
for the application, since the stage-5 app has no GPU.

| | Text branch | Image branch, 384 px | Image branch, 768 px | Image branch, 1536 px |
| --- | --- | --- | --- | --- |
| Total parameters | 884 | 23,512,130 | 23,512,130 | 23,512,130 |
| Trained parameters | 884 | 4,098 | 4,098 | 4,098 |
| Model on disk (fp32) | 30 KB pickled, vocabulary included | 94.0 MB | 94.0 MB | 94.0 MB |
| Fit on 114 examples | 100 ms | | | |
| Full 25-fold evaluation | 1.7 s (CPU) | 23 min 26 s (GPU) | 45 min 25 s (GPU) | 2 h 42 min (GPU) |
| Inference, one item, CPU | 1.9 ms | 204 ms | 826 ms | 3,532 ms |
| Inference, one breast (two views) | 1.9 ms | 0.4 s | 1.7 s | 7.1 s |
| Preprocessing cache, 494 images | | 210 MB at 1024 px | 210 MB at 1024 px | 459 MB |

Backbone sizes, for the record, since §5.3 found them interchangeable on accuracy and therefore
cost is a legitimate tie-breaker:

| Backbone | Total parameters | Trained | fp32 size |
| --- | --- | --- | --- |
| EfficientNetV2-S | 20,180,050 | 2,562 | 80.7 MB |
| ResNet-50 | 23,512,130 | 4,098 | 94.0 MB |
| ConvNeXt-Tiny | 27,821,666 | 1,538 | 111.3 MB |

Two observations. The text branch is roughly 25,000 times smaller and 400 times faster per item than
the 768 px image branch, while scoring 0.088 PR-AUC higher on its own; on cost-effectiveness alone it
wins outright. And resolution, the one change that actually improves the image branch, is also the one
that costs the most: each doubling roughly quadruples both training time and inference latency. At
1536 px a two-view breast takes about 7 seconds on CPU, which starts to constrain how the application
can be built even if the accuracy holds up.

### 6.3 Transparency

| Model | What can be inspected | Status |
| --- | --- | --- |
| TF-IDF + logistic regression | One signed weight per n-gram; a prediction decomposes exactly into the terms present in that report | available now, inspected below |
| TF-IDF + random forest | Impurity or permutation importances per n-gram, no signed per-case decomposition | not inspected |
| ResNet-50 linear probe | Grad-CAM, which for this architecture is *exact* rather than approximate; per-image saliency plus an aggregate measurement of where the mass falls | implemented, §6.5 |
| Average of the two | Inherits both: the text half decomposes exactly, the image half localises only weakly | both halves addressed |

The text model's weights are directly readable, and reading them is informative in a way that is not
entirely comfortable. Fitting the adopted pipeline on all 114 reports (in-sample, for inspection
only) gives these largest weights:

| Toward "adenopathy present" | Weight | Toward "absent" | Weight |
| --- | --- | --- | --- |
| heterogeni | +0.54 | structura glandular | -0.63 |
| rezultat | +0.45 | glandular | -0.61 |
| formatiune | +0.39 | sani structura | -0.59 |
| orei | +0.32 | fara | -0.52 |
| dreptul orei | +0.31 | aprox | -0.51 |
| formatiune tumorala | +0.27 | stang | -0.50 |
| dimensiunea aproximativ | +0.27 | suspecte | -0.50 |
| non circumscrisa | +0.24 | cse | -0.47 |

Some of this is clinically sensible: `formatiune tumorala` and `non circumscrisa` describe a mass with
an ill-defined margin, which is a genuine correlate of nodal spread. Much of it is not. `rezultat`,
`orei`, `aprox`, `cse`, `dreptul` and `stang` are dictation and templating habits, clock-face position
notation and laterality tokens, with no causal relation to nodal status; `suspecte` pointing toward
*absent* is the opposite of what the word means. What the weights show is a model keying substantially
on **how a particular reader writes**, which is exactly the limitation report §5.7 states on other
grounds: the report was written by the radiologist who also set the label, so the text branch measures
how much of an expert's assessment survives in their prose. Transparency here is what makes that
diagnosable, and it is the strongest argument for the criterion.

The image branch's side is covered in §6.5, which was the last gap in this stage and is now closed.

### 6.4 The model carried into stage 5

**The average of the TF-IDF logistic regression and the ResNet-50 probe at 768 px.**

On performance it is the best of everything measured, by 0.076 PR-AUC over the next best, significant
at p < 0.001 on 23 of 25 folds. On cost it is affordable: 94 MB and under two seconds per breast on
CPU, with the text half free. On transparency it is partially inspectable today and fully inspectable
once Grad-CAM lands, and the half that is inspectable is the half doing most of the work.

Two properties decided it over `stack_lr`, which is the more sophisticated choice and the worse one
here. It fits nothing, so there is no meta-learner whose coefficients were estimated on 91 breasts to
carry into production, and it scores one breast at a time, with no dependence on a batch of other
cases. Those are deployment properties, not accuracy ones, and at this sample size they are worth
more than the flexibility `stack_lr` buys.

The honest caveat for anyone integrating it: the fused probabilities are compressed toward 0.5 (§7),
so the model should be presented as a ranking or a graded risk indicator rather than as a hard
positive/negative decision at a 0.5 threshold.

### 6.5 Grad-CAM on the image branch

Built to test a claim rather than to produce pictures. Report §5.7 argues the branch partly infers
nodal status from the primary tumour, because a standard view often does not contain the axilla.

**Grad-CAM is exact for this architecture.** With a linear head on globally average-pooled features
the gradient of a logit with respect to a feature-map cell is `W[c,k] / (H·W)`, constant across
positions, so the channel weights reduce to the head's own weights and Grad-CAM collapses to the
original CAM. The code backpropagates anyway and asserts agreement with the closed form: maximum
disagreement 1.1e-06. Weights are taken on the logit difference, since with two logits only the
difference moves the probability. Every map comes from a head fitted without that image's fold.

After laterality standardisation the chest wall is the left edge, so the axilla, when in frame, is
the upper-left corner:

| Share of CAM mass, upper-left | n | Quadrant | Ninth |
| --- | --- | --- | --- |
| uniform map | | 0.250 | 0.111 |
| all images | 142 | 0.349 | 0.187 |
| **positives** | 48 | **0.390** | 0.218 |
| **negatives** | 94 | **0.327** | 0.170 |
| MLO | 114 | 0.357 | 0.199 |
| CC | 27 | 0.305 | 0.157 |

Mass concentrates there well above uniform, and positives significantly more than negatives
(Mann-Whitney **p = 0.014**). MLO views, where the axilla can appear, concentrate more than CC views,
where it cannot. That complicates §5.7 rather than confirming it: what distinguishes the branch's
positives is partly attention to the region where nodes would be.

Three limits keep this hedged. **The map is not robust to the head**: a frozen-feature probe on
identical features yields CAMs agreeing with the trained head's at a median Spearman of 0.340, as
low as -0.102, so two defensible readouts of the same representation disagree about where the
evidence is. **The region is a proxy**, containing upper chest-wall tissue as well as the axilla;
nothing here localises a node. **Edge responses are visible** on the skin line and nipple, a familiar
CAM artefact.

A saliency-free version of the test: if nodal evidence comes from the axilla, MLO should beat CC. It
does, ROC 0.646 against 0.509, but on 27 CC breasts with 5 positives, so it resolves nothing.
PR-AUC cannot be compared across those rows, since the subsets differ in prevalence (37.7% against
18.5%).

Overlays are **not committed**, being patient images; regenerate with
`python -m src.gradcam --render <dir>`. A data note: the 142 images are 114 MLO, 27 CC and one
tangential view, not two view types as the project had assumed.

## 7. Worked examples

Out-of-fold predictions per breast, averaged over the five repeats. Averaging across repeats is a
different estimator from the per-fold metrics in §6.1, so the accuracies here are not the headline
numbers; they are shown to make the per-case behaviour concrete. At a 0.5 threshold on these averaged
scores: text 0.746, image 0.702, average 0.772.

Cases where fusion corrects the text branch, which is the mechanism the whole stage rests on:

| Breast | True | Text | Image | Average | Outcome |
| --- | --- | --- | --- | --- | --- |
| dense-0228_1_M_R | positive | 0.450 | 0.559 | 0.505 | text missed it, image carried it |
| dense-0178_1_M_R | positive | 0.474 | 0.537 | 0.505 | text missed it, image carried it |
| dense-0030_1_M_L | positive | 0.485 | 0.525 | 0.505 | text missed it, image carried it |
| dense-0141_1_M_R | negative | 0.596 | 0.399 | 0.497 | text false alarm, image corrected it |
| dense-0113_1_M_L | negative | 0.589 | 0.398 | 0.494 | text false alarm, image corrected it |

Cases where fusion breaks a correct text prediction, which is the cost of averaging in a weaker
branch:

| Breast | True | Text | Image | Average | Outcome |
| --- | --- | --- | --- | --- | --- |
| dense-0013_1_M_L | positive | 0.596 | 0.381 | 0.489 | image dragged a correct call under the threshold |
| dense-0170_1_M_R | positive | 0.585 | 0.389 | 0.487 | image dragged a correct call under the threshold |

Five corrections against two regressions, on this threshold and this estimator. Confident correct
calls and the worst remaining errors:

| Breast | True | Text | Image | Average | Note |
| --- | --- | --- | --- | --- | --- |
| dense-0149_1_M_L | positive | 0.669 | 0.562 | 0.616 | most confident correct positive; both branches agree |
| dense-0116_1_M_R | negative | 0.317 | 0.366 | 0.341 | most confident correct negative; both branches agree |
| dense-0074_1_M_L | positive | 0.426 | 0.321 | 0.373 | worst miss; both branches wrong, image more so |
| dense-0080_1_M_L | negative | 0.593 | 0.530 | 0.561 | worst false alarm; both branches wrong |

The useful thing in these tables is the **range**: every averaged score falls between 0.34 and 0.62,
and the five corrected cases sit between 0.487 and 0.505. The model separates cases in rank order far
better than it separates them in probability, which is precisely why §3 leads with threshold-free
metrics, why §6.4 recommends presenting the output as a ranking, and why the cases fusion flips are
the ones nearest the threshold rather than dramatic reversals. It also means the accuracy figures
above are fragile: a small shift in threshold moves several cases at once.

## 8. Comparison with the stage-3 results

| | Stage 3 as reported | Stage 4 | Change |
| --- | --- | --- | --- |
| Image branch, PR-AUC | 0.552 +/- 0.117 (384 px) | 0.605 +/- 0.119 (768 px) | +0.053, p = 0.007 |
| Image branch, ROC-AUC | 0.593 +/- 0.116 | 0.645 +/- 0.109 | +0.052, p = 0.012 |
| Image branch vs null | p = 0.004 | p = 0.0001 | |
| Fusion by averaging, PR-AUC | 0.745 (gain +0.052 over text) | 0.768 (gain +0.076) | +0.023 fused, +0.024 on the gain |
| Fusion by stacking, gain | +0.037 | +0.034 | unchanged within noise |
| Text branch | 0.693 +/- 0.113 | unchanged | no change made |
| Backbones compared | 1 | 3, found interchangeable | negative result added |
| Batch-size confound | not controlled | controlled twice, at 384 px and at 768 px | |
| Resolution range tested | 384 px only | 384, 768 and 1536 px | ceiling located between 768 and 1536 |
| Size and speed | not measured | §6.2 | |
| Explainability | none | text weights inspected, image pending | partial |

The shape of the improvement is worth stating plainly: the text branch did not move, the image branch
improved by about a tenth of its own standard deviation per fold, and the fused result improved by
more than the image branch's own gain would suggest, because the combiner that fits nothing benefits
from a better input while the one that fits two coefficients does not. The stage-2 to stage-3
comparison is not meaningful, as the task and the dataset both changed; report §5.1 explains why.

## 9. What is weak about this work

- **Choices were made on the folds that are reported, and the bias is now measured rather than
  asserted.** Epochs, resolution and the backbone were all selected by looking at the same 25
  evaluations the headline comes from, and there is no held-out set that was touched once. §5.9 puts
  a number on what that costs: selecting the best of 288 text configurations on these folds inflates
  the estimate by **+0.023 PR-AUC** over the nested estimate. Our four choices among two or three
  options each should carry less bias than that bound, and each was decided on a criterion stated
  before the comparison, but +0.023 is the same order as several differences discussed here,
  including the 0.021 of §5.4. The fused 0.768 is the top of a plausible range, not its centre.
  An earlier draft of this bullet called the problem "a mild version" on the strength of the number
  of choices alone; that was an argument where a measurement was available.
- **114 breasts, 43 positive.** One breast is worth about 0.9 percentage points. Every interval here
  is wide, and the repeated protocol plus the calibrated null are what make modest differences
  interpretable at all.
- **Explainability is implemented but weakly identified.** §6.5 closes the criterion and produces a
  significant result (positives concentrate on the axillary corner, p = 0.014), but a different
  linear head on identical features disagrees about where the evidence is (median Spearman 0.340).
  The criterion is met; the saliency should not be leaned on hard.
- **No ablation of dropout, weight decay, optimiser, or individual augmentations.** The reasoning is
  in §5.5 and §5.6 and it is a resource allocation, but it does mean several hyperparameters are
  defended by argument rather than by measurement. §5.9 is some evidence the allocation was right: a
  288-point search of the one component we did tune exhaustively returned nothing.
- **The resolution result is bounded on both sides, and its mechanism is only narrowed.** 768 px beats
  384 px, 1536 px is significantly worse, and the loss is not the pooling, since it survives average,
  max and concatenated reduction alike (§5.4). What remains unexplained is why ImageNet features stop
  helping above 768 px, so "768 px is best" is a measurement about this backbone rather than a claim
  about the task. A backbone trained at higher resolution is not ruled out.
- **Two defensible pipelines differ by 0.021 PR-AUC and the cohort cannot separate them.** The
  calibrated probe reaches 0.789 against the adopted 0.768 at p = 0.35 (§5.4). We quote the lower
  number because the margin is unresolvable, not because we believe it is the better pipeline. This is
  the clearest place where cohort size rather than modelling sets the limit on what can be concluded,
  and it will not be settled by anything other than more breasts.
- **One collection, one population, no external validation.** The adipose collection is excluded for
  the confound and licence reasons in report §5.2.
- **Still binary, still no localisation.** The model predicts whether, not where.

## 10. Planned next steps

The 1536 px result changes the priority order. Resolution had been the most reliable lever in the
project across two stages, and it is now spent: the useful range ends between 768 and 1536 px, and
there is no cheap further gain to be had by rebuilding the cache larger. What replaces it:

1. **More breasts.** This has stopped being a preference and become the binding constraint. §5.4
   produced a 0.021 PR-AUC difference the cohort cannot resolve, §5.9 produced a 0.023 PR-AUC
   selection bias of the same magnitude, and §5.9's tuning failed specifically because ~91 training
   breasts cannot support model selection. The adipose collection would take the cohort from 114 to
   about 200; the obstacle is a licence marked "Unknown" plus the collection confound of report §5.2,
   so it is a question for the course rather than an experiment. Nothing else below changes what can
   be concluded from the numbers.
2. **Segmentation or boxes for the axillary region**, which is what would turn §6.5's proxy into a
   measurement. The upper-left quadrant was used because nothing in the data marks where the axilla
   is; with even coarse annotations on the MLO views, "does the branch attend to the nodes" becomes
   answerable rather than suggestive. This is annotation work, not modelling.
3. **Feature-level fusion**, concatenating both branches' representations reduced to roughly 10 to 20
   dimensions each, which is where §5.7's dimensionality-reduction question becomes live. The probe
   result makes this more attractive than it was: the image side's frozen features already support a
   better classifier than the trained head, so working with the features directly rather than with
   the head's probabilities is a reasonable direction.
4. **A backbone trained at higher resolution, or per-tile classification.** §5.4 rules out pooling as
   the explanation for the 1536 px collapse but not resolution itself, since ImageNet backbones are
   trained at 224 px and may simply have nothing useful to say about a 48 x 48 feature grid. This is
   the expensive option and it is listed last for that reason.

Cross-attention between the two modalities is explicitly **not** planned at this cohort size.

Both of the cheap modelling ideas on the previous version of this list have now been tried.
Calibration (§5.4) produced the largest gain over text the project has measured and could not be
shown to beat the adopted pipeline. The text-branch search (§5.9) returned nothing at all. Neither
was a wasted run, since the first gives the project its best non-transductive number and the second
gives it a measured selection bias, but together they are why item 1 is no longer a modelling task.

Items 2, 3 and 4 are larger pieces of work that would be better attempted on a bigger cohort, for
the reason item 1 gives. Grad-CAM was item 2 on the previous version of this list and is now done
(§6.5): it closed the last graded criterion and returned a significant but head-dependent result,
which is why its successor above is annotation rather than another attribution method.

## Reproducing any of this

| Result | Command |
| --- | --- |
| Text branch | `python -m src.run_text_baseline` |
| Image branch, adopted | `python -m src.image_baseline --backbone resnet50 --epochs 30 --input-size 768 --batch-size 8` |
| Backbone comparison | `python -m src.image_baseline --backbone all --epochs 30 --input-size 384` |
| Fusion | `python -m src.fusion --backbone resnet50 --image-metrics <path>` |
| Frozen-feature control | `python -m src.feature_probe` |
| Pooling comparison and the probe-as-branch fusion check | `python -m src.pooling_probe --fusion` |
| In-fold calibration of the probe | `python -m src.probe_calibration` |
| Text-branch search, nested and flat | `python -m src.text_tuning` |
| Grad-CAM and the axillary-mass measurement | `python -m src.gradcam --render <dir>` |
| Cache at a new size | `python -m src.images --size 1536` |

Pass `--backbone resnet50` to `src.fusion` explicitly. Left bare it auto-selects on best mean PR-AUC,
which on the 384 px artifact picks ConvNeXt-Tiny by 0.0013 at p = 0.979, selecting on noise and
choosing the backbone less clearly above the null.
