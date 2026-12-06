# Stage 5: improving the model further

This document answers the first clause of the stage-5 brief, *"se vor realiza si documenta
imbunatatiri / optimizari ale modelelor de AI"*. Integration into the application and the demo video
are the other clauses and are not covered here; they are tracked separately in `DEMO.md`.

The task is unchanged from report §5: predict **axillary adenopathy** at breast level from a
mammogram of a breast with a known malignant tumour plus the Romanian radiology report. Binary, no
segmentation, 114 breasts over 110 patients, 43 positive, 37.7% prevalence, RDBMC dense collection
only.

**The short version.** Stage 4 closed with the conclusion that the cheap modelling ideas were spent
and the binding constraint was cohort size. That conclusion was right about *tuning* and wrong about
*data*. An audit of what the project actually reads found that half of `metadata.csv` had never been
opened, that 352 of the 494 mammograms on disk are never used, and that the collection publishes
English translations and tomosynthesis reconstructions the pipeline ignores.

Three things came out of that audit and all three are measured here. The biopsy histopathology
produced the most uncomfortable result of the project so far: two columns copied off a spreadsheet
are statistically indistinguishable from the image branch. Tumour size, pulled out of the report
prose, was refused. The tomosynthesis that stood first in the queue turned out to be unreadable:
the files publish a 425 x 266 preview and keep the reconstruction in a vendor private block, and
feeding that preview as a second view costs a tenth of a point of PR-AUC. In-domain pretraining,
the last representation idea the project had, takes the image branch to chance. And cropping to
the axilla does not win either, but it shows that about a ninth of the image carries everything
the branch is using. The adopted pipeline is unchanged by all five, and character n-grams in §9
make that six.

**One change is adopted, and it is the first since stage 4.** The fused score was never a
probability: its calibration slope is 5.9 and it over-states prevalence by nine points, which no
ranking metric can see and which makes the threshold in the deployment bundle arbitrary. One Platt
map on the output fixes it, improves the Brier score on **25 of 25 folds at p < 0.00001**, and
leaves ROC-AUC and PR-AUC bit-identical, because a monotone transform cannot reorder anything.
§8 is that result and the headline is still 0.768.

---

## 1. Where stage 4 left the model

| Branch | ROC-AUC | PR-AUC |
| ------ | ------- | ------ |
| text, TF-IDF + logistic regression, nodal sentences scrubbed | 0.801 ± 0.085 | 0.693 ± 0.113 |
| image, frozen ResNet-50 linear probe, 30 epochs, 768px | 0.645 ± 0.109 | 0.605 ± 0.119 |
| **fusion, `mean`, adopted** | **0.829 ± 0.068** | **0.768 ± 0.082** |

The calibrated ROC null is **0.513 ± 0.087**, not 0.5. Every comparison below is a paired Wilcoxon
over the shared 25 folds of the 5 × 5 repeated `StratifiedGroupKFold`, never a difference of means.

Three measured facts govern what any improvement can claim here, and they have not changed:

1. One breast is worth roughly 0.9 percentage points, so a difference under about 0.03 PR-AUC is
   below what this cohort can resolve.
2. Selection optimism on these folds was measured at **+0.023 PR-AUC**, the same size as most
   candidate gains.
3. The 288-configuration text search failed *because* each fold trains on about 91 breasts.

## 2. The audit that opened the stage

Before proposing anything, we asked what the pipeline reads against what the collection publishes.
The gap was larger than expected.

| Input | Published | Read by the pipeline before stage 5 |
| ----- | --------- | ----------------------------------- |
| `metadata.csv` columns | 49 | about 15 |
| 2D mammograms on disk | 494 | 142, the cohort's own |
| Tomosynthesis projections and reconstructions | 877 and 875 | none |
| Report text | Romanian and English | Romanian only |
| Native image resolution | 3328 × 4096 | downsampled to 768, a 28-fold pixel reduction |
| Views | 445 MLO, 47 CC | both, but 86 of 114 cohort breasts have exactly one |

None of this is a defect in the earlier work. Each exclusion was a reasoned decision recorded in a
module docstring: tomosynthesis was skipped because the full collection is 51 GB, the English
columns because the branch was built for Romanian prose, the resolution because 1536px was measured
and lost. The point is that the stage-4 conclusion, *more breasts rather than more tuning*, has a
near neighbour nobody tested: **more columns and more views of the breasts we already have**.

## 3. The first branch measured in this stage: biopsy histopathology

### 3.1 Why this and not the thing stage 4 already refused

Stage 4 refused the coded tumour description as a third branch (`src/tabular_baseline.py`, ROC 0.551
alone, **-0.117 PR-AUC fused**, p = 0.0007). That result is easy to misread as "the tumour carries
no nodal signal". It does not say that. It says the **radiologist's** description of the tumour
carries none, and that description is BI-RADS, shape, margin and quadrant.

The pathologist's description of the same tumour is a different object, and RDBMC publishes all of
it: Nottingham grade with its three components, ER and PR expression with Allred scores, HER2,
Ki-67, E-cadherin, tumour-infiltrating lymphocytes, cellularity, invasiveness and histological type.
These are also, not coincidentally, the inputs of the published sentinel-node nomograms. Predicting
nodal involvement from them is the same clinical question this project asks, approached from
pathology instead of from pixels.

Coverage on the cohort is good:

| Block | Breasts covered, of 114 |
| ----- | ----------------------- |
| Nottingham grade | 106 |
| ER and PR status | 106 |
| HER2 | 101 |
| Histological type and invasiveness | 113 |

### 3.2 Admissibility, which turns on timing and not on content

The worry is obvious and has to be dealt with before any number is quoted. The label is
`Mass_Associated features`, which the collection documents as *"associated imaging features"* with
`axillary adenopathy` among its values. It is an observation made at the mammogram. The pathology
columns are filed under *"Information included for biopsy-confirmed malignant cases"*, and a biopsy
happens **after** the mammogram.

That ordering sounds disqualifying and is not, because of how the cohort is defined. Membership
requires `Classification = malignant`, which is itself confirmed histopathologically, so the biopsy
has already happened for **every breast the model is ever asked about**. The decision this supports
is the one taken between biopsy and surgery, which is precisely when nodal status matters, because
it chooses sentinel-node biopsy over axillary dissection. The pathology is available at that moment
by construction, and grade is not adenopathy, so nothing circular is going on.

One question the sheet does not settle, stated here rather than buried: whether these values were
read from the diagnostic core biopsy or from the resection specimen. The former is unambiguous. The
latter would be contemporaneous with a surgical nodal assessment, which still would not make the
field the label but would narrow what a model built on it could be deployed to do. It is a question
for the collection's authors.

Two further checks, both recorded rather than assumed. A single cohort breast is coded cancer type
`metastasis`, and that breast is a **negative**, so the column is not a disguised label. And the
branch is not a re-reading of the text branch: RDBMC's `Biopsy` column is a boolean rather than a
narrative, so `Reports.biopsy` is empty for every dense breast, and no mammography or ultrasound
report in the collection mentions grade, Ki-67 or receptor status anywhere.

### 3.3 Three arms, because 41 features on 91 training breasts is its own confound

Stated before the run: the univariate gradient is concentrated in one field.

| Field | Positive rate |
| ----- | ------------- |
| Nottingham grade 1 / 2 / 3 | 28.1% / 46.2% / **78.6%** |
| invasiveness, in-situ against invasive | 14.3% / 39.6% |
| HER2 negative / equivocal / positive | 41.1% / 29.6% / 50.0% |
| ER positive / negative | 38.9% / 45.5% |

Grade is the only clean monotone gradient, and a far stronger one than anything mammographic
managed: BI-RADS, the best of the stage-4 fields, went 15.8% to 42.1%. So the full matrix was run
beside a two-feature `grade_only` arm, with a `nomogram` arm in between carrying the published
predictors. All three are subsets of one shared feature frame, so a difference between them cannot
come from a difference in encoding.

### 3.4 Results

Each arm alone, 25 folds:

| Arm | Features | ROC-AUC | PR-AUC |
| --- | -------- | ------- | ------ |
| `grade_only` | 2 | **0.677 ± 0.105** | 0.567 ± 0.125 |
| `nomogram` | 10 | 0.604 ± 0.131 | 0.586 ± 0.135 |
| `full` | 41 | 0.581 ± 0.108 | 0.540 ± 0.109 |

The prediction held: the smallest arm is the best one, and the 41-feature matrix is worse than
chance would suggest it has any right to be, which is what 91 training breasts do to a wide design
matrix. For reference, the stage-4 coded mammographic branch managed ROC 0.551, and the **image
branch managed 0.645**.

Fused, paired over the shared folds against the two baselines that matter:

| Combination | PR-AUC | Against | Delta | Folds better | p |
| ----------- | ------ | ------- | ----- | ------------ | - |
| text alone | 0.693 | | | | |
| text + image, adopted | 0.768 | | | | |
| **text + `grade_only`** | **0.749** | text | **+0.057** | 18/25 | **0.039** |
| text + image + `grade_only` | **0.779** | adopted | +0.011 | 17/25 | 0.411 |
| text + `nomogram` | 0.688 | text | -0.004 | 13/25 | 0.833 |
| text + image + `nomogram` | 0.720 | adopted | -0.048 | 6/25 | 0.017 |
| text + `full` | 0.626 | text | -0.067 | 10/25 | 0.080 |
| text + image + `full` | 0.643 | adopted | -0.125 | 3/25 | < 0.0001 |

And the comparison that gives the result its meaning, both branches used the same way beside the
same text branch on the same folds:

> **text + image minus text + `grade_only`: +0.019 PR-AUC, the image branch better on 12 of 25
> folds, p = 0.44.**

`documentation/figures/pathology.png` draws both panels.

### 3.5 Is the branch riding on its missingness indicator?

`grade_only` carries a missing-value indicator, and the 8 ungraded breasts hold only 1 positive. If
the indicator were doing the work, the branch would be detecting which cases received a full biopsy
workup, which is a process artefact and not biology. Splitting the two columns settles it:

| Columns | ROC-AUC | PR-AUC |
| ------- | ------- | ------ |
| grade and indicator | 0.677 | 0.567 |
| grade alone | 0.673 | 0.560 |
| indicator alone | 0.538 | 0.397 |

The indicator alone sits inside the calibrated null band of 0.513 ± 0.087. The signal is the grade.

One honest caveat in the other direction: in the 41-feature arm the three largest in-sample
coefficients are `ki67_missing`, `cellularity_missing` and `tils_missing`, ahead of `grade` itself.
That arm *is* partly modelling who got a full workup, which is one plausible reason it loses, and it
is a reason to prefer the two-feature branch on grounds beyond its score.

### 3.6 Verdict

**Not adopted, and the reason is not the one we expected to be writing.**

- Against text alone, grade is a genuine gain: +0.057 PR-AUC on 18 of 25 folds at p = 0.039. It is
  the first new branch this project has added that helps at all, after the coded mammographic
  fields lost by 0.117.
- Against the adopted fusion, the three-way reaches **0.779**, the highest number the project has
  produced, at **p = 0.41**. That is unresolvable at this cohort size, so it is recorded and not
  claimed, exactly as the calibrated-probe result at 0.789 was recorded and not claimed in §5.6 of
  the report.
- The `nomogram` and `full` arms are refused outright, the latter at p < 0.0001.

**What this says about the image branch is the more important finding.** Two columns read off a
spreadsheet, at zero compute cost, are statistically indistinguishable from a frozen ResNet-50 run
over 142 mammograms at 768px for 30 epochs across 25 folds, roughly 45 minutes of GPU time per run.
The image branch is not thereby worthless: it still contributes +0.076 PR-AUC over text at p < 0.001
and that result stands. But any claim that the imaging pipeline is extracting something a clinician
could not get from the pathology report now has a measured counterexample, and §5.8 of the report is
updated accordingly.

## 4. The second branch measured in this stage: tumour size out of the prose

Queue item 6 below, promoted and run because the screen for it came back stronger than the ranking
assumed. Tumour diameter is the strongest classical predictor of nodal spread and it is the one
major predictor RDBMC does **not** publish as a column: the sheet codes shape, margin, quadrant and
BI-RADS, but no size. It is in the reports, in millimetres, for almost every breast.

The text branch already reads those reports, so the question is narrower than "does the text
help". TF-IDF sees `22` as a token like any other and has no notion that 40 is larger than 22. This
branch asks whether the **magnitude** adds anything the bag of words does not already carry.

### 4.1 The extraction, and the trap it has to avoid

Of the clauses in this cohort's reports that carry a measurement, 118 describe lymph nodes rather
than the tumour: *"Adenopatie axilara dreapta de 42 mm"*, *"cea mai mare de 40mm ax lung"*, cortical
thicknesses. A feature defined as "the largest number of millimetres in the report" can read those,
and that number is not a predictor of the label so much as a statement of it.

The project's existing redaction, `labels.scrub_nodal`, deletes whole sentences. That is right for
bag-of-words input and wrong here, because a Romanian radiologist routinely describes the mass and
the axilla in one sentence, so deleting the sentence deletes the tumour's diameter too. It deletes
it selectively, which is the part that matters:

| Reading of the text | Positive rate by size tertile | Coverage | Breasts with no size |
| ------------------- | ----------------------------- | -------- | -------------------- |
| **clause-redacted (the branch)** | **27.8% / 38.9% / 45.9%** | **109 of 114** | 5, at 40.0% positive |
| lesion clauses only | 22.2% / 22.2% / 57.1% | 82 of 114 | 32, at 46.9% |
| unredacted (not a candidate) | 27.8% / 38.9% / 44.7% | 110 of 114 | 4, at 50.0% |
| sentence-scrubbed | 13.0% / 17.4% / 52.0% | 71 of 114 | 43, at **53.5%** |

Sentence scrubbing leaves 43 breasts with no measurement at all and those 43 are 53.5% positive
against a prevalence of 37.7%, so the missingness indicator would have been a label proxy. The
branch therefore drops **clauses** that mention a node, using the same vocabulary through a shared
`labels.mentions_nodal`, and the 5 breasts it leaves without a size are 40.0% positive, which is
the prevalence.

One honest correction to the screen that motivated this branch. An earlier reading of the same
idea, with a simpler regex that did not understand `13/9,5mm` as two axes of one lesion, showed
19% / 38% / 54%, and that looked like contamination by the nodal clauses. It was not. Redaction
changes the extracted number for only **3 of 114 breasts**, because a tumour is almost always
larger than a node and the feature is a maximum. The difference between the two screens was the
regex, not the leak. The redaction stays, because a feature that *may* read a node size is not
defensible whatever it scores, but it should not be credited with a gain it does not produce.

### 4.2 Four arms, one primary endpoint, fixed before the run

`size_only` is the branch. `t_stage` asks whether the clinical thresholds beat the raw diameter,
since staging treats size as categorical. `size_grade` puts the two cheapest columns the project
has found into one model. `lesion_clause` repeats the branch off the stricter extractor, so that a
verdict is a verdict on tumour size rather than on one regex.

The primary endpoint is **text + `size_only` against text alone**, paired over the 25 shared folds.
The other eight comparisons are secondary, and a Bonferroni threshold over all nine is 0.0056. The
expectation written down first was a small effect somewhere between BI-RADS, which lost, and grade,
which did not.

### 4.3 Results

| Arm | Features | ROC-AUC | PR-AUC |
| --- | -------- | ------- | ------ |
| `size_grade` | 4 | **0.695 ± 0.110** | 0.635 ± 0.125 |
| `lesion_clause` | 2 | 0.617 ± 0.107 | 0.480 ± 0.093 |
| `size_only` | 2 | 0.589 ± 0.102 | 0.491 ± 0.090 |
| `t_stage` | 4 | 0.524 ± 0.112 | 0.403 ± 0.057 |

`size_only` sits inside the calibrated null band of 0.513 ± 0.087. Discretising into T categories
destroys what little there is, which is the expected cost of throwing away a continuous scale on
114 breasts.

| Combination | PR-AUC | Against | Delta | Folds better | p |
| ----------- | ------ | ------- | ----- | ------------ | - |
| text alone | 0.693 | | | | |
| text + image, adopted | 0.768 | | | | |
| **text + `size_only`** (primary) | 0.655 | text | **-0.038** | 9/25 | 0.034 |
| text + `lesion_clause` | 0.659 | text | -0.033 | 9/25 | 0.141 |
| text + `t_stage` | 0.649 | text | -0.044 | 8/25 | 0.010 |
| text + `size_grade` | 0.714 | text | +0.022 | 15/25 | 0.353 |
| text + image + `size_only` | 0.705 | adopted | -0.063 | 6/25 | 0.003 |
| text + image + `lesion_clause` | 0.701 | adopted | -0.067 | 5/25 | 0.0004 |
| text + image + `t_stage` | 0.719 | adopted | -0.049 | 9/25 | 0.014 |
| text + image + `size_grade` | 0.737 | adopted | -0.031 | 13/25 | 0.241 |

Two diagnostics. The missingness indicator scores 0.472 alone, below chance, so it is noise rather
than a hidden label; dropping it would raise the branch from 0.589 to 0.619, and it is kept anyway
because the arms were fixed before the run and this is a reading rather than a tuning. And the
unredacted column scores 0.613 against the redacted 0.619, confirming from the model side what the
3-breast count showed from the data side: the redaction is a matter of defensibility, not of score.

### 4.4 Verdict

**Refused.** The primary endpoint is negative: handing the model the diameter costs 0.038 PR-AUC
against text alone and wins on 9 folds of 25. Every three-way combination is worse than the adopted
pipeline, two of them past the Bonferroni threshold. The strict extractor agrees with the loose one
at -0.033, so the verdict is about tumour size and not about the regex.

The mechanism is the one the coded mammographic fields already demonstrated. `mean` fusion is
unweighted, so a branch hovering at the null drags the average down even when its own gradient is
monotone. A 27.8% to 45.9% spread across tertiles is a real association and still not enough to
carry a branch at this cohort size.

`size_grade` is the uncomfortable row. At ROC 0.695 it is the best standalone tabular arm the
project has produced, ahead of `grade_only` at 0.677, and fused it reaches 0.714, which is *worse*
than grade alone fused at 0.749. A better branch that does not make a better fusion is exactly the
pattern report §5.6 recorded for the calibrated probe, now seen a second time. Whatever size adds
to grade in isolation, it subtracts once the probabilities are averaged with text.

One difference from §3 worth stating plainly, because it would be easy to over-read that section.
Grade matched the image branch at p = 0.44. Size does not come close: text + image beats
text + `size_only` by **+0.113 PR-AUC on 22 of 25 folds, p < 0.0001**. The pathology result was
never a general claim that cheap tabular features rival imaging. It was a claim about grade.

## 5. The third thing measured in this stage: tomosynthesis, and what the files contain

Item 1 of the queue, run. It was ranked first because the one-view problem is behind nearly every
limitation this report records about the image branch, and because the fix looked like a download.
Joining `image_types.csv` to the cohort confirmed the opportunity exactly:

| Cohort breasts | Count |
| -------------- | ----- |
| with exactly one 2D view | 86 of 114 |
| with any tomosynthesis reconstruction | 113 of 114 |
| with reconstructions in two or more views | 103 of 114 |
| **with one 2D view today, two or more if tomosynthesis is used** | **79** |

### 5.1 What the published DICOMs actually hold

The files are Hologic Selenia Dimensions originals. Their standard `PixelData` tag holds a single
**425 x 266** image, which is the scanner's preview. The reconstruction itself, 39 to 79 slices
depending on breast thickness, sits in the private block `(7E01,1010)` as a Hologic `GITT` / `HLXS`
container, a proprietary lossy format with no open decoder. The tag `ImagesInAcquisition` names the
slice count that is in there and unreachable. Five files from five patients were checked before
concluding this, and the projections are the same.

So the item as written cannot be done. There is no full-resolution second view to feed. The 2D
mammograms the pipeline reads are 3328 x 4096; what tomosynthesis offers is one eighth of that in
each dimension.

It is still worth one experiment, because a 425 x 266 preview of a breast that has no second
acquisition at all is nonetheless a second projection. `python -m src.fetch_tomo --cohort` reads
5.0 GB of DICOM, keeps 218 previews and deletes every volume, since storing undecodable pixels
would be pointless.

### 5.2 Four arms on identical folds

`mam` is the 2D branch as the project runs it, `tr` the previews alone, `both` every view of a
breast mean-pooled together, and `fill` a preview added only where the breast has fewer than two 2D
views. `fill` exists because `both` hands a blurry duplicate even to the 28 breasts that already
have two sharp views, where it can only dilute the pool, so a loss there would not be evidence
against the claim that actually motivated the item.

All four are restricted to the 113 breasts that carry every arm, so the folds are the same folds
and the paired test is valid. One breast, `dense-0188_1_M_R`, publishes no reconstruction. The
estimator is the frozen probe at C = 0.01, this project's cheap screen. A separate cache is built
under `data/processed_tomo`, so the adopted 1024px cache and every committed run are untouched.

The expectation, written into the module before the run, was that `tr` would be the weakest arm,
since a 425 x 266 preview cropped and upsampled to a 768px input carries less than the 384px arm
that already scored 0.055 below 768px.

| Arm | Views per breast | Images | ROC-AUC | PR-AUC | vs `mam` | Folds better | p |
| --- | ---------------- | ------ | ------- | ------ | -------- | ------------ | - |
| **`mam`** | 85 with 1, 28 with 2 | 141 | **0.706** | **0.679** | | | |
| `fill` | 37 with 2, 76 with 3 | 302 | 0.609 | 0.572 | **-0.107** | 1/25 | < 0.0001 |
| `both` | up to 5 | 359 | 0.609 | 0.581 | -0.097 | 2/25 | < 0.0001 |
| `tr` | 103 with 2 | 218 | 0.590 | 0.550 | -0.129 | 4/25 | 0.0002 |

Fused with the text branch the ordering is unchanged: text + `mam` reaches 0.773, while text +
`fill` is 0.675 and text + `both` 0.674, each about 0.099 below on 4 and 5 folds of 25 at
p < 0.0001.

### 5.3 Verdict

**Refused, and the queue's first item is spent.** Adding the previews does not merely fail to help,
it costs about a tenth of a point of PR-AUC and wins on one fold out of twenty-five. The previews
alone score ROC 0.590, inside the calibrated null band of 0.513 ± 0.087, so on their own they are
not distinguishable from noise at this cohort size.

**What this does not establish.** It does not show that a second view is worthless, because the
experiment cannot separate "a second projection" from "an eighth of the resolution". Both arrive
together in this collection and no arm can hold one fixed. A weaker-sounding but fairer statement
is the honest one: *at the only resolution RDBMC makes available, a second view hurts.* The
mechanism is the one the fusion work already established, that an unweighted mean lets a weak
member drag the result down, and here the weak member is inside the null band.

A cheap check from the other direction agrees that the question stays open. Using the committed
out-of-fold predictions of the adopted branch, the 28 breasts that already have two 2D views score
ROC 0.706 against 0.589 for the 86 with one. That points the right way for the hypothesis, but it
rests on 28 breasts holding 5 positives, the two groups have very different prevalence so their
PR-AUCs are not comparable, and which breasts received a second view was a radiologist's decision
rather than a random assignment.

**Where a second view could still come from**, now that this route is closed: asking the
collection's authors for decoded reconstructions, which is a question rather than an experiment and
belongs with the two other questions already queued for dr. Roman; or the adipose sibling
collection, which is a licence question. Both are the same category as "more breasts", which three
separate results in this project now point at.

## 6. In-domain pretraining, the last of the representation ideas

The queue's next item, and the one that had the clearest reasoning behind it. The image branch runs
on ImageNet-supervised ResNet-50 features. §2 of `presentation-followup.md` swapped them for DINOv2
and lost 0.053, but that tested a **better** backbone, not a **closer** one, and left the obvious
alternative untried: 352 mammograms from the same scanner sit on disk unused, carrying BI-RADS,
density and malignancy labels that have nothing to do with the axilla.

### 6.1 What can honestly be pretrained on

Of those 352 images, 120 belong to patients who also have a cohort breast, usually the
contralateral side. A backbone that has seen a test patient's other breast is a transduction this
project has refused elsewhere, and a further 5 have no metadata row, so pretraining uses only the
**227 images from 132 patients that share no patient with the cohort**. That makes the comparison clean: the backbone has never seen a
cohort patient in any form, so it can be frozen afterwards and compared with the ImageNet backbone
with no leakage argument to make at all. The larger 352-image version would need that argument and
was not run.

The restriction that matters more is not the count. It is who those breasts are:

| | Pretraining pool | Adenopathy cohort |
| --- | ---------------- | ----------------- |
| classification | 146 benign, 78 healthy, 3 malignant | 114 malignant |
| BI-RADS | 104 at 2, 78 at 1, 40 at 4, 5 at 5 | 95 at 5, 19 at 4 |

The auxiliary task is therefore "is this dense breast normal", asked of mostly normal breasts,
while the target is "does this malignant breast have nodal spread". Written down before the run:
the transfer that could plausibly survive that gap is low-level, meaning texture, intensity
distribution and scanner, and the discriminative direction almost certainly does not.

### 6.2 Two arms, because they are two different claims

`bn_adapt` recomputes the backbone's BatchNorm running statistics on the in-domain images and
changes no weight at all. No labels, no backward pass, seconds of compute. It isolates one
question: are ImageNet's activation statistics simply wrong for mammograms?

`finetune` additionally trains `layer4` and three binary heads (mass present, composition D,
benign against healthy) for 30 epochs. Earlier blocks stay frozen and in eval mode, which keeps
the memory inside a GTX 1080 and keeps the frozen-backbone BatchNorm bug from reappearing by
accident. Here the BatchNorm update is deliberate, confined to this module and measured.

Both are scored the way every representation in this project is scored: frozen features, mean
pooled per breast, the probe at C = 0.01, the same 25 folds, paired against the ImageNet arm
recomputed in the same run. That arm returned PR-AUC 0.672 against its documented 0.670, which is
the check that makes the rest of the table readable.

### 6.3 The auxiliary task learned, and that is the finding

The prerequisite was checked first, because a null downstream means nothing if the pretraining
never learned anything. Training loss fell from 0.655 to 0.095 and on a held-out fifth of the
pretraining patients the heads reached AUC 0.714 for mass present, 0.731 for benign against
healthy and 0.564 for density. Modest, honestly overfit, but real.

| Arm | ROC-AUC | PR-AUC | vs ImageNet | Folds better | p |
| --- | ------- | ------ | ----------- | ------------ | - |
| **ImageNet (adopted)** | **0.694** | **0.672** | | | |
| `bn_adapt` | 0.656 | 0.621 | -0.050 | 6/25 | 0.017 |
| `finetune` | 0.540 | 0.480 | **-0.192** | 2/25 | < 0.0001 |

Fused with text: ImageNet 0.765, `bn_adapt` 0.712 (-0.052, 5/25, p = 0.012) and `finetune` 0.590
(-0.174, better on **1 of 25 folds**, p < 0.0001).

### 6.4 Verdict

**Refused, and it is the clearest negative result in the project.** Fine-tuning on in-domain
images does not merely fail to help, it takes the branch to ROC 0.540, inside the calibrated null
band of 0.513 ± 0.087. The features ImageNet supplies are degraded by 30 epochs on 181 images of
mostly normal breasts, and what replaces them answers a question the cohort never asks.

There is no early-stopping point hiding in there. The same code at one epoch returns -0.156 and at
thirty returns -0.192, so the damage is monotone in how much pretraining is done.

`bn_adapt` is the more interesting half, because it needed no labels and still lost 0.050. Even
the *activation statistics* of 227 mostly-normal dense breasts are a worse match for this cohort
than ImageNet's are. That is the sharpest statement this project can make about its own
population: the breasts the pipeline does not use are not the same kind of breast as the ones it
does.

**What this does not refuse** is in-domain pretraining as an idea. It refuses in-domain
pretraining *on the images this collection leaves over*, which are too few and drawn from the
wrong end of the BI-RADS scale. Testing the idea properly needs mammograms of the same population,
which is the same request as more breasts, now pointed at by five separate results.

It also closes a line of enquiry. Three attempts have now been made to improve the model by
improving its representation: DINOv2, three Romanian and multilingual text encoders, and in-domain
pretraining. All three lost, two of them significantly. The representation is not what is holding
this model back.

## 7. Cropping to the axilla, and what the crop proved instead

The one input change this project's own measurements argued for, and the last queue item with a
real argument behind it. Three results pointed at it. The saliency work found the branch putting
more attention in the upper-left corner than the tissue distribution explains, +0.138 on 99 of 114
MLO images, and found that where it looks is unrelated to where the tumour is. Resolution is the
only thing that has ever improved this branch, 768px beating 384px by +0.055. And a lymph node is
a 5 to 15mm structure that a whole-breast downsample to 768px renders in a handful of pixels.

### 7.1 The design, and its confound

After laterality standardisation the chest wall is the left edge and, in an MLO view, the top of
the frame is superior, so the axilla is the upper-left corner. The crop is taken **before** the
downsample, from the published 3328 x 4096 image, so the pixels that survive are real rather than
upsampled from a cache.

The crop is defined for MLO only. A CC view is a cranio-caudal projection in which the axilla
essentially does not appear and the vertical axis runs medial to lateral, so its "upper-left" is
not the axilla and not anything else either. 114 of the cohort's 142 images are MLO and are
cropped; the other 28 pass through whole in every arm. Both arms therefore hold the same images
and the same breasts, the folds are identical, and the only difference is what the MLO pixels
show.

The confound is worth stating before the numbers rather than after. Cropping to a ninth of the
area and resizing to the same square raises magnification as well as narrowing the field of view,
so an arm that wins has won on both at once and this design cannot separate them. That is the
opposite trade from the 1536px experiment, which held the field of view fixed and raised the
resolution, and lost 0.073.

Four arms. `whole` is the pipeline as it runs today and exists to be reproduced. `axilla_third`
takes the upper-left third in each dimension, the same region the saliency measurement used, and
`axilla_half` the upper-left half. `breast_complement` takes what `axilla_third` discards, and it
is the arm that makes the experiment worth running: if the axillary crop beats the whole image,
its complement should not.

### 7.2 Results

The control first, because it is the precondition. The `whole` arm's cache came out **byte for
byte identical** to the adopted 1024px cache, and it scored PR-AUC 0.670 against the documented
0.670. Everything below is therefore measured against a reproduction of the real pipeline rather
than against a near miss.

| Arm | Share of the frame | ROC-AUC | PR-AUC | vs `whole` | Folds better | p |
| --- | ------------------ | ------- | ------ | ---------- | ------------ | - |
| **`whole`** | all of it | **0.692** | **0.670** | | | |
| `axilla_third` | about 1/9 | 0.690 | 0.638 | -0.032 | 10/25 | **0.353** |
| `breast_complement` | about 4/9 | 0.558 | 0.517 | -0.153 | 2/25 | < 0.0001 |
| `axilla_half` | about 1/4 | 0.547 | 0.496 | -0.174 | 4/25 | < 0.0001 |

Fused with text: `whole` 0.763, `axilla_third` 0.734 (-0.029 on 14 of 25 folds, p = 0.51),
`axilla_half` 0.635 and `breast_complement` 0.620, the last two at p = 0.0002 and p < 0.0001.

### 7.3 Verdict

**Refused as a change, and the adopted pipeline is unchanged.** Nothing beats the whole image and
the best crop is 0.032 below it.

**But the first row is the result.** `axilla_third` throws away about 89% of the image and loses
nothing that this cohort can detect: ROC 0.690 against 0.692, PR -0.032 at p = 0.353, better on
10 folds of 25. Its complement, which keeps four times as much of the breast and discards only
the corner, loses 0.153 at p < 0.0001. The signal the image branch uses is concentrated in the
axillary corner, and **this says so without using a saliency method at all**. Stage 4's Grad-CAM
result and this one are independent routes to the same conclusion, which is worth more than either
alone, since the saliency work carried the caveat that two defensible linear readouts disagreed
about where the evidence was at a median Spearman of 0.340.

One row resists explanation and is reported rather than smoothed. `axilla_half` at 0.496 is worse
than both the tighter crop above it and the whole image, which is not monotone in anything. Three
candidate reasons, none of them tested: the magnification confound lands differently at 2x than at
3x, the half crop takes in the pectoral muscle edge without taking in enough breast to compensate,
or 25 folds at this cohort size simply cannot order arms that sit within 0.1 of each other. The
project's own measured selection optimism is +0.023 and the fold-to-fold standard deviations here
are near 0.10, so the third reason is sufficient on its own.

**What this does not license.** It does not mean the model should be fed only the axilla, because
that arm did not win. It means the evidence is there, which is a statement about the data rather
than about the architecture, and the practical consequence is for whoever gets more breasts: an
annotated axilla, or a higher-resolution acquisition of that corner, is where the next real gain
in this branch would come from.

## 8. Recalibrating the fused score, and the first change adopted since stage 4

Everything above refuses a candidate. This one is adopted, and it is adopted on a criterion no
earlier experiment in this project ever measured.

### 8.1 What was wrong, and why no ranking metric could see it

Every figure this project quotes is a ranking metric. ROC-AUC and PR-AUC depend only on the order
of the scores, so both are blind to the question an application has to answer: when the model says
0.45, do roughly 45% of such breasts have adenopathy? Two deliverables now depend on that answer.
`src.export_model` writes a **threshold** into the deployment bundle, and `src.predict` returns a
**probability** that an interface puts in front of a clinician.

Measured over the same 25 folds, the adopted pipeline's fused score is badly miscalibrated:

| | adopted fusion |
| --- | --- |
| calibration slope (1.0 is perfect) | **5.90** |
| expected calibration error, 10 equal-count bins | **0.204** |
| mean predicted probability | **0.467** |
| observed prevalence | 0.377 |

A slope of 5.9 means the outcome's log-odds move nearly six times faster than the predicted
log-odds: the scores are squeezed into a narrow band around the middle and almost none of their
range is used. That is exactly what averaging two probabilities does, and it is the mechanism
report §5.6 already suspected when `mean` failed to benefit from a better image branch. The
pipeline also over-states prevalence by nine points. A threshold read off such a score is
arbitrary, and the number an interface displays is wrong even when the ranking behind it is good.

### 8.2 Five arms, and a rule fixed before the run

The fix is Platt scaling of the **fused** score rather than of a branch. Branch-level calibration
was already tried in report §5.6 and it reorders the fused scores, which is why its +0.021 PR-AUC
needed a significance test and lost it at p = 0.35. Calibrating the output cannot reorder anything,
because a Platt map is strictly monotone, so **ROC-AUC and PR-AUC are unchanged by construction**.
`src.calibration.check_monotone` asserts that rather than trusting it.

The rule, fixed before the run: adopt if the **Brier score** improves at p < 0.05 paired over the
25 folds, the calibration slope moves toward 1 and the ECE falls. The quoted headline stays 0.768
either way, because this comparison is not about ranking.

Five arms. `head` is the adopted pipeline. `head +cal` is the candidate. `probe` swaps in the
frozen-feature image branch and exists as the control for that swap, not as a candidate.
`probe +cal nested` fits the calibrator inside a second patient-grouped cross-validation of the
training split, refitting both branches, and exists to audit the cheap fit. `probe[cal]` is report
§5.6's branch-level calibration, scored here on the calibration metrics it was never scored on.

### 8.3 Results

| arm | Brier | ECE | slope | mean predicted | PR-AUC | ROC-AUC |
| --- | ----- | --- | ----- | -------------- | ------ | ------- |
| `head`, adopted | 0.2129 | 0.204 | 5.90 | 0.467 | 0.7681 | 0.8289 |
| **`head +cal`, adopted now** | **0.1785** | **0.121** | **2.17** | **0.377** | **0.7681** | **0.8289** |
| `probe` | 0.1862 | 0.142 | 2.63 | 0.426 | 0.7628 | 0.7948 |
| `probe +cal` | 0.1736 | 0.110 | 1.39 | 0.376 | 0.7628 | 0.7948 |
| `probe +cal nested` | 0.1752 | 0.086 | 1.56 | 0.377 | 0.7628 | 0.7948 |
| `probe[cal]`, report §5.6 | 0.1955 | 0.180 | 4.58 | 0.420 | 0.7892 | 0.8247 |

Observed prevalence is 0.377. Paired against the adopted pipeline, `head +cal` improves the Brier
score by **0.0344, better on 25 of 25 folds, p < 0.00001**. PR-AUC and ROC-AUC are **identical to
the last decimal the artifact stores**, on every one of the 25 folds, which is the monotonicity
check passing. The rule is met on all three conditions and the change is adopted.

Two things in that table are worth more than the verdict. First, **branch-level calibration barely
helps the fused score's calibration**: `probe[cal]` still has a slope of 4.58 and the second-worst
ECE in the table. Calibrating one input of an average does not calibrate the average, which is the
argument of §8.2 arriving as a measurement. Second, **`probe +cal` is the best-calibrated arm in
the project**, slope 1.39 and ECE 0.110, and it is still not adopted, because adopting it would
change the ranking for a PR-AUC difference the cohort cannot resolve (0.7628 against 0.7681,
p = 0.63 in report §5.6). The project's rule about unresolvable differences applies to improvements
it would like as much as to ones it would not.

### 8.4 The shortcut audit

The deployed calibrator is fitted on the training breasts' own out-of-fold fused scores. That is
the same residual optimism `src.fusion` documents for `stack_lr`: a training row's score came from
a model that never saw that row, but may have seen rows in this fold's test split. No label leaks
and the independence is imperfect, so the question is how much the shortcut buys that it has not
earned.

Both rows below calibrate the **same** probe-based score, so the only thing that varies is where
the calibrator's training data came from:

| fit | Brier change | folds | p |
| --- | ------------ | ----- | - |
| cheap, on the training split's out-of-fold scores | -0.0126 | 21/25 | 0.0006 |
| nested, on an inner patient-grouped cross-validation | -0.0109 | 22/25 | 0.0003 |
| **cheap minus nested** | **-0.0017** | 16/25 | **0.26** |

**The shortcut is worth 0.0017 Brier and that is inside noise.** The cheap fit may therefore be
used, which matters because the honest version is only affordable with a frozen probe: a nested fit
around the trained head would need 125 further GPU training runs.

### 8.5 The one thing that gets worse, and why it is not a cost

Accuracy falls 0.053 (p = 0.002) and F1 falls 0.153 (p = 0.00006). Both are computed at a **fixed
0.5 threshold**, and that is the whole explanation: calibration correctly shrinks the scores toward
the base rate, so fewer breasts cross 0.5, and recall falls from 0.666 to 0.453 with it. On the
uncalibrated score, 0.5 happened to sit at a fairly sensitive point; on the calibrated one it sits
well above the 0.377 prevalence.

Nothing real is lost, because the ranking is bit-identical: at any **matched** sensitivity the two
pipelines select exactly the same breasts. The operating point is chosen by scanning the score, so
the bundle's own threshold moved with the scale, from 0.450 to **0.263** at 90% sensitivity. The
honest reading is the reverse of a cost: this is a demonstration that the project's own
accuracy, precision, recall and F1 columns, which every table since stage 2 has reported at a 0.5
cut, were never meaningful for an uncalibrated model. They are kept for continuity and should not
be compared across arms whose scales differ.

### 8.6 What shipped

`python -m src.export_model` now fits the calibrator on the **pooled per-repeat** out-of-fold fused
scores, 570 rows, rather than on the repeat-averaged vector. Averaging five repeats narrows the
distribution, so a calibrator fitted on it would be calibrated for a score the application never
produces: live traffic is scored once, by one model. On that basis the slope goes 5.55 to **1.22**
and the mean predicted probability 0.467 to **0.377** against an observed 0.377.

The bundle gains no new file and no new dependency: two numbers in `bundle.json`, applied as
`expit(slope · logit(p) + intercept)`. `src.predict` applies them and **refuses to apply them to a
one-branch score**, which would be out of distribution, warning instead that the number is a
ranking score rather than a calibrated risk. The deployment's operating points are re-derived from
the recalibrated vector and are slightly less optimistic than the ones they replace, because the
pooled basis is wider than the averaged one:

| point | threshold | sensitivity | specificity | PPV | NPV |
| ----- | --------- | ----------- | ----------- | --- | --- |
| `youden` | 0.329 | 0.865 | 0.690 | 0.628 | 0.894 |
| **`sensitivity_90`, default** | **0.263** | **0.902** | **0.623** | **0.591** | **0.913** |
| `sensitivity_95` | 0.161 | 0.953 | 0.369 | 0.478 | 0.929 |
| `prevalence` | 0.377 | 0.823 | 0.718 | 0.639 | 0.870 |

Figure `recalibration.png` draws both halves of the change.

---

## 9. Character n-grams, and the English columns that are not a cheap experiment

§10 ranked two text ideas first and cheapest. One of them is measured here and refused. The other
turns out to have been mis-costed.

### 9.1 Four arms, because a grid is what this cohort punishes

`src.text_tuning` searched 288 word-level configurations and found nothing, but every one of them
tokenised the same way. These reports are Romanian, written by several radiologists, with
inconsistent diacritics and heavy inflection: `ganglioni`, `ganglionar`, `ganglionara` and
`limfoganglionar` share a stem that a word-level vectoriser treats as four unrelated types.
Character n-grams are the textbook answer and cost minutes.

Four arms fixed before the run, not a grid, because `text_tuning` measured what a grid costs here:
selection optimism of **+0.023 PR-AUC**, larger than any effect being looked for. The three
comparisons against the baseline are Holm-corrected. The rule: adopt only if PR-AUC beats the
adopted text branch at Holm-corrected p < 0.05 **and** the fused pipeline improves too.

### 9.2 Results

| arm | features | text PR-AUC | fused PR-AUC | text delta | folds | p |
| --- | -------- | ----------- | ------------ | ---------- | ----- | - |
| word 1-2, adopted | 792 | **0.6925** | **0.7681** | | | |
| `char_wb` 3-5 | 4922 | 0.6653 | 0.7621 | -0.0272 | 10/25 | 0.101 |
| `char_wb` 2-6 | 6982 | 0.6603 | 0.7490 | -0.0322 | 9/25 | 0.067 |
| word + `char_wb` 3-5 | 5707 | 0.6877 | 0.7568 | -0.0048 | 13/25 | 0.773 |

**Every character arm loses, none of them significantly, and nothing is adopted.** The union arm is
the informative one: it contains the baseline's 792 features as a subset and still comes out 0.005
below it, which says the 4915 character features are not adding signal but are diluting the
weighting of the word features that carry it. The adopted word-level analyser stands. This is the
eleventh candidate refused since stage 4.

One confound is recorded rather than resolved: `stop_words` is silently inert for a character
analyser in scikit-learn, so the character arms also drop the Romanian stop-word list. No arm here
separates analyser from stop words, and if a character arm had won, that separation would have been
the next run.

### 9.3 The English translations are not the hour the queue claims

§10 ranks "English clinical encoders on the English columns" first at "CPU, under an hour". That
estimate is wrong, and the reason is worth recording because the naive version of this experiment
would produce a spectacular and worthless result.

`metadata.csv` does carry `Mammography report_English` and `Ultrasound report_English`, and
`src.rdbmc.load` reads only the `_Original` columns, so the translations are genuinely unused. But
two pieces of machinery between the column and the model are Romanian by construction:

- **`src.reports.segment` is Romanian-only.** Its side markers are built from `stang`, `drept`,
  `stg`, `drt` and a region vocabulary of `san`, `axila`, `adenopatie` and so on. English text would
  not segment, so each breast would receive its sibling's findings too, which is the leak
  `src.reports` exists to prevent.
- **`src.labels.scrub_nodal` is Romanian-only**, and this is the dangerous one. Its vocabulary is
  `adenopatie axilara`, `ganglion`, `limfoganglionar`, `metastaz`. Run over an English report it
  removes **nothing**, so an English arm would be trained and scored on text that states the
  radiologist's reading of the axilla. It would score far above the Romanian branch and the number
  would be a paraphrase of the label.

So the experiment needs an English marker set, an English nodal vocabulary, and a validation that
the scrub actually fired, before it can produce a number worth reading. That is half a day plus an
audit, not an hour, and it is re-ranked accordingly in §10.

---

## 10. The queue, ranked, with what each would cost

Nothing below has been run. The ranking is by expected gain per unit of effort. **Six items have
left this list since it was written**, all but one of them refused: numeric extraction from the
reports in §4, tomosynthesis in §5, in-domain pretraining in §6, the axillary crop in §7, character
n-grams in §9, and the clinical operating point, which §8 delivered. The heading of this section
used to say the bottleneck was representation quality and input. §6 closed the representation half
of that three times over, and §5 and §7 closed the two best input ideas, so the ranking below
should be read as considerably less confident than when it was written. One candidate not on the
list is the only one a reader has asked for since: a **jointly trained multimodal model**, one
network over pixels and text with the fusion learned rather than fixed. Feature-level concatenation
of frozen embeddings already matches late fusion at p = 0.87, so the expectation is low, but it has
not been measured.

| # | Candidate | Why it might work | Cost |
| - | --------- | ----------------- | ---- |
| 1 | **Unfreeze `layer4`** | every adenopathy run used `--trainable-blocks 0`; the flag exists and has never been exercised here | one run, expect overfitting |
| 2 | **English clinical encoders on the English columns** | 113 of 114 breasts have a translation the pipeline ignores, and the three encoders that lost were all Romanian or multilingual | **half a day plus an audit**, not the hour this said before: see §9.3 |
| 3 | **CLAHE preprocessing arm** | standard in mammography, and the sibling collection ships CLAHE variants | probe screen, then one run |
| 4 | **Attention-based MIL pooling** | the mean over views is nearly a no-op while 86 breasts have one view; and §5 showed an unweighted mean is what lets a weak view hurt; there is now little left for it to weight | one run |
| 5 | **A GNN over image tiles** | the project brief names Transformer and GNN architectures explicitly and the bibliography lists the graph-CNN papers, one of which predicts axillary nodal metastasis directly; expected to lose at this cohort size, and worth measuring and reporting as such | two days |

Alongside the modelling, these would strengthen the result without moving the mean, which is the
honest use of a cohort that cannot resolve 0.02. Two of the three are now done:

- ~~A **clinical operating point**~~: delivered in §8. Four thresholds with sensitivity,
  specificity, PPV and NPV, and the expected calibration error that made them meaningful. A
  decision curve is still missing.
- ~~**Patient-level bootstrap intervals** and a subgroup breakdown~~: delivered by
  `src.intervals`, written up in report §5.6 and §5.8. **The result is uncomfortable and belongs
  in the headline rather than in a queue:** resampling patients rather than folds, the fusion gain
  over text is +0.116 [+0.002, +0.216] on PR-AUC, which excludes zero by a hair, and
  **+0.034 [-0.028, +0.095] on ROC-AUC, which does not**. By subgroup the gain is +0.250 in women
  53 and over and **-0.033 in women under 44**, on 38 breasts with 14 positives.
- A **nested protocol** for the headline. Still not done and **probably never affordable here**:
  re-selecting epochs, resolution and backbone inside every outer fold costs 25 times the GPU time
  of this entire stage. Report §5.6 carries the measured +0.023 optimism bound explicitly instead,
  which is the honest substitute.

The repository also still has zero tests.

## 11. What will not be retried

Refused on a paired test over the shared folds, and not to be reopened without new data:

1536px input, max pooling, the frozen probe as the fused branch, the 288-configuration text search,
bicubic resampling, DINOv2, three Romanian and multilingual text encoders, the coded tumour
descriptors, the `nomogram` and `full` pathology arms, tumour size extracted from the reports in
all four of its readings, the tomosynthesis previews, alone, added everywhere, and added only
where a second view was missing, in-domain pretraining both as BatchNorm adaptation and as a
fine-tune of `layer4`, the axillary crop in all three of its framings, and now character n-grams
at 3 to 5, at 2 to 6 and unioned with the word features. Feature-level fusion matches late
fusion at p = 0.87 and is not adopted for that reason rather than for a bad score.

## 12. Reproducing this stage

```bash
cd software-solution/ai
python -m src.pathology_baseline            # the three arms and the missingness diagnostic
python -m src.pathology_baseline --fusion   # every fused comparison in §3.4
python -m src.figures --only pathology      # the figure

python -m src.size_baseline --show 12       # the extraction, printed per breast for auditing
python -m src.size_baseline --fusion        # the screen, the four arms and every comparison in §4.3

python -m src.fetch_tomo --cohort           # 5.0 GB of DICOM read, 218 previews kept, volumes deleted
python -m src.tomo_probe --fusion           # the four arms of §5.2, in a cache of their own

python -m src.indomain --epochs 30 --fusion # the two arms of §6.3, in a cache of their own
python -m src.axilla_probe --fusion         # the four arms of §7.2, four caches of their own

python -m src.calibration                   # the five arms of §8.3 and the audit of §8.4
python -m src.figures --only recalibration  # the figure
python -m src.text_variants                 # the four analyser arms of §9.2, ~2 minutes CPU
python -m src.export_model                  # refit the bundle with the calibrator of §8.6
```

`src.indomain` is the only module here that trains anything, and it pins `cudnn.deterministic`,
disables cuDNN benchmarking and seeds the dataloader workers. Without those three lines two runs
with the same seed returned held-out AUCs of 0.714 and 0.675 and fused scores of 0.589 and 0.602,
which did not move the verdict but is not a number worth quoting to three decimals. With them, two
consecutive runs are byte-identical. `src.image_baseline` does not set them, so the trained image
branch carries the same small uncertainty, which is worth knowing when its 0.605 is compared with
anything.

Results land in `artifacts/pathology_metrics.json`, `artifacts/size_metrics.json` and
`artifacts/tomo_metrics.json`, `artifacts/indomain_metrics.json` and
`artifacts/axilla_metrics.json`, `artifacts/calibration_metrics.json` and
`artifacts/text_variants_metrics.json`, which hold all 25 per-fold values for every row of §3.4,
§4.3, §5.2, §6.3, §7.2, §8.3 and §9.2, so the paired tests can be recomputed without a GPU and without the images. The first two need no GPU at all: both branches are logistic regressions over at
most 41 columns, and the image branch enters only as its committed out-of-fold predictions. The
tomosynthesis probe does one forward pass per image. Only the last trains anything, and 30 epochs
over 181 images at 768px is about ten minutes on a GTX 1080.
