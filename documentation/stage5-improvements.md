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
English translations and tomosynthesis reconstructions the pipeline ignores. The first of those has
now been measured, and it produced the most uncomfortable result of the project so far: two columns
copied off a spreadsheet are statistically indistinguishable from the image branch.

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

## 3. The improvement measured in this stage: biopsy histopathology as a branch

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

## 4. The queue, ranked, with what each would cost

Nothing below has been run. The ranking is by expected gain per unit of effort, given that the
bottleneck is representation quality and input, not estimator choice.

| # | Candidate | Why it might work | Cost |
| - | --------- | ----------------- | ---- |
| 1 | **Tomosynthesis reconstructions for the cohort** | fixes the one-view problem for 86 of 114 breasts and resolves the axilla far better than a 2D projection; same CC BY 4.0 licence | about 4 GB fetch, one cache build, one 45-minute run |
| 2 | **In-domain pretraining on all 494 images** | 352 same-scanner images are unused and carry BI-RADS, density and malignancy labels; multi-task or self-supervised, this is the domain answer to "a smarter embedding" that DINOv2 did not test | one GPU afternoon |
| 3 | **Axillary crop at native resolution** | the saliency work proved the branch looks high in the frame; a 1024px crop fed at 768 keeps about 4 times the resolution where the nodes are, and the 1536px failure does not refute it because that changed scale rather than field of view | one cache build, one run |
| 4 | **English clinical encoders on the English columns** | 113 of 114 breasts have a translation the pipeline ignores, and the three encoders that lost were all Romanian or multilingual | CPU, under an hour |
| 5 | **Character n-grams in the text branch** | the 288-configuration grid searched word n-grams only, and Romanian morphology with inconsistent diacritics is the textbook case for char 3 to 5 | minutes |
| 6 | **Numeric extraction from the reports** | tumour size in millimetres is not a column in the sheet and is the strongest classical nodal predictor; TF-IDF sees "18" as a token rather than a magnitude | half a day of rules, then minutes |
| 7 | **Unfreeze `layer4`** | every adenopathy run used `--trainable-blocks 0`; the flag exists and has never been exercised here | one run, expect overfitting |
| 8 | **CLAHE preprocessing arm** | standard in mammography, and the sibling collection ships CLAHE variants | probe screen, then one run |
| 9 | **Attention-based MIL pooling** | the mean over views is nearly a no-op while 86 breasts have one view; it becomes meaningful only after candidate 1 | one run, after 1 |
| 10 | **A GNN over image tiles** | the project brief names Transformer and GNN architectures explicitly and the bibliography lists the graph-CNN papers; expected to lose at this cohort size, and worth measuring and reporting as such | two days |

Alongside the modelling, three things would strengthen the result without moving the mean, which is
the honest use of a cohort that cannot resolve 0.02:

- A **nested protocol** for the headline, so the quoted number is not the selection-optimistic one.
- A **clinical operating point**: sensitivity at fixed specificity, negative predictive value for
  rule-out, expected calibration error and a decision curve. This is what a radiologist judges, and
  the project currently reports none of it.
- **Patient-level bootstrap intervals** and a subgroup breakdown by BI-RADS, density and age.

The repository also still has zero tests.

## 5. What will not be retried

Refused on a paired test over the shared folds, and not to be reopened without new data:

1536px input, max pooling, the frozen probe as the fused branch, the 288-configuration text search,
bicubic resampling, DINOv2, three Romanian and multilingual text encoders, the coded tumour
descriptors, and now the `nomogram` and `full` pathology arms. Feature-level fusion matches late
fusion at p = 0.87 and is not adopted for that reason rather than for a bad score.

## 6. Reproducing this stage

```bash
cd software-solution/ai
python -m src.pathology_baseline            # the three arms and the missingness diagnostic
python -m src.pathology_baseline --fusion   # every fused comparison in §3.4
python -m src.figures --only pathology      # the figure
```

Results land in `artifacts/pathology_metrics.json`, which holds all 25 per-fold values for every row
of §3.4, so the paired tests can be recomputed without a GPU and without the images.
