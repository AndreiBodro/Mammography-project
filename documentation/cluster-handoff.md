# Handoff — MIRPR breast-cancer project, continuing on the UBB cluster

> **Read [`NEXT-SESSION.md`](NEXT-SESSION.md) first.** It is one screen: current state, what is
> done and still open, and what to do next. This file is the long record behind it, kept because
> it holds the exact commands, the artifact paths and the reasoning behind every adopted choice.

**Written:** 2026-11-22 · **Revised:** 2026-11-29, 2026-11-30 and 2026-12-05, through stage 5
· **For:** a Claude Code session on the UBB GPU cluster
· **Repo:** `LauraDiosan-CS/mirpr-2026-2027-mirpr-group-2`
**Branch:** `feat/stage3-adenopathy-data` (35 commits ahead of `main`, pushed at `0c34df9` —
`git pull` gets everything)

> **Where this stands: stages 3 and 4 are finished, and every graded criterion is met.** Modelling is
> done rather than paused. There is no queued experiment. The cheap ideas that were still open a week
> ago have all been tried, and the three modelling ones came back negative. What is left is stage 5,
> integrating the chosen model into the application, plus two tasks that are not modelling at all:
> the adipose licence and axilla annotations. Read §2 for the result and §4's "Start here" for the
> only live task.
>
> **What the 2026-11-29 revision changed.** §2, §4's framing and §9 were rewritten, because they
> still read as though the image branch were unbuilt and steps 1 to 4 lay ahead. The step records
> inside §4 are kept as they were: they hold the commands, the artifact paths and the reasoning a
> re-run needs. §3, §5, §6 and §7 are unchanged.
>
> **What the earlier 2026-11-22 revision changed.** The first version assumed "the full RDBMC dataset
> unzipped locally". That was wrong: the dataset in the home directory is the **adipose (RABMC)**
> collection, and no loader in the repo parses its `metadata.csv`. §3 and §7 were rewritten
> accordingly and §4's step 1 no longer assumes data that was not there. The dense collection has
> since been fetched properly and everything in §3's checklist now passes.

---

## 0. Read these first, in this order

Do not re-derive any of this; it is all written down.

| Path | Why |
| ---- | --- |
| `documentation/stage4-improvements.md` | **the stage-4 deliverable** — every improvement tried and why each was adopted or refused, the three-criteria analysis, the model chosen for stage 5, worked right/wrong examples |
| `documentation/report.md` §5 | the graded write-up of stages 3 and 4 |
| `software-solution/ai/README.md` (stage-3 section) | data model, cluster workflow, results table |
| `documentation/adenopathy-research.md` | the task, clinical mechanism, prior work, §4 leakage audit, §7 design decisions |
| `documentation/stage3-plan.md` | the patient-level split defect and its fix (now implemented) |
| `software-solution/ai/artifacts/text_baseline_metrics.json` | every measured text result |
| module docstrings in `software-solution/ai/src/` | each explains *why*, not just what — `reports.py`, `labels.py`, `image_baseline.py` especially |

---

## 1. The task

Given a mammogram of a breast with a known tumour plus the accompanying Romanian radiology
reports, predict whether the patient has **axillary adenopathy** (lymph-node involvement) at the
time of surgery. Binary classification at the **breast** level — the axilla is ipsilateral. No
segmentation.

This is a pivot from the original stage-1/2 task (normal vs abnormal on DMID), agreed with the
radiologist. The old DMID pipeline still exists in `src/data.py`, `src/train.py`,
`src/download.py`, `src/metadata.py` — leave it alone, it backs the stage-1/2 report.

---

## 2. State of play

### The delivered result

Breast level, 5×5 repeated `StratifiedGroupKFold` grouped on the namespaced patient id, so 25
evaluations. Dense collection only: 114 breasts, 110 patients, 43 positive, 37.7% prevalence.

| Branch | ROC-AUC | PR-AUC |
| ------ | ------- | ------ |
| text, TF-IDF + logistic regression, nodal sentences scrubbed | 0.801 ± 0.085 | 0.693 ± 0.113 |
| image, ResNet-50 linear probe, 30 epochs, 768px | 0.645 ± 0.109 | 0.605 ± 0.119 |
| **fusion, `mean` — adopted, and the model carried into stage 5** | **0.829 ± 0.068** | **0.768 ± 0.082** |

**This is the answer to the research question, and it is positive.** Fusion beats text alone by
**+0.076 PR-AUC on 23 of 25 folds (p < 0.001)**, even though the image branch on its own scores 0.087
PR-AUC *worse* than text. The calibrated null is **0.513 ± 0.087**, not 0.5.

The adopted pipeline end to end: percentile-window the mammogram, crop to tissue, standardise
laterality chest-wall-left, LANCZOS down to a 1024px cache, bilinear to 768px, feed an ImageNet
ResNet-50 with every block frozen, train a linear head for 30 epochs, mean-pool the image scores to
the breast; separately vectorise the Romanian reports with TF-IDF and classify with logistic
regression; average the two probabilities. Nothing in that chain is fitted on a test fold.

### What stage 4 changed, and what it refused

Two changes were adopted. The **BatchNorm fix** (trap §5.10) is the one that matters — it moved the
image branch from below chance to a real signal. **384 → 768px** is the largest single gain of the
stage, +0.055 PR-AUC (p = 0.010).

Five candidate changes were refused, each on a paired Wilcoxon over the shared folds rather than a
difference of means:

| Candidate | Paired result | Verdict |
| --------- | ------------- | ------- |
| 1536px input | −0.073 PR-AUC, worse on 22/25 (p = 0.0001) | rejected |
| max pooling instead of average | −0.059 at 1536px (p = 0.0002), −0.055 at 768px (p = 0.005) | rejected |
| frozen probe as the fused branch | −0.005 (p = 0.63), though the branch alone is +0.065 better | not adopted |
| Platt-calibrated probe fusion | +0.021 (p = 0.35) | measured, not claimed |
| 288-config search of the text branch | −0.008 nested (p = 0.26) | rejected |
| bicubic cache instead of LANCZOS | probe +0.0105 (p = 0.0088), **trained head −0.002 (p = 0.94)** | rejected |
| DINOv2 instead of ImageNet ResNet-50 | −0.053 PR-AUC (p = 0.055) | rejected |
| three Romanian/multilingual text encoders | −0.064 / −0.088 / −0.089 (all p ≤ 0.007) | rejected |
| coded tumour descriptors as a third branch | −0.117 PR-AUC fused (p = 0.0007) | rejected |
| feature-level fusion instead of late fusion | +0.009 (13/25, p = 0.87) | matches, not adopted |
| biopsy pathology, 10- and 41-feature arms | -0.048 (p = 0.017) and -0.125 (p < 0.0001) | rejected |
| biopsy pathology, `grade_only` (2 features) | +0.011 fused (17/25, p = 0.41) | **matches, and see below** |

§4's step records carry each one in full, with the commands. **Grad-CAM closes the explainability
criterion**, and for this architecture it is exact rather than approximate.

**Three independent results say the binding constraint is cohort size, not modelling:** a 0.021
difference the cohort cannot resolve, a measured selection optimism of 0.023 of the same magnitude,
and a tuning failure caused directly by having only ~91 training breasts per fold.

### The text branch across cohorts

| Cohort | n breasts | Prevalence | ROC-AUC | PR-AUC |
| ------ | --------- | ---------- | ------- | ------ |
| **dense only** | 114 | 37.7% | **0.801 ± 0.085** | **0.693 ± 0.113** |
| adipose only | 86 | 50.0% | 0.709 ± 0.102 | 0.735 ± 0.115 |
| pooled | 200 | 43.0% | 0.745 ± 0.074 | 0.667 ± 0.088 |

**Dense-only is the honest headline.** Single collection, curated label, leakage gap −0.003. The
other two rows need the adipose collection, so they are licence-blocked (§7), and they are quoted
from the committed artifact because they cannot be rebuilt on this box (trap §5.11).

### Verified on the cluster (2026-11-22)

Everything in §3's checklist passes. Cohort reproduces the documented figures exactly — 569 lesion
rows → 448 breasts / 244 patients, cohort **114 breasts / 110 patients / 43 positive / 37.7%** — and
the text headline reproduces at **0.801 ± 0.085**. All **494** dense 2D mammograms are on disk
(2.4 GB, zero failures, every file validated as real PNG bytes), covering 142 images over all 114
cohort breasts, and the 1024px preprocessing cache is built (210 MB).

**Acquisition is uniform and does not leak.** `pngs/image_info.csv` gives per-image DICOM fields for
all 494: every one is 12-bit stored in unsigned `uint16`, `bits allocated` 16, no MONOCHROME1
inversion — which is the assumption `images.py` percentile-windowing rests on, now checked rather
than assumed. There are two detector geometries, 4096×3328 (396 images) and 3328×2560 (98), so
geometry was tested as a confound in the manner of trap §5.4 and **came back clean**: per breast
35.0% positive against 38.3%, Fisher exact p = 1.0 (per image p = 0.37). It is also near-constant
within a patient — 2 of 110 patients mix geometries — so the grouped split contains it regardless.

### Diagnostic only (CPU, not a result)

Frozen ResNet-50 trunk + logistic regression on pooled features: breast-level ROC-AUC **0.630**.
Reproduced on the cluster on 2026-11-22 at **0.630 ± 0.090** (PR-AUC 0.597 ± 0.102, 2 of 25 folds
below 0.5) under the identical fold structure, so this number is solid. It is now a committed module
rather than an ad-hoc script — `python -m src.feature_probe` — and should be re-run after **any**
change to the training loop, the preprocessing or the transforms, because it is the control that
caught trap §5.10. The harness null was
calibrated over 20 label shuffles at **0.513 ± 0.087** per-fold and **0.507 ± 0.083** pooled, so
the evaluation is unbiased.

> **Correction — it was a bug, not undertraining.** An earlier version of this section said a
> `--smoke` run scoring 0.433 "was undertraining (≈14 gradient steps), not a bug". That was wrong,
> and it cost 100 minutes of GPU time to find out: running 30 and 60 epochs — 15 to 30× the
> gradient steps — gave **0.423** and **0.458**, still below the null, with **10 of 10**
> repeat-level evaluations under 0.5 (p ≈ 0.001 against a true null). The cause was frozen
> BatchNorm; see trap §5.10. With the fix, measured like-for-like over the same 25 folds, the same
> configuration scores **0.593 ± 0.116** at 30 epochs and **0.598 ± 0.116** at 60 — consistent with
> the scikit-learn probe above. (An earlier revision quoted **0.607 ± 0.075** here. That came from a
> single-repeat, 5-fold confirmation run, so it was not comparable with the 25-fold 0.423 / 0.458 it
> was set against; the full-protocol numbers replace it.) The lesson the first version drew — "below chance
> means undertraining" — was the wrong one: two routes to the same frozen features disagreeing by
> 0.2 was the signal, and comparing them was what found it.

### Not built

Nothing here blocks stage 5.

- **Feature-level fusion** — concatenating the 2048-d image embedding with the TF-IDF vector instead
  of averaging two probabilities. `adenopathy-research.md` §6.5 recommends it, and the reference
  study found it beat probability averaging. It needs a GPU pass that writes penultimate-layer
  features out. Better attempted on a larger cohort than this one.
- **A backbone trained at higher resolution, or per-tile classification.** The 1536px failure is in
  the representation and not the reduction (§4, step 2), so a different head will not rescue it.
- **A loader for the adipose data already on disk** (§7). Unwritten rather than blocked.
- **Tests.** There are currently zero in the repo.
- **Plots.** No ROC or PR curves and no confusion-matrix figures. matplotlib is not installed on this
  box, which is why `gradcam.overlay` is hand-rolled numpy and PIL. Every fold-wise score needed to
  draw them is already in `artifacts/*.json`, so this is half an hour of work if the presentation
  wants figures.
- **`documentation/DEMO.md` is stale** — it predates stage 3 entirely.

---

## 3. Environment setup on the cluster

**On the current cluster box, this is already done** — venv at `/bigdata/<account>/venv`, dense
data fetched into the repo's own `data/` tree, cache built. Skip to "Verify before anything else".
What follows is for a fresh machine.

### The torch constraint — read before installing

> The GPU here is a **GeForce GTX 1080, compute capability sm_61 (Pascal)**. Current torch wheels
> have dropped Pascal: `torch 2.15.0+cu132` builds only sm_75 and up and dies at the first
> convolution with `CUDA error: no kernel image is available for execution on the device`. The
> README's usual advice to "install the build matching `nvidia-smi`" leads straight to an unusable
> install, because `nvidia-smi` here reports driver 580 / CUDA 13.0 and the *driver* version is
> irrelevant — the GPU **generation** is the binding constraint.

```bash
# exactly what requirements.txt pins; the cu126 index has no 2.15.0 at all, so 2.14.1 is the ceiling
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r software-solution/ai/requirements.txt
```

Then prove it with a real kernel launch, not the arch list — `get_arch_list()` shows `sm_60` and no
`sm_61`, which is fine (cubins are forward-compatible across minor versions within an
architecture), so the list alone is misleading either way:

```bash
python -c "import torch; x=torch.randn(1,3,64,64,device='cuda'); \
  print(torch.nn.Conv2d(3,8,3).cuda()(x).shape)"
```

### Getting the data

No environment variable is needed if you let the code use its defaults — the fetchers write into
`software-solution/ai/data/`, which is where `src/paths.py` looks. Point `MIRPR_RDBMC_DIR` at a
directory **only** if the data lives elsewhere, and then it must be the directory *directly*
containing `metadata.csv` and `pngs/`.

```bash
cd software-solution/ai
python -m src.fetch_images          # 494 2D mammograms, ~2.4 GB
```

> ### The dense collection needs no Kaggle account
>
> **This corrects what the first half of the 2026-11-22 session concluded, and it is worth reading
> before repeating that work.** Re-tested at the end of that session with `HOME` pointed at an empty
> directory and `KAGGLE_API_TOKEN` unset: the root metadata files, the undocumented
> `pngs/image_info.csv`, a folder listing of `pngs/` (all 989 entries) and a **full 7 MB PNG** all
> downloaded fine, through the plain URL and through `kagglehub.dataset_download`, and
> `fetch_images.fetch_one` fetched real validated PNGs end-to-end with no credentials.
>
> `src/fetch.py` previously documented "Images need a token — anything under `img/` or `pngs/`
> returns 404 unauthenticated", and an afternoon of authentication work was built on that. It is not
> true now, either because the dataset's visibility changed or because the original 404 had another
> cause. `download()` no longer refuses locally when no token is present; it attempts the fetch and
> only explains the login route if the fetch actually fails.
>
> **A fresh clone can reproduce the entire dense pipeline with no Kaggle account.** Try it that way
> first.

**The adipose collection is genuinely different** — a private share, not a public dataset — so it
does need credentials. If a token is ever needed again, the one route that works is the CLI's
headless OAuth flow:

```bash
pip install kaggle && kaggle auth login --no-launch-browser
```

It prints a URL; approve it in a logged-in browser and paste the resulting code **back into the
waiting CLI prompt** — that process holds the PKCE verifier, so the code is useless anywhere else.
Two dead ends, both tested, do not retry them: the API-token page is unavailable to this account
(so there is no `kaggle.json` route), and exported browser cookies are rejected — `/api/v1/` 404s on
every auth-header variant because it accepts only real API tokens, never web sessions. The access
token expires about hourly and nothing here can refresh it, but every fetch is idempotent, so an
expiry mid-run just means log in again and re-run.

**Optional, and worth setting on a shared or quota'd filesystem:**

```bash
export MIRPR_CACHE_DIR="$SCRATCH/mirpr-cache"  # preprocessing cache (210 MB at 1024px)
export TORCH_HOME="$SCRATCH/torch"             # ImageNet weights (~300 MB for 3 backbones)
```

**Exports in an interactive shell do not reach a batch job.** Put them in the job script, or in
`~/.bashrc` for interactive use.

**Pre-fetch ImageNet weights on a login node** — compute nodes are usually firewalled and the
first GPU job will otherwise die on a network error:

```bash
python -c "from torchvision import models as m; \
  m.resnet50(weights=m.ResNet50_Weights.IMAGENET1K_V2); \
  m.convnext_tiny(weights=m.ConvNeXt_Tiny_Weights.IMAGENET1K_V1); \
  m.efficientnet_v2_s(weights=m.EfficientNet_V2_S_Weights.IMAGENET1K_V1)"
```

### Verify before anything else

```bash
cd software-solution/ai
python -m src.paths          # prints every resolved path + whether it exists; MISSING = wrong var
python -m src.images         # build preprocessing cache (494 images; ~8 min CPU-bound)
python -m src.image_baseline --smoke # ~1 min on GPU; proves the node works
```

**`python -m src.run_text_baseline` does not finish on a dense-only machine.** Three of its five
configurations (`pooled_both_tracks`, `pooled_histology_labels`, `adipose_only`) and the
`cross_collection` comparison all need the adipose collection, which is licence-blocked. To check
the dense headline reproduces — it should give exactly **0.801 ± 0.085** ROC-AUC and
**0.693 ± 0.113** PR-AUC, with randomforest at 0.786 / 0.637 — call the branch directly:

```bash
python -c "from src import cohort, text_baseline; c = cohort.build(collections=('dense',)); \
  r = text_baseline.evaluate(c, 'tfidf+logreg'); \
  print(round(r.mean('roc_auc'), 3), round(r.std('roc_auc'), 3))"
```

---

## 4. The record of what was done, and the one task left

> **Start here.** All four steps below are **done**. The live task is **stage 5: integrating the
> adopted model into the application** — `mean` fusion over the 768px ResNet-50 image branch and the
> TF-IDF text branch. §6.4 of `stage4-improvements.md` gives the reasoning for that choice and §6.2
> its size and inference cost. Stage 5 needs no GPU training, only one forward pass per image.
>
> **Do not start a new experiment to push the number up by tuning.** The cheap *tuning* ideas are
> spent, and §2 explains why the next real gain is more breasts rather than more hyperparameters.
> That conclusion survived stage 5, but stage 5 also found it was answering the wrong question:
> the pipeline was reading about fifteen of `metadata.csv`'s 49 columns and 142 of the 494
> mammograms on disk. **More columns and more views of the breasts we already have** is the same
> category of gain as more breasts, and it is not spent. `documentation/stage5-improvements.md` §7
> ranks what is left, with the cost of each. If a number has to move, that queue and the adipose
> licence are the honest routes.
>
> The step records that follow are kept because they hold the exact commands, the artifact paths and
> the reasoning behind every adopted choice. Read the relevant one before re-running anything.

### Step 1 — Image baselines, properly trained

**Done — both the epoch sweep and the headline.** Kept here because the reasoning and the exact
commands are what a re-run needs.

`~/mirpr-runs/epoch_probe.sh` ran resnet50 at 15 / 30 / 60 epochs over the full 5 × 5 folds
(artifacts in `~/mirpr-runs/bnfix_resnet50_ep{15,30,60}/`), and **30 epochs** was adopted. The means
alone do not justify that — 0.580 / 0.593 / 0.598 ROC-AUC across a fold-to-fold sd of ~0.12 — so the
choice came from a **paired** Wilcoxon over the 25 shared folds: 15 → 30 gains PR-AUC +0.017 on 18
of 25 folds (p = 0.012), 30 → 60 gains +0.003 (p = 0.40). Compare configurations paired here, never
by their means; the folds are identical by construction and throwing that away wastes most of the
statistical power this cohort has.

`~/mirpr-runs/headline.sh` then ran the comparison, 90 minutes, writing the repo's own
`artifacts/image_baseline_metrics.json`:

```bash
python -m src.image_baseline --backbone all --epochs 30 --trainable-blocks 0
```

| blocks=0, 30 epochs | ROC-AUC | PR-AUC | p vs null |
| --- | --- | --- | --- |
| resnet50 | 0.593 ± 0.116 | 0.552 ± 0.117 | 0.004 |
| convnext_tiny | 0.571 ± 0.137 | 0.553 ± 0.127 | 0.025 |
| efficientnet_v2_s | 0.559 ± 0.105 | 0.517 ± 0.111 | 0.055 |

The three are **not** separable from one another (every pairwise p = 0.24–0.98 bar
efficientnet-vs-resnet50 on PR-AUC, p = 0.042); what is established is that the branch beats the
calibrated null with the first two. resnet50's folds reproduced the sweep's 30-epoch run
**bit-identically** (max per-fold difference 0.0), which is the seeding working as intended.

Keep `--trainable-blocks 0` — see the trap in §5. Writes `artifacts/image_baseline_metrics.json`,
so give each configuration its own `MIRPR_ARTIFACT_DIR` or the second run overwrites the first.

**Launch long runs detached** (`tmux`, `screen`, or `nohup`). A 25-fold run is ~50 minutes and an
interactive session will not reliably outlive it.

### Step 2 — The resolution experiment

**Done at 768px, and it is the largest single gain of the whole stage.** `~/mirpr-runs/resolution.sh`,
45 minutes:

```bash
python -m src.image_baseline --backbone resnet50 --epochs 30 --trainable-blocks 0 \
        --input-size 768 --batch-size 8
```

| resnet50, 30 epochs, 25 folds | ROC-AUC | PR-AUC |
| --- | --- | --- |
| 384px, batch 16 | 0.593 ± 0.116 | 0.552 ± 0.117 |
| 384px, batch 8 (control) | 0.585 ± 0.121 | 0.550 ± 0.117 |
| **768px, batch 8** | **0.645 ± 0.109** | **0.605 ± 0.119** |

**Batch size had to be controlled for, and nearly wasn't.** 768px is 4× the activations and does not
fit in 8 GB at batch 16, so the first run changed resolution *and* batch size together — and a
smaller batch means more gradient steps and noisier updates, which can regularise 114 training
images. `~/mirpr-runs/batch_control.sh` added 384px at batch 8 to separate them: batch 16 → 8 is
worth **−0.002 PR-AUC (p = 0.40)** while 384 → 768 at fixed batch is **+0.055 (p = 0.010)**. The
whole gain is resolution, and the batch change was marginally masking it. **Any future run that
lowers the batch to fit a bigger input owes the same control.**

Feeding the 768px branch into fusion lifted `mean` from +0.052 to **+0.076 PR-AUC on 23 of 25 folds
(p < 0.001)** while leaving `stack_lr` at +0.034 — a better branch helps the combiner that fits
nothing and does nothing for the one starved of data to fit. `artifacts/image_baseline_metrics_768.json`
is the adopted run; `artifacts/fusion_metrics.json` now records its source under `image_source`.

**1536px was then run, and it is worse — the resolution ladder stops at 768px.** Cache rebuilt at
1536px (`python -m src.images --size 1536`, 494 images, 459 MB; the 1024px cache is kept at 210 MB),
and `~/mirpr-runs/resolution_1536.sh` ran 1536px at batch 4 followed by 768px at batch 4 as the
control:

| resnet50, 30 epochs, 25 folds | ROC-AUC | PR-AUC | Recall | GPU time |
| --- | --- | --- | --- | --- |
| **768px batch 8** (adopted) | **0.645 ± 0.109** | **0.605 ± 0.119** | 0.387 | 45 min |
| 768px batch 4 (control) | 0.648 ± 0.108 | 0.607 ± 0.115 | 0.303 | 44 min |
| 1536px batch 4 | 0.575 ± 0.117 | 0.534 ± 0.126 | 0.125 | 2 h 42 min |

Paired: batch 8 → 4 at 768px is **+0.001 PR-AUC (p = 0.72)**, so the confound is again null, and
768 → 1536px at batch 4 is **−0.073 PR-AUC, worse on 22 of 25 folds (p = 0.0001)**. At 1536px the
branch no longer clears the calibrated null on PR-AUC (13/25, p = 0.46) and recall falls to 0.125,
with accuracy (0.617) just under a constant-negative predictor (0.623) — close to degenerate, not
merely weaker. Artifacts: `~/mirpr-runs/res1536_resnet50/` and `~/mirpr-runs/batch4_768_resnet50/`.

**Fusion was not re-run, deliberately:** the adopted image branch did not change, so
`artifacts/fusion_metrics.json` still matches its source. Earlier resolution steps did move the fused
headline, which is why this is worth stating rather than assuming.

**The pooling hypothesis was tested and is dead — do not re-run it.** The idea was that global
average pooling dilutes a local finding across 144 / 576 / 2304 positions at 384 / 768 / 1536px.
Reducing the same spatial map three ways in one forward pass (so avg and max see bit-identical
features) and scoring each with the probe:

| PR-AUC, frozen features | 384px | 768px | 1536px |
| --- | --- | --- | --- |
| avg | 0.597 ± 0.102 | **0.670 ± 0.125** | 0.611 ± 0.102 |
| max | 0.613 ± 0.110 | 0.615 ± 0.121 | 0.551 ± 0.079 |
| both | 0.605 ± 0.107 | 0.660 ± 0.130 | 0.591 ± 0.103 |

Max is **worse** at 768px (−0.055, p = 0.005) and 1536px (−0.059, p = 0.0002), and the 768 → 1536
loss survives all three schemes (−0.059 / −0.064 / −0.069, p = 0.014 / 0.004 / 0.003). It is the
representation, not the reduction. Reproduce with `python -m src.pooling_probe`.

**The probe beats the trained head at every resolution, and fusion does not benefit.** 0.670 vs 0.605
PR-AUC at 768px (+0.065, 16/25, p = 0.009), 0.597 vs 0.552 at 384px, 0.611 vs 0.534 at 1536px. But
swapping it into fusion: `mean` 0.768 → 0.763 (p = 0.63), `stack_lr` 0.727 → 0.772 (p = 0.090). `mean`
cannot rescale a branch on a different probability scale, which is the §5.6 caveat measured. **Adopted
pipeline unchanged.**

**Calibration was then done, and it is the right fix that still cannot take the headline.**
`python -m src.probe_calibration`. Platt scaling on the logit of the probe's probability, with the
calibrator fitted on a **patient-grouped inner CV of the training split** — never the test fold
(transductive) and never the probe's in-sample predictions (over-confident).

| Image branch at 768px | `mean` | `stack_lr` | branch alone ROC |
| --- | --- | --- | --- |
| trained head (**adopted**) | **0.768 ± 0.082** | 0.727 ± 0.107 | 0.645 |
| probe, uncalibrated | 0.763 ± 0.107 | 0.772 ± 0.121 | 0.6924 |
| probe, **Platt** | **0.789 ± 0.104** | 0.782 ± 0.112 | 0.6924 |
| probe, isotonic | 0.773 ± 0.116 | 0.773 ± 0.112 | 0.6818 |

Gain over text rises +0.076 → **+0.097 PR-AUC (20/25, p = 0.001)**, the best non-transductive result
measured. But vs the adopted pipeline it is **+0.021 at p = 0.35** — unresolvable at 114 breasts, so
**the headline stays 0.768**, by the same rule that refused ConvNeXt's 0.0013 lead at p = 0.979.
Two checks worth keeping: Platt leaves the branch ROC **bit-identical** (0.6924), proving it changed
only the scale; **isotonic is a trap** — monotone non-decreasing on ~91 training breasts ties runs of
scores and costs the branch 0.057 PR-AUC.

**The text branch was then tuned, and tuning it does not help.** `python -m src.text_tuning`
(~17 min CPU; `--flat-only` ~3 min). 288 configurations over `sublinear_tf`, `min_df`, `max_df`,
n-gram range, stop words and `C`, searched two ways:

| Text branch, 25 folds | PR-AUC |
| --- | --- |
| baseline, never searched (**adopted**) | **0.6925** |
| nested CV (honest) | 0.6846 |
| flat best of 288 (optimistic) | 0.7075 |

Nested is **−0.008 vs baseline, 8/25 folds, p = 0.26** — no improvement, slightly worse. Fused it is
worse still: `mean` 0.768 → 0.744, gain over text +0.076 → +0.059. **Keep the adopted settings.** Why
it failed: the inner CV chose **18 distinct configs across 25 folds** (most frequent 4x), so at ~91
training breasts it cannot rank differences smaller than its own noise. Even the optimistic best is
only +0.015 over untuned settings. Note the untuned settings are *not* arbitrary — dropping
`sublinear_tf`, the Romanian stop words and `strip_accents` costs 0.035 PR-AUC.

**Keep this number: selection optimism on this cohort is +0.023 PR-AUC** (flat best minus nested),
an upper bound for a large grid. It is the same magnitude as the 0.021 we declined to claim in §5.6,
which is the strongest available argument for having left the headline at 0.768.

**Grad-CAM is now implemented and the explainability criterion is closed.**
`python -m src.gradcam --render <dir>`. For a linear head on pooled features Grad-CAM is **exact**,
not approximate — the per-cell gradient is `W[c,k]/(H·W)`, constant in space, so it collapses to the
original CAM; the module backpropagates anyway and asserts agreement (max 1.1e-06). Heads are seeded
(`torch.manual_seed`) because an unseeded head moves every number below.

Chest wall is on the left after standardisation, so the axilla is the upper-left corner:

| CAM mass, upper-left | n | quadrant | ninth |
| --- | --- | --- | --- |
| uniform | | 0.250 | 0.111 |
| all | 142 | 0.349 | 0.187 |
| **positives** | 48 | **0.390** | 0.218 |
| **negatives** | 94 | **0.327** | 0.170 |
| MLO | 114 | 0.357 | 0.199 |
| CC | 27 | 0.305 | 0.157 |

Positives vs negatives **Mann-Whitney p = 0.014**. This *complicates* the §5.8 "axilla is out of
frame" reading. **But do not lean on it:** a frozen-probe head on identical features gives CAMs
agreeing at only median Spearman 0.340 (min −0.102), the quadrant is a proxy that also contains
chest-wall tissue, and skin-line edge artefacts are visible. Saliency-free version: MLO ROC 0.646 vs
CC 0.509, but CC is 27 breasts with 5 positives — underpowered, and PR-AUC is not comparable across
those rows (prevalence 37.7% vs 18.5%).

**Overlays are patient images and are NOT committed.** They go wherever `--render` points;
`~/mirpr-runs/cam/` was used. Data note: views are **114 MLO, 27 CC and 1 TAN** — a tangential view
exists, which the project had not recorded.

**Next, in order:** (1) **More breasts** — the binding constraint, not a preference. Three results
point at it: a 0.021 difference the cohort cannot resolve, a 0.023 selection bias of the same size,
and a tuning failure caused directly by ~91 training breasts. Adipose takes 114 → ~200; the blocker
is the "Unknown" licence plus the collection confound, not compute. (2) Coarse **axilla annotations**
on the MLO views, which would turn §6.5's quadrant proxy into a real measurement — annotation work,
not modelling. (3) Feature-level fusion and a higher-resolution backbone, both better on a larger
cohort. `~/mirpr-runs/probe_highres.sh` is redundant: the pooling test covers 384/768/1536 in one
pass.

### Step 3 — Late fusion (the actual research question)

Text alone reaches 0.801; images are expected lower. The interesting question is whether images
add anything **on top of** text. Stack the two branches' out-of-fold predictions with logistic
regression fitted *inside* the folds.

**Done, and the answer is yes.** `src/fusion.py` re-runs the text branch itself (seconds on CPU) and
reads the image branch's out-of-fold predictions from `artifacts/image_baseline_metrics.json`, so the
GPU half is never repeated. Run it as:

```bash
python -m src.fusion --backbone resnet50     # NOT the bare command; see the selection note below
```

With resnet50 as the image branch, `stack_lr` beats text alone by **+0.037 PR-AUC on 20 of 25 folds
(p = 0.005)**, and the fit-nothing `mean` by +0.052 on 17 of 25 (p = 0.010) — despite the image
branch alone being 0.140 PR-AUC *worse* than text. The gain keeps its sign with all three backbones
(+0.037 / +0.031 / +0.026 for resnet50 / convnext / efficientnet) and reaches significance with the
two that themselves clear the null. `artifacts/fusion_metrics.json` is the resnet50 run.

**Pass `--backbone` explicitly.** The bare command auto-selects the best mean PR-AUC, and on this
artifact that is convnext_tiny by **0.0013** (p = 0.979) — a coin flip that happens to pick the
backbone *less* clearly above the null. resnet50 is adopted instead on a criterion that looks only
at the branch, never at the fused result, so it cannot bias the comparison: it is the one backbone
significantly above the calibrated null (p = 0.004). The rule in `load_image_out_of_fold` was left
alone rather than retuned after seeing the fusion numbers, which is why the flag is needed.

Four combiners, deliberately spanning how much each can fool us: `mean` and `rank_mean` fit nothing
at all, while `stack_lr` and `stack_lr_calibrated` fit a two-feature logistic regression **inside
each fold**. It prints the paired per-fold delta against text alone, because at n=114 a difference
in means is not evidence — the fold-to-fold spread is larger than any plausible fusion gain.

**Quote `stack_lr` in the report, not `stack_lr_calibrated`.** The calibrated variant and
`rank_mean` rank within the test fold, so a breast's score depends on which other breasts share its
fold — no labels leak, but a clinic scoring one patient at a time could not reproduce it. They are
diagnostics for whether scale mismatch is what limits `mean`, not deployable numbers.

Sanity-checked against the pre-fix smoke run, whose image branch scores 0.466 (below chance):
`mean` and `rank_mean` are correctly dragged *down*, and the stacked versions recover to roughly
text-alone, better on only 2 of 5 folds at p≈1.0. The module does not manufacture a gain from
noise, which is the property worth having before trusting it on a real run.

**Two things it does not do yet.** `adenopathy-research.md` §6.5 recommends **feature-level
concatenation** as well, since the reference study found it beat probability averaging — that needs
CNN embeddings rather than probabilities, so it means a GPU pass that writes out penultimate-layer
features. And the stacking carries a residual optimism documented in the module docstring: a fold's
meta-training rows were predicted by base models that may have trained on that fold's test breasts.
Nested CV would fix it and the cohort is far too small to afford it, which is exactly why the
fit-nothing combiners are reported beside the fitted ones.

### Step 5 — The stage-4 presentation follow-up (2026-11-29)

**Done, and nothing in the adopted pipeline changed.** Four observations came back from presenting
stage 4; the full account is `documentation/presentation-followup.md` and report §5.7. Summary of
what is now on disk and what it cost:

- **Resampling.** `images.py` now takes a `--resample` filter at both resize stages, with LANCZOS
  the default so every committed run still reproduces bit-identically (verified, 12/12 images).
  Caches exist at `data/processed/rdbmc/1024-{bicubic,box,bilinear}`. `python -m src.resample_probe`
  measures ringing (LANCZOS 3.54%, bicubic 1.78%, box 0.00% by construction) and screens each arm
  with the frozen probe. Bicubic won the probe by +0.0105 (p = 0.0088) and **lost the trained-head
  confirmation, −0.0022 at p = 0.94** (`~/mirpr-runs/bicubic_768_resnet50/`). The probe and the
  trained branch disagreed, most plausibly because `RandomResizedCrop` resamples again over 30
  epochs. **Treat the probe as a screen, not a substitute for the confirmation run** — this is the
  first case this stage where it mispredicted.
- **Embeddings.** `python -m src.embeddings --all`. DINOv2 (at 756px, since its patch is 14px)
  loses by 0.053; multilingual E5, Romanian BERT and MiniLM lose to TF-IDF by 0.064 / 0.088 / 0.089.
  Feature-level concatenation, the research doc's §6.5 recommendation, finally exists and **matches**
  late fusion (0.777 vs 0.768, 13/25, p = 0.87). Keep the artifact's number for transduction:
  fitting the vectoriser on all 114 breasts rather than in-fold is worth **+0.010 PR-AUC** with no
  label leak.
- **Where the branch looks.** `src/gradcam.py` gained a tissue control and a tumour test, and
  `schema.Lesion` now carries `Mass_Localization` / shape / margin off the sheet. The branch looks
  **+0.138 higher in the frame than the tissue it is looking at** (99/114 MLO, p = 3.2e-15) and its
  attention is **unrelated to the annotated tumour quadrant** (0.686 vs 0.655, p = 0.51). The coded
  tumour description as a branch scores ROC 0.551 and **costs 0.117 PR-AUC fused**
  (`src/tabular_baseline.py`). So the presentation's reading was right, and the tumour's recorded
  appearance is not where the missing signal is either.
- **Figures.** `python -m src.figures` renders eleven figures into `documentation/figures/` from the
  committed artifacts. matplotlib is now in `requirements.txt`. Grad-CAM overlays are still never
  committed; every figure is metrics.

**New trap, now §5.13:** `HF_HOME` has the same empty-`XDG_CACHE_HOME` bug as `TORCH_HOME`.

### Step 6 — Stage 5, the modelling clause (2026-11-30)

**Done, and the adopted pipeline still has not changed.** `documentation/stage5-improvements.md` is
the deliverable. Two things came out of it.

**The audit.** Before proposing anything, we compared what the pipeline reads against what RDBMC
publishes. 49 metadata columns, about 15 read. 494 2D mammograms on disk, 142 used. 877
tomosynthesis projections and 875 reconstructions, none fetched. English translations of every
report, ignored. Native 3328 x 4096 pixels, fed at 768. Each of those exclusions was individually
reasoned and recorded in a docstring; together they are the biggest unexploited resource in the
project.

**The branch.** `python -m src.pathology_baseline --fusion` adds the biopsy histopathology as a
branch: Nottingham grade, receptors, HER2, Ki-67, invasiveness, histological type. `schema.Pathology`
and `rdbmc._pathology` load it; `artifacts/pathology_metrics.json` holds all 25 per-fold values.

- `grade_only`, 2 features: **ROC 0.677**, better than the coded mammographic branch (0.551) and
  close to the image branch (0.645). Fused with text it gains **+0.057 PR-AUC, 18/25, p = 0.039**.
- Added to the adopted fusion it reaches **0.779**, the project's highest figure, at **p = 0.41**.
  Recorded, not claimed, like the 0.789 calibrated probe.
- `nomogram` (10 features) and `full` (41) are refused, the latter at p < 0.0001. 91 training
  breasts will not carry a wide design matrix, and the full arm's largest coefficients are
  missingness indicators, so it partly models who received a full workup.
- **The number to remember:** text + image minus text + `grade_only` is **+0.019 PR-AUC, the image
  branch better on 12 of 25 folds, p = 0.44.** A frozen ResNet-50 over 142 mammograms is
  indistinguishable from two spreadsheet columns. Report §5.7 and §5.8 carry this.

Admissibility is argued in `schema.Pathology`'s docstring rather than assumed: the label is an
imaging feature and the biopsy comes after it, but cohort membership requires biopsy-confirmed
malignancy, so the pathology exists for every breast the model is asked about. The open question,
worth putting to the collection's authors, is whether the values come from the core biopsy or the
resection specimen.

**Eleventh figure:** `python -m src.figures --only pathology`.

**The second branch, refused (2026-12-05).** `python -m src.size_baseline --fusion` pulls the
tumour's diameter out of the report prose, since size is the strongest classical nodal predictor
and the one RDBMC does not publish as a column. 109 of 114 breasts yield a measurement, median
35mm, and the positive rate climbs 27.8% / 38.9% / 45.9% across tertiles. It still loses:
**-0.038 PR-AUC against text alone, better on 9 of 25 folds, p = 0.034**, with every three-way
combination below the adopted pipeline. A stricter extractor agrees at -0.033, so the verdict is
about size rather than about one regex. `artifacts/size_metrics.json` holds the per-fold values.

Three things in that run are worth carrying even though the branch failed.

- **Sentence-level scrubbing is the wrong tool for a numeric feature.** `labels.scrub_nodal`
  deletes whole sentences, and a Romanian report routinely puts the mass and the axilla in one, so
  it deletes the tumour's size precisely for the breasts that have adenopathy: coverage falls to
  71 of 114 and those 43 breasts are 53.5% positive against a 37.7% prevalence. The missingness
  indicator would have been a label proxy. `labels.mentions_nodal` now exposes the same vocabulary
  at clause level, which keeps 109 breasts and leaves the 5 without a size at 40.0%.
- **The leak was smaller than it looked.** Redaction changes the extracted number for only 3 of
  114 breasts, because a tumour is almost always larger than a node and the feature is a maximum.
  The redaction is kept for defensibility, not for score: unredacted scores 0.613 against 0.619.
- **`size_grade` is the second instance of a better branch making a worse fusion.** At ROC 0.695 it
  beats `grade_only` at 0.677 standalone, yet fused it reaches 0.714 against grade's 0.749.

Do not read §3's result as "cheap features match imaging". Grade does, at p = 0.44. Size does not:
text + image beats text + size by **+0.113 PR-AUC on 22 of 25 folds, p < 0.0001**.

**The queue's first item, run and spent (2026-12-05).** Tomosynthesis was ranked first because 86
of 114 cohort breasts have one 2D view and 79 of them have a tomosynthesis acquisition in a second
projection. **The files cannot be read.** A published TR or TP is a Hologic original whose standard
`PixelData` holds a single **425 x 266** preview; the 39 to 79 reconstructed slices live in the
private block `(7E01,1010)` as a `GITT`/`HLXS` container with no open decoder, and
`ImagesInAcquisition` names the slices that are in there and unreachable. Five files from five
patients, all the same. Do not spend a day on this again without a decoder.

`python -m src.fetch_tomo --cohort` reads 5.0 GB of DICOM, keeps the 218 previews and deletes every
volume. `python -m src.tomo_probe --fusion` scores four arms on identical folds over the 113
breasts that carry all of them, in a cache of its own under `data/processed_tomo` so the adopted
1024px cache cannot be touched.

- 2D branch PR 0.679, previews alone 0.550, everything pooled 0.581, previews added only where a
  second view is missing 0.572. That last is the hypothesis in its fairest form: **-0.107 PR-AUC,
  better on 1 of 25 folds, p < 0.0001**. Fused with text the ordering is unchanged.
- The previews alone sit at ROC 0.590, inside the calibrated null band of 0.513 +/- 0.087.
- What this does *not* show is that a second view is worthless: projection and resolution arrive
  together here and no arm can hold one fixed. The claim that survives is narrower, that at the
  only resolution this collection offers, a second view hurts.
- A free check from the other side, using the committed out-of-fold predictions: the 28 breasts
  with two 2D views score ROC 0.706 against 0.589 for the 86 with one. Underpowered, 5 positives,
  different prevalences, and not randomly assigned, so it keeps the question open rather than
  answering it.

`pydicom` is now a declared dependency, used only by `src.fetch_tomo`.

**In-domain pretraining, refused (2026-12-05).** `python -m src.indomain --epochs 30 --fusion`
pretrains the backbone on the mammograms the cohort does not use, then freezes it and scores it
like any other representation. Use only the **227 images from 132 patients that share no patient
with the cohort**: of the other 125, 120 belong to cohort patients, usually the contralateral
breast, and a backbone that has seen a test patient's other side is a transduction this project
refuses elsewhere, while 5 have no metadata row at all.

- ImageNet 0.672 PR-AUC, BatchNorm adaptation 0.621 (**-0.050, 6/25, p = 0.017**), fine-tuned
  `layer4` 0.480 (**-0.192, 2/25, p < 0.0001**, and ROC 0.540, inside the null band). Fused with
  text: 0.765, 0.712, 0.590, the last better on 1 of 25 folds.
- The auxiliary task *did* learn, which is the point rather than an excuse: loss 0.655 to 0.095,
  held-out AUC 0.714 for mass present and 0.731 for benign against healthy. Learning it is what
  degraded the features.
- No early-stopping point exists: one epoch is -0.156, thirty is -0.192.
- The pretraining pool is 146 benign, 78 healthy, 3 malignant, mostly BI-RADS 1 and 2. The cohort
  is 114 malignant, 95 of them BI-RADS 5. That mismatch, not the idea, is what failed.
- BatchNorm is updated deliberately here and only here. The frozen-backbone BatchNorm bug above is
  the accidental version of the same thing; `src.indomain` keeps the frozen blocks in eval mode so
  it cannot recur.

Three representation ideas have now been refused: DINOv2, the Romanian and multilingual text
encoders, and this. Stop proposing better embeddings.

**The axillary crop, refused, but it proved something (2026-12-05).** `python -m src.axilla_probe
--fusion` crops to the axillary corner before the downsample, so the 768px input is spent on the
region the saliency work points at. Four arms on identical folds, each in a cache of its own under
`data/processed_axilla`. The uncropped control came out byte for byte identical to the adopted
1024px cache and scored the documented 0.670, which is what makes the rest readable.

- whole 0.670, axillary third 0.638 (**-0.032, 10/25, p = 0.353**), breast minus that corner
  0.517 (-0.153, 2/25, p < 0.0001), axillary half 0.496 (-0.174, 4/25, p < 0.0001).
- **Nothing beats the whole image, so the change is refused**, but about a ninth of the frame
  carries everything the branch uses and the complement does not. That is Grad-CAM's conclusion
  reached without a saliency method, which is worth more than either route alone.
- The crop raises magnification as well as narrowing the field of view; the two cannot be
  separated in this design. The half crop being worse than both neighbours is unexplained and is
  recorded as unexplained.
- Where this points: an annotated axilla, or a higher-resolution acquisition of that corner, is
  where the next real gain in this branch would come from. That is a data request, not an
  experiment.

**A trap this turned up, which applies to every trained run here.** `torch.manual_seed` alone does
not make a training run repeatable on this box: cuDNN benchmarks its convolution algorithms and
the fastest backward kernels accumulate non-deterministically. Two runs of `src.indomain` with the
same seed gave held-out AUCs of 0.714 and 0.675 and fused scores of 0.589 and 0.602. The verdict
never moved, but the digits did. `src.indomain.make_deterministic` pins `cudnn.deterministic`,
turns off `cudnn.benchmark` and seeds the dataloader workers, after which two consecutive runs are
byte-identical. **`src.image_baseline` does not do this**, so every trained image number in this
project, 0.605 included, carries that small uncertainty. The frozen probes were always exact,
which is why everything else reproduces.

### Step 4 — Report the numbers

**Done.** `documentation/report.md` now carries a full **§5, "A second task: axillary adenopathy
(stage 3)"** — 276 lines covering the task reframing, the cohort and its exclusions, the splitting
protocol and calibrated null, the text branch with the measured cost of scrubbing, the image branch
including the BatchNorm diagnosis and the epoch sweep, the three-backbone comparison, the fusion
result, and limitations. The old §5–§7 were renumbered to §6–§8 (the one internal cross-reference,
"see §6" in §2.2, was repointed), §7's conclusions were rewritten from "stage 3 is future work" to
the delivered result, and the RDBMC **CC BY 4.0** attribution the licence requires is now
bibliography entry 9.

§4.5's overstated "asserted to be leak-free" claim is **fixed** — it now says leak-free at image
level and carries a correction note quantifying the patient overlap (13 of 26 test images). Done,
not pending.

**The report now contains all of it.** §5.4 gained the text-branch tuning result, §5.5 the
resolution ladder including the 1536px turnover, the rejected pooling explanation and where the
branch looks, §5.6 the probe-versus-head comparison and the calibration result, and §5.8's
limitations were amended to quote the measured selection optimism instead of arguing for it. The
stage-4 criteria have a document of their own, `documentation/stage4-improvements.md`, which is what
the course grades for this stage.

---

## 5. Traps — each of these was found the hard way

1. **Patient IDs collide across collections.** Both number patients from `0001` and **203 of the
   4-digit IDs appear in both**, but the collections are disjoint by breast density, so those are
   different people. Group only on `BreastRecord.patient_id` (namespaced), never the bare ID.
2. **Reports are patient-level, not breast-level.** The two breasts of a patient carry
   byte-identical text. Use `record.text_for_side(...)` / `features_text(...)`, never
   `record.reports.*` directly.
3. **A blank label is not a negative.** The dense `Mass_Associated features` field is empty for
   all 197 breasts with no mass, meaning *not assessed*. `UNKNOWN` is a third value.
4. **Do not pool the collections naively.** Report text identifies its own collection at ROC-AUC
   **1.000**, the two differ in prevalence, so collection identity alone predicts the label at
   0.561 — and cross-collection transfer is *below chance* (0.348 / 0.358), meaning the signal
   inverts between reporting styles. Quote per-collection figures.
5. **No horizontal-flip augmentation.** `images.py::standardise_laterality` already puts every
   breast chest-wall-left; flipping undoes it. (Stage 2 on DMID *did* flip — that was safe there.)
6. **`--trainable-blocks > 0` is not comparable across backbones.** It unfreezes 63.7% of
   ResNet-50 but 1.6% of EfficientNetV2-S. Only `0` compares the three on equal terms.
7. **Train per image, score per breast.** 28 of 114 breasts have two views, so image-level balance
   is 48/94 vs breast-level 43/71. `pool_to_breast()` handles it; don't bypass it.
8. **PR-AUC leads, not accuracy.** The all-breasts ablation keeps ROC-AUC 0.752 while PR-AUC
   collapses to 0.514 — accuracy and F1 are beaten by constant predictors at this prevalence.
9. **The biopsy narrative is admissible for adenopathy only**, never for predicting
   malignant/benign/healthy, where it is the label itself. It contributes nothing to performance
   anyway (0.750 without vs 0.745 with), so dropping it is safe.
10. **`requires_grad = False` does not freeze a BatchNorm layer.** Its `running_mean` and
    `running_var` are *buffers*, not parameters, so in `model.train()` mode they keep updating and
    the layer normalises by the current batch instead of the pretrained statistics. With
    `--trainable-blocks 0` this left ResNet-50's **53** `BatchNorm2d` layers re-estimating
    themselves from 16-image mammogram batches — five epochs alone moved `running_mean` by a median
    of **5.7%** — and the head was then evaluated, under `model.eval()`, against the drifted
    values. Breast-level ROC-AUC over the same 25 folds at 60 epochs: **0.458 broken, 0.598 fixed.** `set_train_mode()` is now the only
    way the training loop enters train mode; never call `model.train()` here again. Note the
    asymmetry this would have introduced into the headline comparison: ResNet-50 and
    EfficientNetV2-S use BatchNorm and were affected, ConvNeXt-Tiny uses LayerNorm and was not, so
    the bug would have read as a genuine architecture result.

11. **Do not re-run `src.run_text_baseline` on this box, and never let it overwrite
    `artifacts/text_baseline_metrics.json`.** That file is **committed** (from `1bbd5fc`, built on
    the user's own machine) and holds five configurations, two of which — `adipose_only` and both
    `pooled_*` entries — **cannot be rebuilt here**, because `data/raw/rabmc/metadata_sheet.csv` is
    the Google Sheet export and is not on the cluster. The runner takes no flags and builds all five
    in order, so on this machine it dies with `FileNotFoundError` on the adipose sheet partway
    through. The failure is the safe outcome: "fixing" it by skipping adipose would write a
    dense-only subset over a committed artifact and silently delete the pooled figures the report
    quotes. The headline **0.801 ± 0.085** is that file's `dense_only` entry. Nothing needs
    re-running anyway — `src/fusion.py` calls `text_baseline.evaluate()` live and never reads the
    artifact.

12. **`XDG_CACHE_HOME` is set to the empty string on this box, and that makes torch cache weights
    into a *relative* directory.** `torch.hub` computes its cache as
    `os.path.join(os.getenv("XDG_CACHE_HOME", "~/.cache"), "torch")`, and `os.getenv` returns the
    empty string for a variable that is *set but empty* rather than falling back to the default. So
    the path becomes `torch` — relative — and `torch.hub.get_dir()` returns `torch/hub`, meaning
    ImageNet weights land under whatever the current working directory happens to be. **290 MB of
    them were sitting in `software-solution/ai/torch/`**, inside the repo, for exactly this reason,
    and a run started from anywhere else silently re-downloads all three backbones.

    Two further effects, both of which cost time before the cause was found. The `torch/` directory
    sits beside `src/`, so **`ruff` resolves `import torch` as a first-party local package** and the
    lint result depends on which directory you invoke it from — `src/` was simultaneously clean from
    the repo root and dirty from `ai/`, with contradictory I001 fixes. Python itself is unaffected: a
    directory without `__init__.py` is only a namespace portion, and a real package found later on
    `sys.path` wins, so `import torch` still resolved to site-packages.

    **Fixed.** The cache now lives at `~/.cache/torch` (an absolute path, outside the repo) and both
    `~/mirpr-runs/*.sh` export `TORCH_HOME="${TORCH_HOME:-$HOME/.cache/torch}"`. Set `TORCH_HOME`
    explicitly in any new job script; do not rely on the default while `XDG_CACHE_HOME` is empty.
    The `torch/` line in `.gitignore` is kept as insurance against a run that forgets to.

13. **`HF_HOME` has the same bug as `TORCH_HOME`, and it bites anything that pulls from the
    Hugging Face hub.** With `HF_HOME` unset, `huggingface_hub.constants.HF_HUB_CACHE` resolves to
    the **relative** `huggingface/hub` for exactly the reason in §5.12, so checkpoints land under
    whatever directory the run started in — inside the repo, in practice. `src/embeddings.py` sets
    `HF_HOME` at module import, **before** importing anything from `huggingface_hub`, because that
    package reads the variable at import time and setting it afterwards does nothing. Any new
    module that downloads a checkpoint needs the same guard. Check with
    `python -c "import huggingface_hub.constants as c; print(c.HF_HUB_CACHE)"`; the answer must be
    absolute.

---

## 6. Hard constraints

- **Commits and PRs must show the user as the only contributor.** Do **not** add
  `Co-Authored-By: Claude ...` or `🤖 Generated with [Claude Code]`. This is individually assessed
  coursework and the git history is graded. The git identity on the machine is already correct.
- **Adipose collection licence is "Unknown"** (confirmed with the course). Nothing derived from it
  may be committed or redistributed until the owner confirms terms. Dense is CC BY 4.0 and needs
  attribution in the report.
- **Patient data stays out of git.** `data/raw/` and `data/processed/` are gitignored; the
  `processed/` rule was added because the 211 MB cache was otherwise one `git add -A` from being
  committed.
- Never commit a Kaggle token. `src/fetch.py` reads one from the environment or the CLI's
  `credentials.json`; `.kaggle_token` is gitignored.

---

## 7. Blocked, needs a human

- **Adipose licence** — ask the owner. Still the one genuine blocker, and it gates the pooled text
  figures in §2 as well as any use of the adipose images.
- **A loader for the adipose data on disk.** Not blocked on a human, just unwritten — see the note
  below.

### Resolved since the first version

- ~~**Adipose images + `ground_truth` folder: 403 `datasets.get` denied.**~~ Moot. That data is
  already on the cluster, unzipped in the home directory: 344 patients, 683 PNGs, **337 lesion
  masks** as separate files, 1049 lesion patches, CLAHE and non-CLAHE variants, plus full DICOMs.
  It is a *newer* version than the documented RABMC (297 patients / 532 breasts).
  **But neither loader reads it:** `cohort.build()` dies with
  `malformed Code '0239_1': expected four underscore-separated parts`. `rdbmc.py` wants a 4-part
  `Code`; `rabmc.py` wants the Google Sheet's 3-line header. This file is a third shape — `Code` is
  patient_session, side lives in a separate `Breast` column, reports are
  `Mammography report` / `Ecography report` / `Biopsy report`. The 337 masks are a real new
  capability: they arrive as separate files rather than contours burned into the pixels, which
  defuses the green-contour leak worry in `adenopathy-research.md` §4. The licence still blocks
  committing anything derived from them.
- ~~Whether the two collections' patient ID spaces are independent.~~ Confirmed independent by the
  course.
- ~~`src/fetch.py::list_folder()` broken on kagglehub 1.0.3.~~ Fixed. The helper's signature gained
  an `api_client` argument and requires a *versioned* handle; it also needs
  `build_kaggle_client()` as a context manager, since that is what applies credentials.

---

## 8. Suggested skills

| Skill | When |
| ----- | ---- |
| `code-review` | Before opening the PR for this branch. |
| `simplify` | Same point, for the quality pass rather than the bug hunt. |

Earlier versions of this table recommended `claude-mem:*` and `tdd` skills. **They are not
installed on this machine**, so do not go looking for them. Cross-session memory is instead a plain
directory of Markdown files, now holding seven: the torch/Pascal constraint, the relative-cache trap
(which covers `HF_HOME` as well as `TORCH_HOME`), the BatchNorm bug, the adipose-dataset finding,
the Kaggle auth route, the no-AI-writing rule for graded documents, and the branch status. It is read automatically at session start; this document remains the fuller account.

If `labels.py` or `reports.py` are touched, still pin the hand-checked cases first — their regexes
were tuned against audited real examples and a change that "looks right" silently moves label
counts.

---

## 9. One-paragraph orientation

Stages 3 and 4 are finished. The data layer, label extraction, patient-grouped CV, both branches
and the fusion are built, validated, committed and pushed, and the delivered result is **fusion at
PR-AUC 0.768, beating text alone by +0.076 on 23 of 25 folds**. The research question — whether
imaging adds anything on top of the text signal — was the whole point of the exercise, and the
answer is yes. What remains is stage 5, putting that model behind the application, and two tasks
that are not modelling: the adipose licence and axilla annotations. Most of the intellectual work
went into *not* fooling ourselves: patient-level text leakage, a collection-identity shortcut, a
redaction-marker feature, a frozen trunk that silently kept training its own BatchNorm statistics,
and five candidate improvements that a paired test refused where a difference of means would have
waved them straight through. Keep that posture in both directions — at n=114 an implausibly good
number is far more likely to be a leak than a result, and an implausibly *bad* one is more likely to
be a bug than a finding. The image branch spent three weeks written off as "undertraining" on
exactly that mistake. If one number is worth memorising it is this: selection optimism on this
cohort measures **+0.023 PR-AUC**, which is larger than most of the improvements anyone will be
tempted to claim.
