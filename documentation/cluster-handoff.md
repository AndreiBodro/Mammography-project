# Handoff — MIRPR breast-cancer project, continuing on the UBB cluster

**Written:** 2026-11-22 · **Revised:** 2026-11-22, after the first working session on the cluster
· **For:** a Claude Code session on the UBB GPU cluster
· **Repo:** `LauraDiosan-CS/mirpr-2026-2027-mirpr-group-2`
**Branch:** `feat/stage3-adenopathy-data` (9 commits, pushed — `git pull` gets everything)

> **What the revision changed.** The first version of this document assumed "the full RDBMC dataset
> unzipped locally". That was wrong: the dataset in the home directory is the **adipose (RABMC)**
> collection, and no loader in the repo parses its `metadata.csv`. §3 and §7 are rewritten
> accordingly and §4's step 1 no longer assumes data that was not there. The dense collection has
> since been fetched properly and everything in §3's checklist now passes.

---

## 0. Read these first, in this order

Do not re-derive any of this; it is all written down.

| Path | Why |
| ---- | --- |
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

### Measured (text only, 5×5 repeated patient-grouped CV, nodal sentences scrubbed)

| Cohort | n breasts | Prevalence | ROC-AUC | PR-AUC |
| ------ | --------- | ---------- | ------- | ------ |
| **dense only** | 114 | 37.7% | **0.801 ± 0.085** | **0.693 ± 0.113** |
| adipose only | 86 | 50.0% | 0.709 ± 0.102 | 0.735 ± 0.115 |
| pooled | 200 | 43.0% | 0.745 ± 0.074 | 0.667 ± 0.088 |

**Dense-only is the honest headline** and the number to beat. Single collection, curated label,
leakage gap −0.003.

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

### Not built yet

**Nothing structural.** Late fusion is now written (`src/fusion.py`, see step 3) — what is missing
is a properly trained image run to feed it, which is step 1. The two remaining gaps are
feature-level fusion, which needs CNN embeddings rather than probabilities and so needs a GPU pass
that writes them out, and the report's stage-3 section.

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

## 4. Prioritised next steps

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

Positives vs negatives **Mann-Whitney p = 0.014**. This *complicates* the §5.7 "axilla is out of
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

**What the report does not yet contain** is the resolution experiment (step 2), which is the only
remaining stage-3 experiment and is flagged as unexplored in §5.7.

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
directory of Markdown files, now populated on the cluster, holding the torch/Pascal constraint, the
adipose-dataset finding, the Kaggle auth route and the stage-3 branch status. It is read
automatically at session start; this document remains the fuller account.

If `labels.py` or `reports.py` are touched, still pin the hand-checked cases first — their regexes
were tuned against audited real examples and a change that "looks right" silently moves label
counts.

---

## 9. One-paragraph orientation

The data layer, label extraction, patient-grouped CV and text baselines are built, validated and
pushed; the honest headline is text-only ROC-AUC 0.801 on 114 dense-collection breasts. The image
branch is written, the images and cache are now on the cluster, and the training loop runs on the
GPU — what remains of step one is choosing an epoch count and running the three-backbone
comparison.
The genuinely open research question is whether imaging adds anything on top of the text signal,
which is step three. Most of the intellectual work so far has been in *not* fooling ourselves:
patient-level text leakage, a collection-identity shortcut, a redaction-marker feature, and a
frozen trunk that silently kept training its own BatchNorm statistics. Keep that posture in both
directions — at n=114 an implausibly good number is far more likely to be a leak than a result, and
an implausibly *bad* one is more likely to be a bug than a finding. The image branch spent three
weeks written off as "undertraining" on exactly that mistake.
