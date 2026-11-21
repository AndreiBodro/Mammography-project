# Handoff — MIRPR breast-cancer project, continuing on the UBB cluster

**Written:** 2026-11-22 · **For:** a Claude Code session on the UBB GPU cluster with the full RDBMC
dataset unzipped locally · **Repo:** `LauraDiosan-CS/mirpr-2026-2027-mirpr-group-2`
**Branch:** `feat/stage3-adenopathy-data` (9 commits, pushed — `git pull` gets everything)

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

### Diagnostic only (CPU, not a result)

Frozen ResNet-50 trunk + logistic regression on pooled features: breast-level ROC-AUC **0.630**.
The harness null was calibrated over 20 label shuffles at **0.513 ± 0.087** per-fold and
**0.507 ± 0.083** pooled, so the evaluation is unbiased. A `--smoke` run gave 0.433; that was
undertraining (≈14 gradient steps), not a bug.

### Not built yet

Late fusion of the text and image branches. The fold structures already match by design, so this
is a small module.

---

## 3. Environment setup on the cluster

Only `MIRPR_RDBMC_DIR` is strictly required; the rest have working defaults (see
`src/paths.py` docstring for the full list).

```bash
module load nodejs 2>/dev/null; module load cuda 2>/dev/null

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124  # match nvidia-smi
pip install -r software-solution/ai/requirements.txt

export MIRPR_RDBMC_DIR="$SCRATCH/RDBMC"        # dir DIRECTLY containing metadata.csv and pngs/
export MIRPR_CACHE_DIR="$SCRATCH/mirpr-cache"  # optional; preprocessing cache (~211 MB at 1024px)
export TORCH_HOME="$SCRATCH/torch"             # optional; ImageNet weights (~300 MB for 3 backbones)
```

`MIRPR_RDBMC_DIR` must be the **inner** `RDBMC/` directory, not its parent. Sanity check:
`ls $MIRPR_RDBMC_DIR/metadata.csv` must succeed.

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
python -m src.run_text_baseline      # should reproduce the table in §2
python -m src.image_baseline --smoke # ~1 min on GPU; proves the node works
```

---

## 4. Prioritised next steps

### Step 1 — Image baselines, properly trained

```bash
python -m src.image_baseline --backbone all --epochs 30
```

The default 8 epochs is far too few for a 1.5k–4.1k-parameter head. Start at 30 and check whether
fold AUC is still climbing; raise if so. Writes `artifacts/image_baseline_metrics.json`.

Keep `--trainable-blocks 0` for the headline comparison — see the trap in §5.

### Step 2 — The resolution experiment

```bash
python -m src.image_baseline --backbone resnet50 --epochs 30 --input-size 768
```

`adenopathy-research.md` §5.1 argues the resolution reduction is what destroys the
cortical-thickening signal. At 384px we are ~9× down from 3328×4096. The cache is stored at
1024px specifically so raising the input costs nothing but compute. **A negative result here is
just as reportable** — it would say resolution is the binding constraint, not model choice. If
768px helps, rebuild the cache larger (`python -m src.images --size 1536`) and push further.

### Step 3 — Late fusion (the actual research question)

Text alone reaches 0.801; images are expected lower. The interesting question is whether images
add anything **on top of** text. Stack the two branches' out-of-fold predictions with logistic
regression fitted *inside* the folds.

Both branches already expose per-repeat out-of-fold predictions keyed by `breast_id`
(`Result.out_of_fold` in `image_baseline.py`), and folds are defined over breasts in both so the
partitions match exactly. `adenopathy-research.md` §6.5 recommends trying feature-level
concatenation too, since the reference study found it beat probability averaging.

### Step 4 — Report the numbers

`documentation/report.md` is a draft covering stages 1–2 only and still describes the old DMID
task as current. It needs a stage-3 section, and §4.5's claim that the split "is asserted to be
leak-free" is only true at image level.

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

- **Adipose images + `ground_truth` folder:** the account gets **403 `datasets.get` denied**. Only
  the owner (Adél Bajcsi) can grant access. All adipose *labels and text* came from the public
  Google Sheet, so only images are blocked.
- **Adipose licence** — ask the owner.
- Whether the two collections' patient ID spaces are independent: confirmed independent by the
  course.

---

## 8. Suggested skills

| Skill | When |
| ----- | ---- |
| `claude-mem:mem-search` | **Invoke first.** Cross-session memory holds the dataset-access facts, the ID collision, the patient-level reports finding, and the pooling confound. Search before re-deriving anything. |
| `diagnose` | If a training run produces a surprising number — especially below chance. The reproduce → minimise → hypothesise loop is what caught the undertrained-head vs crossed-labels question here. |
| `claude-mem:make-plan` → `claude-mem:do` | For the fusion module and the report's stage-3 section, which are multi-step and worth planning before executing. |
| `tdd` | If touching `labels.py` or `reports.py`. Their regexes were tuned against audited real examples; a change that "looks right" silently moves label counts. Pin the hand-checked cases first. |
| `code-review` | Before opening the PR for this branch. |

Note the memory directory is on the *laptop*, not the cluster, so `mem-search` may return nothing
there — in that case this document is the substitute.

---

## 9. One-paragraph orientation

The data layer, label extraction, patient-grouped CV and text baselines are built, validated and
pushed; the honest headline is text-only ROC-AUC 0.801 on 114 dense-collection breasts. The image
branch is written and its training loop verified, but has never run on a GPU — that is step one.
The genuinely open research question is whether imaging adds anything on top of the text signal,
which is step three. Most of the intellectual work so far has been in *not* fooling ourselves:
patient-level text leakage, a collection-identity shortcut, a redaction-marker feature, and a
below-chance null that turned out to be undertraining. Keep that posture — at n=114 an
implausibly good number is far more likely to be a leak than a result.
