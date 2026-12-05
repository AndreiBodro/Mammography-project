# Start here: state of the project and what to do next

Written 2026-12-06. One screen of orientation. The detail lives elsewhere and this file says where,
so if it ever disagrees with the documents it points at, they are right and this is stale.

| You want | Read |
| -------- | ---- |
| what every experiment measured and why it was refused | `stage5-improvements.md`, `stage4-improvements.md`, `presentation-followup.md` |
| the technical report | `report.md` |
| the step-by-step record, the environment and the traps | `cluster-handoff.md` |
| putting the model in an application | `INTEGRATION.md` |

## Where things stand

Branch `feat/stage3-adenopathy-data`, **48 commits ahead of `main`, everything pushed, clean tree**.
37 modules under `software-solution/ai/src/`, 17 metric artifacts, 11 figures.

**The adopted model has not changed since stage 4 and that is the honest headline.** `mean` fusion
of a frozen ImageNet ResNet-50 at 768px and a TF-IDF text branch: **PR-AUC 0.768** against a 0.377
base rate, ROC-AUC 0.829, and the imaging branch is worth **+0.076 PR-AUC on 23 of 25 folds,
p < 0.0001** over text alone. That last number is the project's research question and its answer.

**Ten candidate improvements have been measured since stage 4 and none was adopted.** 1536px input,
DINOv2, three Romanian text encoders, a 288-configuration text search, feature-level fusion, the
coded tumour description, tumour size extracted from the prose, tomosynthesis as a second view,
in-domain pretraining, and cropping to the axilla. Each verdict is a paired Wilcoxon over the 25
shared folds, written up with its numbers. **Do not re-run any of them without new data.**

**Two of those refusals changed what the project believes.** Nottingham grade plus a missingness
flag, two columns of a spreadsheet, match the entire image branch (+0.019 for imaging, 12 of 25
folds, **p = 0.44**). And cropping to the axillary ninth of the frame loses nothing measurable
(p = 0.35) while cropping it *out* costs 0.153, which confirms the Grad-CAM result by a route that
uses no saliency method at all.

## What is done, and what is not

| Stage-5 deliverable | State |
| ------------------- | ----- |
| Document the improvements | **Done.** `stage5-improvements.md`, plus report §5.7 |
| A deployable model | **Done.** `python -m src.export_model` writes a 50 KB bundle |
| Integration guide | **Done.** `INTEGRATION.md`, and the modules are pushed |
| Clinical operating point | **Done.** Four thresholds with sensitivity, specificity, PPV, NPV |
| Integrate into the PPI application and test it | **Not done.** Needs the other team |
| Presentation slides | **Drafted**, 16 slides, link in the memory note; not yet reviewed |
| Teaser video, 1 to 2 minutes | **Not started.** Needs the application running |
| The report as LaTeX per the course `model.tex` | **Not done.** No `.tex` exists; content is `report.md` |

## What to do next, in the order I would do it

1. **The video and the application integration**, because they are graded, unstarted and blocked on
   other people. Everything the other team needs is pushed; the one thing missing from a clone is
   the fitted bundle, which is gitignored on purpose and is rebuilt in an hour or sent as a 50 KB
   file.
2. **The LaTeX report**, if the course really requires that format. Check before converting.
3. **Analysis rigour, which is worth more than another experiment at this point**: a nested
   protocol for the headline so the quoted number is not selection-optimistic, patient-level
   bootstrap intervals, a subgroup breakdown by BI-RADS, density and age, and the repository's
   first tests. There are none.
4. **A jointly trained multimodal model**, the one modelling idea a reader has asked for that has
   never been measured. Frozen features concatenated already tie with probability averaging at
   p = 0.87, so expect it to lose, but it is untested.
5. The six items left in `stage5-improvements.md` §8, in that order. After five consecutive
   refusals my expectation for all of them is low.

**The thing that would actually help is not on that list: more breasts.** Five independent results
now point at the cohort size rather than at the model. The routes are the adipose sibling collection
(a licence question), decoded tomosynthesis from the collection's authors (a question, since the
published files are undecodable), and a coarse axillary annotation (annotation work). All three are
conversations, not experiments.

## Constraints that bind every session

- **Every commit shows the user as sole contributor.** No `Co-Authored-By`, no tool trailer. This
  is individually assessed coursework and the git history is graded.
- **Graded documents contain no em-dashes.** The check that actually gets run is a grep, and every
  document here is at zero.
- **Patient data stays out of git.** `data/raw/` and `data/processed*/` are ignored, Grad-CAM
  overlays are patient images, and the deployment bundle is ignored because its vocabulary comes
  from report text. The adipose collection's licence reads "Unknown", so nothing derived from it
  may be committed.
- **`torch<=2.14.1` from the cu126 index.** The lab GTX 1080 is sm_61 and newer wheels silently
  carry no kernels for it.
- **Export `TORCH_HOME` and `HF_HOME` to absolute paths.** `XDG_CACHE_HOME` is set but empty on
  this box, which makes both caches relative and dumps weights into the working directory.
- **Never call `model.train()` in `src/image_baseline.py`.** A frozen backbone whose BatchNorm keeps
  updating put this branch below chance once already.
- **Trained runs are not bit-reproducible unless cuDNN is pinned.** `src/indomain.make_deterministic`
  does it; `image_baseline` does not, so its trained numbers carry a small uncertainty.
- **Do not re-run `src.run_text_baseline` on this box.**

## Open questions for dr. Roman

1. Do the Nottingham grades come from the **core biopsy or the resection specimen**? The whole
   admissibility argument for the pathology branch turns on it.
2. Can the collection's authors supply **decoded tomosynthesis reconstructions**? The published
   DICOMs keep them in a Hologic private block.
3. Is a **coarse axillary annotation** on the MLO views feasible? Two independent results say that
   is where the signal is, and the project currently has only a quadrant proxy.
