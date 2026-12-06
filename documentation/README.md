# Documentation

| Artefact | Status |
| -------- | ------ |
| Technical report (LaTeX, per the course `model.tex`) | in progress |
| Presentation slides | not started (due stage 5) |
| Teaser video (YouTube link) | not started (due stage 5) |

## Working documents

| File | What it is |
| ---- | ---------- |
| [`NEXT-SESSION.md`](NEXT-SESSION.md) | **Start here.** One screen: where the project stands, what is done and not done against the stage-5 brief, what to do next and in what order, the constraints that bind every session, and the open questions for the clinician. |
| [`adenopathy-research.md`](adenopathy-research.md) | Literature and method review for the axillary-adenopathy task: clinical mechanism, comparable prior work, model shortlist (image / MIL / text / tabular / fusion), the label-leakage audit, and the four design decisions it settled. Written while RDBMC data access is pending. |
| [`DEMO.md`](DEMO.md) | Step-by-step script for demoing the above to the teacher. ~12 minutes, needs no data or GPU. Includes a live leakage/negation example and the questions to expect. **Stale: written before stage 3 produced any result.** |
| [`stage3-plan.md`](stage3-plan.md) | Patient-level split fix and qualitative error examples for the earlier DMID pipeline. The split fix is implemented. |
| [`report.md`](report.md) | The technical report. §5 is the stage-3 and stage-4 account: cohort, splitting protocol, both branches, the fusion result and the limitations. |
| [`stage4-improvements.md`](stage4-improvements.md) | The stage-4 deliverable. Every improvement attempted, adopted or refused, with the paired test behind each verdict; the three-criteria analysis (performance, size and speed, explainability); the model chosen for stage 5; worked correct and incorrect predictions; and the comparison with stage 3. |
| [`presentation-followup.md`](presentation-followup.md) | What the stage-4 presentation asked for and what measuring it returned: bicubic resampling and a ringing measurement, DINOv2 and three Romanian text encoders against the incumbents, feature-level fusion, whether the image branch looks at the tumour, and the figures. |
| [`stage5-improvements.md`](stage5-improvements.md) | The stage-5 deliverable for the modelling clause of the brief. The audit of what the pipeline reads against what the collection publishes, the four things it opened (biopsy histopathology, tumour size pulled out of the report prose, tomosynthesis, which turned out to publish only a 425x266 preview, in-domain pretraining, which takes the image branch to chance, and an axillary crop, which loses but shows that a ninth of the image carries everything the branch uses), the refusal of character n-grams, the **one change adopted since stage 4** (recalibrating the fused score, which fixes a calibration slope of 5.9 without moving the headline), and the ranked queue of what remains with the cost of each. |
| [`INTEGRATION.md`](INTEGRATION.md) | How to put the adopted model into an application: where the weights are and why there is no checkpoint to find, how to fit the 50 KB deployment bundle, the call contract, wiring it into the FastAPI backend, choosing an operating point, and the five ways to get it wrong. |
| [`figures/`](figures/) | Every figure in the report, rendered from the committed artifacts by `python -m src.figures`. Metrics only; patient images are never committed. |
| [`cluster-handoff.md`](cluster-handoff.md) | Orientation for a session continuing this work on the UBB GPU cluster: the delivered result, environment setup, the step-by-step record of what was run, and the thirteen traps found the hard way. |

## Project pivot (2026-11-08)

The task moved from binary normal/abnormal classification on DMID to a specific clinical question
agreed with the radiologist: **given a mammogram with the tumour contoured and the accompanying
radiology report, does the patient have axillary adenopathy at the time of surgery?**

Dataset: [Romanian Dense Breast Mammography Collection (RDBMC)](https://www.kaggle.com/datasets/bajcsiadel96/romanian-dense-breast-mammography-collection)
with 244 patients, 448 breasts, 2235 images, CC BY 4.0. **Access requested, pending.** Note that
the clinical metadata is `metadata.csv`, not an Excel file as originally described.

Source for the task definition: `../../Cristiana.moroz@ubbcluj.ro.txt` (meeting notes) and the
accompanying recording.
