# Documentation

| Artefact | Status |
| -------- | ------ |
| Technical report (LaTeX, per the course `model.tex`) | in progress |
| Presentation slides | not started (due stage 5) |
| Teaser video (YouTube link) | not started (due stage 5) |

## Working documents

| File | What it is |
| ---- | ---------- |
| [`adenopathy-research.md`](adenopathy-research.md) | Literature and method review for the axillary-adenopathy task: clinical mechanism, comparable prior work, model shortlist (image / MIL / text / tabular / fusion), the label-leakage audit, and the four design decisions it settled. Written while RDBMC data access is pending. |
| [`DEMO.md`](DEMO.md) | Step-by-step script for demoing the above to the teacher. ~12 minutes, needs no data or GPU. Includes a live leakage/negation example and the questions to expect. |
| [`stage3-plan.md`](stage3-plan.md) | Patient-level split fix and qualitative error examples for the earlier DMID pipeline. Proposed, not implemented. |
| [`report.md`](report.md) | Draft technical report. |
| [`cluster-handoff.md`](cluster-handoff.md) | Orientation for a session continuing this work on the UBB GPU cluster: state of play, environment setup, prioritised next steps, and the nine data traps found so far. |

## Project pivot — 2026-11-08

The task moved from binary normal/abnormal classification on DMID to a specific clinical question
agreed with the radiologist: **given a mammogram with the tumour contoured and the accompanying
radiology report, does the patient have axillary adenopathy at the time of surgery?**

Dataset: [Romanian Dense Breast Mammography Collection (RDBMC)](https://www.kaggle.com/datasets/bajcsiadel96/romanian-dense-breast-mammography-collection)
— 244 patients, 448 breasts, 2235 images, CC BY 4.0. **Access requested, pending.** Note that the
clinical metadata is `metadata.csv`, not an Excel file as originally described.

Source for the task definition: `../../Cristiana.moroz@ubbcluj.ro.txt` (meeting notes) and the
accompanying recording.
