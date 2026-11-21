# How to demo this to the teacher — step-by-step script

**Written:** 2026-11-08. **Duration:** ~12 minutes plus questions. **Requires:** no data, no GPU, no
code running.

---

## 0. What this demo is, and what it is not

Be straight about this in the first fifteen seconds, because it sets the frame for everything after.

> "The dataset request is still pending, so I can't show you trained numbers. What I can show you is
> that we know exactly what we're building, we've found the three ways this task can go wrong, and
> the day the CSV lands we start training instead of starting to read."

This is a **design-and-literature review demo**. Its claim is not "we built a model", it is "we did
the work that stops us wasting the data when we get it". That is a defensible deliverable, and it is
stronger than a half-trained model on the wrong cohort would have been.

Do **not** improvise numbers, show results from the old DMID pipeline as if they were this task, or
imply we have the reports. If asked something you don't know, say so and write it down.

---

## 1. Before you start — 5-minute checklist

- [ ] Open `documentation/adenopathy-research.md` in a markdown preview (VS Code: `Ctrl+Shift+V`).
      This is the main artefact on screen.
- [ ] Open the [RDBMC Kaggle page](https://www.kaggle.com/datasets/bajcsiadel96/romanian-dense-breast-mammography-collection)
      in a browser tab — you'll show the data dictionary section.
- [ ] Open this file in a second tab, for §4's live example.
- [ ] Have `Cristiana.moroz@ubbcluj.ro.txt` (the meeting notes) ready to show as the source of the
      task definition.
- [ ] Re-read §7 of the research doc. Those four decisions are the spine of the demo — if you only
      get through one thing, make it that list.
- [ ] Know these five numbers cold: **244** patients, **448** breasts, **26.6%** malignant
      (≈**119** breasts), **43.3%** nodal prevalence in the comparable study, target AUC
      **0.70–0.85**.

---

## 2. The demo, step by step

### Step 1 — The task, and where it came from (1 min)

**Show:** the meeting notes txt file.

**Say:** the project pivoted from "normal vs abnormal on DMID" to a specific clinical question agreed
with the doctor: *given a mammogram where the tumour is already contoured, and the accompanying
radiology report, does this patient have axillary adenopathy — lymph-node involvement — at the time
of surgery?* Binary classification, no segmentation.

**Make the point that this matters:** nodal status decides surgical management — sentinel node biopsy
versus full axillary dissection. Getting it preoperatively from imaging the patient already had means
some patients avoid an invasive staging procedure. One of the papers we found argues >40% of
node-negative patients could be spared it.

### Step 2 — What we established about the data without having it (2 min)

**Show:** the Kaggle data dictionary, then §3 of the research doc.

**Say:** we pulled the full dataset metadata through Kaggle's API rather than waiting. Three findings
worth reporting:

1. **There is no Excel file.** The doctor described "a report in the form of an Excel". The actual
   artefact is `metadata.csv` — 51 GB dataset, DICOM plus PNG images, three CSVs. Good news: it is
   richer than an Excel of reports, because it has both the free-text reports *and* structured
   per-breast annotations, *and* English translations of every report.
2. **The unit of annotation is the breast, not the patient.** `Code` is
   `patient_session_class_side`. That suits us — the axilla is ipsilateral — but it means the
   patient-level split problem from stage 3 reappears, and we must group on the 4-digit patient
   prefix.
3. **We found where the label lives:** `Mass_Associated features` is multi-categorical and one of
   its values is literally *axillary adenopathy*. The biopsy-confirmed version is in `Cancer type`
   and `Histopathological diagnosis`.

### Step 3 — Why this is learnable at all (1.5 min)

**Show:** §1 of the research doc.

**Say:** we looked up the mechanism, because it tells us what the model is allowed to look at. The
breast drains via Sappey's plexus, about three quarters of it into the axillary nodes. Tumour cells
enter the lymphatics at the tumour margin — lymphovascular invasion — reach the sentinel node, and
seed the subcapsular sinus, which sits in the node's **cortex**. So the cortex thickens first, then
the fatty hilum gets effaced, then the node rounds out.

**Then land this:** the doctor's note said *"ganglion suspect cu corticala de 5.5mm"*. That is not an
incidental measurement — it is the canonical imaging marker, and literature puts the suspicion
threshold between 2 and 3 mm with >5 mm plus hilum effacement most strongly associated with
malignancy. Reading the mechanism is what let us recognise that sentence for what it is.

**Two routes to prediction**, and we use both: the nodes are often directly visible on the MLO
mammogram, and separately the primary tumour's appearance (spiculated margin, architectural
distortion, size) proxies the aggressiveness that drives nodal spread.

### Step 4 — The leakage audit (2.5 min) — *this is the strongest part, don't rush it*

**Show:** §4 of the research doc, then do the live example in §4 of *this* file.

**Say:** seven columns in the metadata restate the answer, and six of them are not obvious.
`Histopathological diagnosis` is the one the doctor told us to exclude. But the **ultrasound report
is worse**, because ultrasound is where nodes get measured, so that free-text column contains the
cortical thickness in millimetres. Hand that column to a model unscrubbed and you get a beautiful
AUC that means nothing.

**Then:** we can't just drop the report columns, because the multimodal angle is the point of the
project. So we scrub at sentence level and we handle negation — and then we report the before/after
AUC gap as a result, because that gap is the evidence we didn't cheat.

**Finally, the green contour:** if the green outline is burned into the pixels and only appears where
there's a tumour, then "is there a green line?" is a perfect cancer detector — and because adenopathy
correlates with cancer, the nodal scores look great for entirely the wrong reason, invisibly. Fix:
detect the green, extract the polygon, inpaint it out, pass the geometry separately as a crop box.

### Step 5 — Model shortlist and the architecture we chose (2 min)

**Show:** §5 and §6 of the research doc.

**Say, briefly, that we shortlisted across four families:**

| Family | Candidates | Our pick |
| --- | --- | --- |
| Image backbone | ResNet-50, ConvNeXt-T, EfficientNetV2-S, ViT-B/16 | ConvNeXt-T baseline, mostly frozen |
| Mammography-specific | **GMIC**, Mirai, BiomedCLIP, MAM-CLIP | GMIC — built for full-resolution images with tiny lesions |
| Aggregation | ABMIL, CLAM, TransMIL | **ABMIL** — a breast is a bag of its 2–5 views |
| Text | Romanian BERT, RoBERT, BiomedBERT, Bio_ClinicalBERT, TF-IDF | **TF-IDF + Random Forest first** (see below) |
| Tabular | Logistic regression, RF, XGBoost, TabNet | Regularised logistic regression; TabNet rejected at this n |

**The architecture:** two image streams per breast — a tumour patch from the inpainted contour, and
the full MLO frame that actually contains the axilla — through a shared backbone, pooled by attention
MIL, concatenated with scrubbed text features and the permitted tabular features, then a small head.
Attention weights come free and let us check whether the model looked at the axilla or the tumour.

**Then drop the find that will land best:**

> "There's a 2025 paper, *Automated Classification of Romanian Mammography Reports*, that does text
> classification on this exact dataset. First author is Cristiana Moroz-Dubenco — the contact in our
> project notes. TF-IDF plus Random Forest, ~80% on diagnosis, ~73% on BI-RADS, and the English
> translations scored slightly *better* than the Romanian originals. So our text baseline is already
> defined for us, we're not stuck with the thin Romanian clinical-NLP ecosystem, and we have a
> same-dataset citation for related work."

That single finding changes the text plan from "fine-tune a Romanian transformer and hope" to "match
a published baseline, then try to beat it."

### Step 6 — How we will evaluate (1 min)

**Show:** the last paragraph of §7.

**Say:** this is the part we got wrong on DMID in stage 3, so we're fixing it before writing code.
~119 malignant breasts, maybe 30–60 positives. A single hold-out test set would have 8-ish positives
and one flipped case moves accuracy by 10 points. So: repeated stratified **group** cross-validation,
5×5, grouped on the 4-digit patient id, AUC-PR as the headline with bootstrap confidence intervals,
and no single train/val/test number anywhere in the report.

**And calibrate expectations explicitly:** the comparable multimodal study got AUC 0.712 image-only,
0.759 radiomics, 0.846 combined. The one paper reporting 98% split its data at the patch level across
74 patients, and its own authors flag patient-level bias as a limitation. So our target is 0.70–0.85.
**If we come back with 0.95, that's a bug, not a result.**

### Step 7 — The blocker, and what happens the day it clears (1 min)

**Say:** the email requesting access is sent. Everything above is independent of it. The moment
`metadata.csv` arrives, the first four things we run are:

1. Count adenopathy-positive breasts, overall and within the malignant subset — the number that
   decides whether the task is viable as scoped.
2. Check whether `Mass_Associated features` is blank or an explicit negative for mass-free breasts.
3. Count distinct patients contributing malignant breasts (the real n for grouped CV).
4. Grep the report columns for node phrasing to size the scrubbing job, and confirm whether the
   green contour is in the PNG pixels.

Ask the teacher directly: **is there a faster institutional route to the data, or a contact who can
unblock it?** Moroz-Dubenco published on it, so someone in the department has access.

---

## 3. One-slide summary, if you only get two minutes

> Task: binary — does this patient have axillary adenopathy — from a contoured mammogram plus the
> radiology report. Cohort: ~119 malignant breasts, patient-grouped. Label: `Mass_Associated
> features`, with 7 leaking columns excluded and the report text scrubbed at sentence level with
> negation handling. Model: two-stream ConvNeXt/GMIC + attention-MIL, late-fused with TF-IDF text and
> regularised logistic regression on permitted tabular fields. Evaluation: 5×5 stratified group CV,
> AUC-PR with bootstrap CIs. Target 0.70–0.85, benchmarked against a published 0.846 multimodal
> result and a published same-dataset text baseline of ~80%. Data access pending.

---

## 4. Live example — run this on the whiteboard or in a terminal

This is the one thing in the demo that is interactive, and it needs no data. **Say clearly that these
two sentences are synthetic illustrations written from the data dictionary, not real patient reports**
— we don't have those yet.

### 4a. The scrubber

Take a plausible Romanian mammography report sentence:

```
Sân drept: țesut mamar dens, ACR C. Opacitate spiculată de 18 mm în cadranul
supero-extern, cu distorsiune arhitecturală asociată. În axila dreaptă se
evidențiază un ganglion suspect, cu corticala îngroșată de 5,5 mm și hil
adipos șters. BI-RADS 5.
```

Ask the teacher to spot the problem. The third sentence *is the label*. Feed this to a text
classifier and it will score ~perfectly while having learned nothing.

After sentence-level scrubbing on `ganglion|limfoganglion|adenopat|axilar|cortical|nodul limfatic`:

```
Sân drept: țesut mamar dens, ACR C. Opacitate spiculată de 18 mm în cadranul
supero-extern, cu distorsiune arhitecturală asociată. BI-RADS 5.
```

What survives is exactly the §1 route-2 signal — a spiculated 18 mm mass with architectural
distortion in the upper-outer quadrant — which is legitimately predictive and not the answer.

### 4b. The negation trap

Now the sentence that makes keyword matching fail:

```
Fără adenopatii axilare semnificative.
```

Every keyword a naive matcher looks for is present: *adenopat*, *axilar*. A keyword rule labels this
**positive**. The correct label is **negative**. The trigger is the single word *fără* ("without").

**The point to make:** in Romanian radiology reports, negated and affirmed findings share all their
vocabulary. This is why we need the ConText/NegEx algorithm — via medspaCy, with a Romanian trigger
lexicon (*fără*, *nu se evidențiază*, *absent*, *în limite normale*) — rather than regex alone. If
roughly half the adenopathy mentions in the corpus are negations, keyword matching gets the label
wrong on half of them, and the resulting model is worse than useless because it's confidently
inverted.

This example demonstrates competence more efficiently than any trained model would, because it shows
you understand the failure mode rather than just the API.

---

## 5. Questions to expect, and honest answers

**"Why haven't you trained anything?"**
No data. The DMID pipeline from stages 1–2 still runs and its numbers are unchanged; this is a
different task on a different dataset that we don't have yet. The alternative was to train something
on the wrong cohort with leaking features and present a number we'd have to retract.

**"Is 119 cases enough?"**
Honestly, it's marginal, and that's why the evaluation protocol is settled before the code. The
closest published work used 74 patients and 270 patients respectively, so the field operates at this
scale. But it means confidence intervals, grouped CV, and a regularised linear model as the
benchmark — not a 50-million-parameter network and a single accuracy figure.

**"Why not use all 448 breasts? More data is better."**
Because 130 of them are healthy breasts with no tumour at all, where "no adenopathy" is a foregone
conclusion. Include them and the easiest way to score well is to learn "does this breast have
cancer", which is a question nobody asks — in practice you only wonder about the axilla *after*
finding a suspicious mass. We'll run it as an ablation and report the gap, because that gap measures
how much of a naive setup's skill is just malignancy detection.

**"Can't you just use the report text? It says the answer."**
Yes, and that's precisely the problem — see §4 above. Show the live example.

**"What's your novelty?"**
Three things. The comparable mammography paper split its data at patch level across 74 patients and
reports 98%; we do patient-grouped evaluation on a harder, honest label. Second, nobody has combined
this dataset's images with its Romanian report text for the nodal question — the one published text
paper on it does diagnosis and BI-RADS, not adenopathy. Third, the leakage-scrubbing protocol and the
before/after AUC gap is itself a reportable methodological contribution.

**"What if the green contour isn't in the dataset?"**
Then we lose the tumour-patch stream and fall back on `Mass_Localization`, which is quadrant-level
only. The full-MLO stream and the whole text and tabular pipeline are unaffected. It's a known branch
in the plan, not a surprise.

**"What do you need from me?"**
A faster route to the data. Someone in the department has access — Moroz-Dubenco published on this
exact dataset in October 2025.

---

## 6. Optional — adding a running piece

If a static walkthrough feels too thin for the room, the smallest genuinely runnable demo is a
**schema-faithful dry run**: a synthetic `metadata.csv` with the real column names from §3 of the
research doc and ~40 invented rows, put through the actual pipeline — scrubber, ConText negation,
TF-IDF, grouped CV, AUC-PR with CIs. It proves the plumbing works and swaps to real results the
instant the real CSV lands.

It must be labelled **synthetic** on screen and in the report, every time. A reviewer who thinks
those were real patients and finds out otherwise will not trust anything else in the project.

Ask Claude to build it — it's about an hour of work and roughly 150 lines.

---

## 7. Day-one checklist when the data arrives

1. `metadata.csv` only, not the 51 GB. Count positives overall and within malignant.
2. Resolve the blank-vs-negative question for mass-free breasts.
3. Build the patient-grouped CV folds on the 4-digit prefix. Assert no patient spans two folds.
4. Run the scrubber; hand-check 30 reports for missed node mentions and for negations.
5. Fit the logistic-regression nomogram on permitted tabular fields. **This is the number to beat.**
6. Pull ~200 MLO PNGs for the malignant cohort. Test whether the green contour is in the pixels.
7. Only then start on the image branch.
