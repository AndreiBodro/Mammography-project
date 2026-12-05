# Integrating the adenopathy model into an application

For whoever is wiring this model into the web application. It assumes you have cloned the
repository and have never run any of it.

## 0. The short version

```bash
cd software-solution/ai
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

export TORCH_HOME="$HOME/.cache/torch"        # absolute, see §10
export HF_HOME="$HOME/.cache/huggingface"

python -m src.fetch                           # metadata.csv and the image index, no account needed
python -m src.fetch_images --cohort           # 142 mammograms, about 0.9 GB
python -m src.images --size 1024              # preprocess them once, about 3 minutes
python -m src.export_model                    # fit the model and write the bundle, about 2 minutes

python -m src.predict --image <file.png> --side L --report "<romanian report text>"
```

The last command prints a JSON object. If it does, you are done and the rest of this document is
detail.

## 1. What this model answers, and what it does not

**It answers:** given a breast with an already biopsy-confirmed malignant tumour, plus the
Romanian radiology report for that breast, what is the probability that the patient has
**axillary adenopathy** (cancer in the armpit lymph nodes) at the time of surgery?

**It does not answer** whether a mammogram shows cancer. That was the stage-2 task, and it is what
the mock currently in `software-solution/backend/app/model/mock_model.py` pretends to do. The two
are different questions with different inputs and different outputs, so **you cannot drop this
model behind the existing `/api/v1/analyze` contract unchanged.** That endpoint returns
`has_cancer` and a list of `risk_areas`; this model returns one probability per breast and no
regions at all. §5 says what to change.

Three consequences for the user interface:

- The unit is a **breast**, not an image and not a patient. Two images of the same breast produce
  one answer; the left and the right breast are two separate requests.
- The **report text is required** for the model to perform as measured. The text branch is the
  stronger half: text alone scores PR-AUC 0.693, the image alone 0.605, the two together 0.768.
  An image-only request runs the weaker half and `predict` will say so in `warnings`.
- The input is a breast already known to be malignant. Feeding it a screening mammogram of a
  healthy breast is outside everything this model was trained or measured on.

## 2. Where the weights are

There is no 340 MB checkpoint to find, and the repository is not missing one. The adopted model
has three parts and only two of them were ever trained:

| Part | What it is | Size |
| ---- | ---------- | ---- |
| ResNet-50 backbone | torchvision's public ImageNet weights, frozen, never fine-tuned | ~98 MB, downloaded automatically |
| image head | `Dropout` plus `Linear(2048, 2)` | 18 KB |
| text pipeline | TF-IDF vectoriser plus logistic regression | 31 KB |

`python -m src.export_model` writes the two trained parts plus a manifest into
`software-solution/ai/artifacts/deployment/`. The whole bundle is **about 50 KB**.

**Why the repository does not ship it.** Two reasons, and the second is the important one. The
measurement protocol fits a fresh model inside each of 25 cross-validation folds and discards it,
because its purpose is to estimate performance rather than to produce an artifact, so until
`src/export_model.py` existed nothing had ever been fitted on all the data at once. And the
TF-IDF vocabulary is derived from patient report text, which this project keeps out of git. The
source data is public and needs no Kaggle account, so you regenerate the bundle in about an hour
rather than being sent one.

## 3. Setup, step by step

**Python.** 3.11 or newer. `pip install -r software-solution/ai/requirements.txt`. The pinned
`torch==2.14.1` from the cu126 index is required if you are on the lab's GTX 1080; on CPU or a
newer card any recent torch works, but keep the pin unless you have a reason.

**A GPU is optional.** Fitting the bundle on CPU takes roughly half an hour instead of two
minutes. Serving on CPU is about 2 to 4 seconds per image, which is fine for a demo.

**The data.** `python -m src.fetch` pulls `metadata.csv` and the image index from Kaggle with no
credentials. `python -m src.fetch_images --cohort` pulls the 142 mammograms the cohort uses, about
0.9 GB. Nothing lands in git: `data/raw/` and `data/processed*/` are ignored.

**The cache.** `python -m src.images --size 1024` applies windowing, the tissue crop and the
laterality flip once and stores the result, so training and inference do not redo it per epoch.

**The bundle.** `python -m src.export_model`. It prints the operating points as it writes them.

## 4. Calling the model

```python
from src.predict import load_bundle, predict

bundle = load_bundle()                       # once, at application start, not per request

result = predict(
    bundle,
    image_paths=["/tmp/upload_mlo.png"],     # one or more views of ONE breast
    side="L",                                # "L" or "R", mandatory with an image
    mammography_report="Sani cu structura glandular heterogena...",
    ultrasound_report="",                    # optional
)
```

`result` is a plain dictionary:

```json
{
  "probability": 0.63,
  "uncalibrated_probability": 0.78,
  "calibrated": true,
  "positive": true,
  "label": "adenopathy likely",
  "branches": {"text": 0.71, "image": 0.55, "images_scored": 1},
  "operating_point": {"name": "sensitivity_90", "threshold": 0.263,
                      "sensitivity": 0.902, "specificity": 0.623,
                      "npv": 0.913, "ppv": 0.591},
  "model": {"version": "adenopathy-mean-fusion", "cross_validated_pr_auc": 0.768},
  "warnings": [],
  "disclaimer": "Research prototype. Not a medical device and not usable for diagnosis."
}
```

`load_bundle` is the expensive call: measured at 4.4 seconds on this machine, plus the one-off
backbone download the first time. A prediction then takes 1.4 seconds for one view on a GTX 1080.
Hold the `Bundle` for the life of the process; it is read-only and safe to share across requests.

## 5. Wiring it into the FastAPI backend in this repo

The existing route is `software-solution/backend/app/api/routes.py`, which accepts a list of files
and returns `AnalyzeResponse`. Because the question is different, add a second endpoint rather
than bending the first one.

```python
# app/schemas.py
class AdenopathyRequest(BaseModel):
    side: Literal["L", "R"]
    mammography_report: str = ""
    ultrasound_report: str = ""

class AdenopathyResponse(BaseModel):
    probability: float = Field(ge=0, le=1)
    positive: bool
    label: str
    branches: dict
    operating_point: dict
    warnings: list[str]
    disclaimer: str
```

```python
# app/api/routes.py
from src.predict import load_bundle, predict          # see the note on imports below

BUNDLE = load_bundle()                                 # module level: loaded once

@router.post("/adenopathy")
async def adenopathy(
    files: Annotated[list[UploadFile], File()],
    side: Annotated[str, Form()],
    mammography_report: Annotated[str, Form()] = "",
) -> AdenopathyResponse:
    paths = []
    with tempfile.TemporaryDirectory() as workspace:
        for upload in files:
            path = Path(workspace) / (upload.filename or "upload.png")
            path.write_bytes(await upload.read())
            paths.append(path)
        result = predict(
            BUNDLE, image_paths=paths, side=side,
            mammography_report=mammography_report,
        )
    return AdenopathyResponse(**{k: result[k] for k in AdenopathyResponse.model_fields})
```

Two practical notes. The backend does not currently depend on `software-solution/ai`, so either
add it to the backend's dependencies as a path dependency or copy `src/` beside the app; the
import above assumes the former. And `predict` is synchronous and holds the GIL during the
forward pass, so for anything beyond a demo run it in a thread with
`await asyncio.to_thread(predict, ...)` or the event loop will stall for the duration.

## 6. Choosing an operating point

The model outputs a probability. Turning it into a yes or no needs a threshold, and which one is
right depends on what the user does with the answer. All four are in `bundle.json`, measured on
the cross-validated predictions of 114 breasts:

| Operating point | Threshold | Sensitivity | Specificity | PPV | NPV |
| --------------- | --------- | ----------- | ----------- | --- | --- |
| `youden` | 0.329 | 0.87 | 0.69 | 0.63 | 0.89 |
| **`sensitivity_90`** (default) | 0.263 | 0.90 | 0.62 | 0.59 | 0.91 |
| `sensitivity_95` | 0.161 | 0.95 | 0.37 | 0.48 | 0.93 |
| `prevalence` | 0.377 | 0.82 | 0.72 | 0.64 | 0.87 |

**These thresholds are lower than they look**, and lower than an earlier version of this guide
printed. The fused score is now recalibrated before a threshold is read off it, so 0.263 on the
calibrated scale is the same decision 0.450 was on the uncalibrated one. Do not mix the two: use
`probability`, never `uncalibrated_probability`, for the comparison.

`sensitivity_90` is the default because the clinical decision this informs is whether to go
straight to axillary dissection, so a missed node is the expensive error. Change it with
`load_bundle(operating_point="youden")`.

**These numbers are optimistic.** Each threshold was chosen by scanning the same predictions it is
scored on, so expect somewhat worse in practice. The bundle records that caveat in
`operating_point_basis`. They are derived from 570 breast-repeat rows rather than from a
repeat-averaged vector of 114, which is a wider and slightly less flattering basis than the one an
earlier version of this guide used.

### Why there is a calibration step at all

Averaging two probabilities gives a number that ranks breasts well and is not a probability. On
this cohort the raw fused score has a calibration slope of 5.9 and a mean of 0.467 against an
observed prevalence of 0.377, so it over-states risk and uses almost none of its range. A
clinician reading "0.47" would be misled, and a threshold on such a score is arbitrary.

The bundle therefore carries two numbers, a slope and an intercept, and applies
`expit(slope * logit(p) + intercept)` to the fused score. This is a strictly monotone map, so it
**cannot change the ranking**: ROC-AUC and PR-AUC are bit-identical to the uncalibrated pipeline,
and the headline is still PR-AUC 0.768. What it changes is that the number means what it says, and
the Brier score improves on 25 of 25 folds (p < 0.00001). The full account is
`stage5-improvements.md` §8.

**One case is deliberately not calibrated.** The map was fitted on scores produced by both
branches. If only one branch runs, `predict` leaves the score raw, sets `"calibrated": false` and
warns. Surface that warning: a one-branch number is a ranking score, not a risk.

## 7. Five ways to get this wrong

1. **Passing the wrong side.** Preprocessing mirrors every image so the chest wall is on the left
   edge. Pass `"R"` for a left breast and the model sees a mirrored breast and returns a confident,
   meaningless number. `predict` refuses to run on an image without a side, which is the only
   protection available.
2. **Sending both breasts in one request.** One call is one breast. Two views of the same breast
   are averaged, which is correct; two different breasts averaged together is not.
3. **Leaving nodal sentences in the report.** The model was trained on text with every sentence
   mentioning the axilla or a lymph node removed, because the label is read out of those
   sentences. `predict` applies the same scrubbing, so do not pre-clean the text yourself and do
   not paste in a report section the radiologist wrote about the axilla expecting it to help.
4. **Skipping the report.** Allowed, and the result will carry a warning. The probability is then
   coming from the weaker branch alone.
5. **Re-implementing the preprocessing.** Window to the 1st and 99th percentile, crop to tissue,
   mirror by side, LANCZOS to 1024, bilinear to 768, ImageNet normalisation, in that order. Every
   step matters and the order matters. Call `src.predict.preprocess_image` instead of rewriting it.

## 8. Verifying your integration

Score a breast the model was fitted on and check the number is sane. This is a wiring test, not
an evaluation: the model saw this breast in training, so a good answer here proves only that the
plumbing is right.

```bash
cd software-solution/ai
python -m src.predict \
  --image data/raw/rdbmc/pngs/0002_1_M_R_MLO_MAM.png \
  --side R \
  --report "$(python -c "
from src import cohort
b = cohort.build(label_track='both', collections=('dense',))
r = next(x for x in b.records if x.breast_id.endswith('0002_1_M_R'))
print(r.reports.mammography)")"
```

That breast is node positive and the model returns about 0.56 for it, text 0.53 and image 0.58.
Your numbers should match to three decimals; if they do not, the preprocessing or the text path
differs from this repository's.

If `branches.text` and `branches.image` are both present and `probability` is their mean, the
integration is correct. If `branches.text` is `null`, the report never reached the model. If
`warnings` mentions nothing for this side, the side is probably wrong.

## 9. Limits to surface in the interface

Say these in the UI, not only in a README. They are the difference between a demo and a
misleading demo.

- **Not a medical device.** It is a student research prototype and must not inform a real
  decision about a real patient.
- **Measured on 114 breasts from 110 patients**, all dense (BI-RADS C and D), all malignant, from
  one hospital and one scanner. Nothing is known about how it behaves elsewhere.
- **PR-AUC 0.768 against a prevalence of 0.377.** Useful, far from decisive. At the default
  threshold it misses roughly 1 node-positive breast in 11.
- **The probability is now calibrated, within the limits of 114 breasts.** It may be shown as a
  percentage, which an earlier version of this guide advised against. Its calibration slope is
  1.2 against a perfect 1.0 and its mean matches the observed prevalence to three decimals, so
  "roughly a 60% chance" is defensible where "63.0%" is not: round it, and keep the category and
  the threshold beside it. This holds only when `"calibrated": true`.
- **86 of the 114 breasts had only one mammographic view**, so the model is used to seeing one
  image per breast. Supplying two is fine and slightly better supported, not worse.

## 10. Troubleshooting

**`FileNotFoundError: no bundle at .../artifacts/deployment`** You have not run
`python -m src.export_model`. The repository does not ship the bundle. See §2.

**`no cached images under .../data/processed/rdbmc`** Run `python -m src.fetch_images --cohort`
then `python -m src.images --size 1024`.

**98 MB of weights appear in your working directory.** `TORCH_HOME` was unset while
`XDG_CACHE_HOME` was set but empty, which makes torch resolve its cache to a relative path. Export
`TORCH_HOME` to an absolute path and delete the stray `torch/` directory.

**The first request takes 30 seconds.** That is the backbone download. Call `load_bundle()` at
application start rather than inside the request handler.

**CUDA error about kernel images on the lab GTX 1080.** That card is sm_61 and needs
`torch<=2.14.1` from the cu126 index, which is what `requirements.txt` pins. A newer wheel
installs cleanly and then has no kernels for the card.

**The probability is always near 0.5.** Almost always the side is wrong or the report is not
reaching the model. Check `branches` in the response: if one of them is `null`, that branch did
not run.
