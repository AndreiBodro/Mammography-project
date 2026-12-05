"""Fit the adopted model on every breast and write a deployment bundle.

**This module exists because the project did not have a deployable model.** Every number in the
report comes from 25 cross-validation folds, and each fold fits its own text pipeline and its own
image head, scores the held-out breasts and then throws the fitted model away. That is the right
way to *measure* a model on 114 breasts and it leaves nothing to serve. An application needs one
model fitted on all the data, saved to disk, so this is that step.

**What "the weights" actually are**, since the question always comes up and the answer is
surprising. The adopted pipeline has three parts and only two of them are trained:

=========================  =====================================  ==============
Part                       What it is                             Size on disk
=========================  =====================================  ==============
ResNet-50 backbone         torchvision's ImageNet weights,        ~98 MB, and it
                           frozen, never fine-tuned here          is downloaded
image head                 ``Linear(2048, 2)`` plus dropout       ~16 KB
text pipeline              TF-IDF vectoriser + logistic           a few hundred
                           regression over the Romanian reports   KB
=========================  =====================================  ==============

So there is no 340 MB checkpoint to hunt for. The backbone is a standard public download that
``torchvision`` fetches on first use, and everything this project trained fits in well under a
megabyte. ``artifacts/*.pt`` is gitignored for the training runs, which is why a clone looks like
it has no weights: it has none because it needs none until this module is run.

**The bundle is not committed and should not be.** The TF-IDF vocabulary is built from patient
report text, and while it is aggregate, the project's rule is that nothing derived from patient
data enters git. The data is public on Kaggle and needs no account, so whoever integrates the
model regenerates the bundle in about an hour rather than being sent one.

**What is fitted here, exactly as the adopted pipeline specifies it.** The text branch is
TF-IDF with sublinear term frequency, 1 to 2 grams, Romanian stop words and accent stripping,
into a balanced logistic regression at C = 1.0, over side-segmented and nodally scrubbed report
text. The image branch is a frozen ImageNet ResNet-50 with a fresh two-logit head trained for 30
epochs at 768px with AdamW, cosine annealing and inverse-frequency class weights. The two
probabilities are averaged, which is the ``mean`` combiner that scored PR-AUC 0.768.

**The operating points come from cross-validation, not from this fit.** A threshold chosen on the
same breasts the model was fitted on is meaningless, so the thresholds written into the bundle are
derived from the committed out-of-fold predictions in ``artifacts/`` and carry the sensitivity and
specificity they achieved there. Those are honest estimates of what the app will see.

    python -m src.export_model              # fit both branches, write artifacts/deployment/
    python -m src.export_model --epochs 30
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader

from src import cohort as cohort_module
from src import fusion, paths, splits, text_baseline
from src import images as images_module
from src.image_baseline import _class_weights, build_model, device

#: The adopted configuration. Changing any of these makes the bundle something other than the
#: model the report measured, so they are constants here rather than defaults to be overridden.
BACKBONE = "resnet50"
INPUT_SIZE = 768
CACHE_SIZE = 1024
BATCH = 8
EPOCHS = 30
LEARNING_RATE = 3e-4
TEXT_MODEL = "tfidf+logreg"

#: Candidate operating points, each evaluated on the out-of-fold predictions. An application has
#: to pick one, and which one depends on what the user does with the answer, so the bundle carries
#: all of them with their measured behaviour instead of silently choosing.
OPERATING_POINTS = ("youden", "sensitivity_90", "sensitivity_95", "prevalence")


def deployment_dir() -> Path:
    return paths.artifact_dir() / "deployment"


def fit_text(cohort) -> object:
    """The text pipeline fitted on every breast, with the same scrubbing the evaluation used."""
    documents = text_baseline.build_features(cohort.records, include_biopsy=True, scrub=True)
    pipeline = text_baseline._models()[TEXT_MODEL]
    pipeline.fit(documents, cohort.targets)
    return pipeline


def fit_image_head(cohort, epochs: int, target: torch.device) -> tuple[nn.Module, int]:
    """The two-logit head trained on every cached cohort image, backbone frozen throughout.

    Mirrors :func:`src.image_baseline.train_fold` in every setting that affects the result. The
    backbone is never put in train mode, which is deliberate: ``requires_grad=False`` alone leaves
    BatchNorm updating its running statistics, and that bug once put this branch below chance.
    """
    torch.manual_seed(splits.SEED)
    items = images_module.items_for(cohort.records, size=CACHE_SIZE)
    if not items:
        raise RuntimeError(
            f"no cached images under {images_module.cache_root()}. Run "
            f"`python -m src.fetch_images --cohort` then `python -m src.images --size {CACHE_SIZE}`."
        )
    dataset = images_module.BreastImageDataset(
        items, train=True, size=INPUT_SIZE, cache_size=CACHE_SIZE
    )
    loader = DataLoader(dataset, batch_size=BATCH, shuffle=True, num_workers=2)

    model = build_model(BACKBONE, trainable_blocks=0).to(target)
    model.eval()  # never .train(): see the docstring
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimiser = torch.optim.AdamW(trainable, lr=LEARNING_RATE, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=max(epochs, 1))
    criterion = nn.CrossEntropyLoss(weight=_class_weights(items, target))

    for _ in range(epochs):
        for batch, labels in loader:
            logits = model(batch.to(target))
            loss = criterion(logits, labels.to(target))
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        scheduler.step()
    return model, len(items)


def operating_points(probabilities: np.ndarray, targets: np.ndarray) -> dict:
    """Thresholds and what each achieved out of fold.

    ``youden`` maximises sensitivity plus specificity and is the usual default. The two
    sensitivity-floor points are the ones a rule-out tool wants, since the decision this model
    informs is whether to go straight to axillary dissection, and missing nodal disease is the
    expensive error. ``prevalence`` is the naive 0.377 cut, included so a reader can see what the
    obvious choice would have done.
    """
    order = np.argsort(-probabilities)
    ranked_truth = targets[order]
    positives, negatives = targets.sum(), len(targets) - targets.sum()
    found = {}
    for name in OPERATING_POINTS:
        if name == "prevalence":
            threshold = float(targets.mean())
        else:
            best, threshold = None, 0.5
            for index in range(len(ranked_truth)):
                cut = float(probabilities[order][index])
                predicted = probabilities >= cut
                sensitivity = float((predicted & (targets == 1)).sum() / max(positives, 1))
                specificity = float((~predicted & (targets == 0)).sum() / max(negatives, 1))
                if name == "youden":
                    score = sensitivity + specificity
                    if best is None or score > best:
                        best, threshold = score, cut
                else:
                    floor = 0.90 if name == "sensitivity_90" else 0.95
                    if sensitivity >= floor and (best is None or specificity > best):
                        best, threshold = specificity, cut
        predicted = probabilities >= threshold
        true_positive = int((predicted & (targets == 1)).sum())
        false_positive = int((predicted & (targets == 0)).sum())
        true_negative = int((~predicted & (targets == 0)).sum())
        false_negative = int((~predicted & (targets == 1)).sum())
        found[name] = {
            "threshold": round(float(threshold), 4),
            "sensitivity": round(true_positive / max(true_positive + false_negative, 1), 3),
            "specificity": round(true_negative / max(true_negative + false_positive, 1), 3),
            "ppv": round(true_positive / max(true_positive + false_positive, 1), 3),
            "npv": round(true_negative / max(true_negative + false_negative, 1), 3),
            "confusion": {
                "tp": true_positive, "fp": false_positive,
                "tn": true_negative, "fn": false_negative,
            },
        }
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument(
        "--image-metrics",
        default=str(paths.artifact_dir() / "image_baseline_metrics_768.json"),
        help="the committed out-of-fold predictions the thresholds are derived from",
    )
    args = parser.parse_args()

    built = cohort_module.build(label_track="both", collections=("dense",))
    targets = np.asarray(built.targets)
    print(built.summary().splitlines()[0])

    out = deployment_dir()
    out.mkdir(parents=True, exist_ok=True)

    print("\nfitting the text branch on every breast")
    text_pipeline = fit_text(built)
    joblib.dump(text_pipeline, out / "text_pipeline.joblib")
    vocabulary = len(text_pipeline.named_steps["tfidf"].vocabulary_)
    print(f"  {vocabulary} vocabulary terms, written to {out / 'text_pipeline.joblib'}")

    print(f"\ntraining the image head on every image, {args.epochs} epochs at {INPUT_SIZE}px")
    target_device = device()
    model, image_count = fit_image_head(built, args.epochs, target_device)
    head = model.fc.state_dict()
    torch.save(head, out / "image_head.pt")
    size_kb = (out / "image_head.pt").stat().st_size / 1024
    print(f"  {image_count} images, head saved to {out / 'image_head.pt'} ({size_kb:.0f} KB)")

    print("\nderiving operating points from the committed out-of-fold predictions")
    text_result = text_baseline.evaluate(built, TEXT_MODEL, scrub=True)
    _, image_oof = fusion.load_image_out_of_fold(Path(args.image_metrics), BACKBONE)
    rows, _ = fusion.evaluate(built, text_result.out_of_fold, image_oof)
    mean_row = {row.combiner: row for row in rows}["mean"]

    repeats = sorted(text_result.out_of_fold)
    averaged = []
    for breast_id in [record.breast_id for record in built.records]:
        values = [
            (text_result.out_of_fold[r].get(breast_id, np.nan) + image_oof[r].get(breast_id, np.nan))
            / 2.0
            for r in repeats
        ]
        averaged.append(float(np.nanmean(values)))
    fused = np.asarray(averaged)
    points = operating_points(fused, targets)
    pooled = roc_auc_score(targets, fused)
    print(
        f"  ROC-AUC of the repeat-averaged out-of-fold vector: {pooled:.3f}\n"
        f"  (pooled over all breasts at once, so it is NOT the headline figure: the per-fold mean\n"
        f"   is PR-AUC {np.nanmean(mean_row.folds['pr_auc']):.3f}, and this is the vector the\n"
        f"   thresholds below are read off, nothing more)"
    )
    for name, row in points.items():
        print(
            f"  {name:15} threshold {row['threshold']:.3f}   "
            f"sens {row['sensitivity']:.2f}  spec {row['specificity']:.2f}  "
            f"PPV {row['ppv']:.2f}  NPV {row['npv']:.2f}"
        )

    bundle = {
        "model": "adenopathy-mean-fusion",
        "fitted_on": {"breasts": len(built), "images": image_count, "prevalence": built.prevalence},
        "image": {
            "backbone": BACKBONE,
            "weights": "torchvision IMAGENET1K_V2, downloaded at load time, not stored here",
            "input_size": INPUT_SIZE,
            "cache_size": CACHE_SIZE,
            "epochs": args.epochs,
            "head_file": "image_head.pt",
        },
        "text": {
            "model": TEXT_MODEL,
            "pipeline_file": "text_pipeline.joblib",
            "vocabulary_terms": vocabulary,
            "scrubbed": True,
        },
        "fusion": "mean of the two probabilities",
        "cross_validated_performance": {
            "pr_auc": float(np.nanmean(mean_row.folds["pr_auc"])),
            "roc_auc": float(np.nanmean(mean_row.folds["roc_auc"])),
            "folds": f"{splits.DEFAULT_REPEATS} repeats x {splits.DEFAULT_SPLITS} splits",
            "note": "measured out of fold; the bundle itself is fitted on all breasts",
        },
        "operating_points": points,
        "operating_point_basis": {
            "derived_from": "out-of-fold predictions averaged over the 5 repeats, 114 breasts",
            "pooled_roc_auc": round(float(pooled), 4),
            "caveat": (
                "each threshold was chosen by scanning this same vector, so its sensitivity and "
                "specificity are optimistic by an unmeasured amount. Treat them as the best case "
                "and expect a little worse in the application."
            ),
        },
        "not_a_medical_device": True,
    }
    (out / "bundle.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    print(f"\nwrote {out / 'bundle.json'}")
    print(f"total bundle size: {sum(f.stat().st_size for f in out.iterdir()) / 1024:.0f} KB")


if __name__ == "__main__":
    main()
