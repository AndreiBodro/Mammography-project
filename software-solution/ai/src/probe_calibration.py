"""Put the image branch on the text branch's scale, so ``mean`` can use the better branch.

:mod:`src.pooling_probe` establishes the problem. The frozen-feature probe beats the trained head by
0.065 PR-AUC (p = 0.009), and ``mean`` returns none of that: 0.768 with the head against 0.763 with
the probe, p = 0.63. Averaging two probabilities assumes they sit on comparable scales and has no
coefficient with which to reweight one that does not, and the probe is a logistic regression at
``C = 0.01`` with balanced class weights, so its probabilities are squeezed toward the middle. The
combiner is not the thing to fix; the scale is.

**Where the calibrator may be fitted.** Not on the test fold, which would be transductive and is
exactly why ``stack_lr_calibrated`` is reported but never quoted. Not on the probe's own in-sample
training predictions either: those are better separated than out-of-sample ones, so a calibrator
fitted on them learns a mapping that is too confident and makes the branch worse rather than better.
So inside each outer training split this runs a second, **patient-grouped** cross-validation, takes
the probe's out-of-fold predictions from it, and fits the calibrator on those. The inner loop is
grouped for the same reason the outer one is: a patient's two breasts must not straddle the
boundary.

**The check that it is a scale fix and nothing more.** Calibration is a monotone transform, so it
cannot change the branch's own ranking and must leave its ROC-AUC bit-identical. Platt scaling does
(0.6924 either way). Isotonic regression does **not** -- it is monotone *non-decreasing*, so with ~91
training breasts it ties large runs of scores together and drops the branch's PR-AUC from 0.670 to
0.613. Platt is adopted on that basis; isotonic is kept as a selectable method because that failure
is worth being able to reproduce.

**The result, and what may be claimed from it.** Platt-calibrated, ``mean`` reaches 0.789 PR-AUC,
which raises the gain over text alone from +0.076 to **+0.097 (20/25 folds, p = 0.001)** and is the
best non-transductive number the project has measured. Against the adopted pipeline it is +0.021 at
**p = 0.35**, which this cohort cannot resolve, so it does not displace the quoted headline. See
``documentation/report.md`` §5.6.

    python -m src.probe_calibration                      # all three methods, fused and compared
    python -m src.probe_calibration --method sigmoid     # just the adopted one
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.special import logit
from scipy.stats import wilcoxon
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from src import cohort as cohort_module
from src import fusion, splits, text_baseline
from src import images as images_module
from src.feature_probe import DEFAULT_C
from src.image_baseline import device
from src.pooling_probe import to_breast, trunk

#: The adopted image-branch setting, from report §5.5.
SIZE, CACHE, BATCH = 768, 1024, 8

#: Folds of the inner, patient-grouped loop that produces the calibrator's training data.
INNER_SPLITS = 5

#: Probabilities are clipped before a logit, so a saturated prediction cannot become infinite.
EPS = 1e-6

METHODS = ("none", "sigmoid", "isotonic")


def probe(inverse_regularisation: float = DEFAULT_C):
    """The frozen-feature probe of :mod:`src.feature_probe`, as a fresh unfitted pipeline."""
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=inverse_regularisation, class_weight="balanced", max_iter=5000
        ),
    )


def features(cohort, workers: int = 2) -> tuple[list[str], np.ndarray, np.ndarray, list[str]]:
    """Average-pooled frozen features at the adopted resolution, one row per breast."""
    target = device()
    model = trunk().to(target).eval()
    items = images_module.items_for(cohort.records, size=CACHE)
    if not items:
        raise SystemExit(
            f"no cached images at {CACHE}px. Run `python -m src.images --size {CACHE}` first."
        )
    loader = DataLoader(
        images_module.BreastImageDataset(items, train=False, size=SIZE, cache_size=CACHE),
        batch_size=BATCH,
        shuffle=False,
        num_workers=workers,
    )
    chunks = []
    with torch.no_grad():
        for batch, _ in loader:
            with torch.autocast("cuda", enabled=target.type == "cuda"):
                feature_map = model(batch.to(target)).float()
            chunks.append(feature_map.mean(dim=(2, 3)).cpu().numpy())
    return to_breast(items, np.concatenate(chunks), cohort.records)


def inner_out_of_fold(
    matrix: np.ndarray, targets: np.ndarray, groups: list[str], index: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The probe's out-of-fold predictions *within* a training split, grouped on the patient.

    These, not the in-sample predictions, are what the calibrator is entitled to see.
    """
    y = targets[index]
    held = np.full(len(index), np.nan)
    splitter = StratifiedGroupKFold(
        n_splits=INNER_SPLITS, shuffle=True, random_state=splits.SEED
    )
    for train, validate in splitter.split(
        np.zeros(len(index)), y, groups=[groups[i] for i in index]
    ):
        model = probe().fit(matrix[index[train]], y[train])
        held[validate] = model.predict_proba(matrix[index[validate]])[:, 1]
    return held, y


def fit_calibrator(probabilities: np.ndarray, y: np.ndarray, method: str):
    """A function mapping raw probe probabilities onto calibrated ones.

    Platt scaling fits a logistic regression on the *logit* of the probability, which is a linear
    rescaling of the probe's decision function and therefore strictly monotone.
    """
    p = np.clip(probabilities, EPS, 1 - EPS)
    if method == "sigmoid":
        model = LogisticRegression().fit(logit(p).reshape(-1, 1), y)
        return lambda q: model.predict_proba(
            logit(np.clip(q, EPS, 1 - EPS)).reshape(-1, 1)
        )[:, 1]
    model = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(p, y)
    return lambda q: model.predict(np.clip(q, EPS, 1 - EPS))


def out_of_fold(
    breast_ids: list[str],
    matrix: np.ndarray,
    targets: np.ndarray,
    groups: list[str],
    method: str = "sigmoid",
) -> dict[int, dict[str, float]]:
    """Out-of-fold probe predictions, calibrated in-fold, shaped for :func:`src.fusion.evaluate`.

    Folds are built the way ``fusion.evaluate`` builds them, per repeat with ``seed + repeat``, so
    the two cannot drift apart.
    """
    out: dict[int, dict[str, float]] = {}
    for repeat in range(splits.DEFAULT_REPEATS):
        out[repeat] = {}
        for fold in splits.folds(
            targets.tolist(),
            groups,
            n_splits=splits.DEFAULT_SPLITS,
            seed=splits.SEED + repeat,
            repeat=repeat,
        ):
            train, test = np.array(list(fold.train)), np.array(list(fold.test))
            model = probe().fit(matrix[train], targets[train])
            predictions = model.predict_proba(matrix[test])[:, 1]
            if method != "none":
                held, y_inner = inner_out_of_fold(matrix, targets, groups, train)
                usable = ~np.isnan(held)
                calibrate = fit_calibrator(held[usable], y_inner[usable], method)
                predictions = calibrate(predictions)
            for index, probability in zip(test, predictions):
                out[repeat][breast_ids[index]] = float(probability)
    return out


def _paired(a: list[float], b: list[float]) -> tuple[float, int, int, float]:
    x, y = np.asarray(a, float), np.asarray(b, float)
    usable = ~(np.isnan(x) | np.isnan(y))
    x, y = x[usable], y[usable]
    difference = y - x
    return (
        float(difference.mean()),
        int((difference > 0).sum()),
        int(usable.sum()),
        float(wilcoxon(x, y).pvalue),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", default="all", choices=("all", *METHODS))
    parser.add_argument(
        "--image-metrics",
        type=Path,
        default=Path("artifacts/image_baseline_metrics_768.json"),
        help="the trained head's artifact, i.e. the adopted branch to compare against",
    )
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    cohort = cohort_module.build(label_track="both", collections=("dense",))
    print(f"device: {device()} | {len(cohort.records)} breasts")
    breast_ids, matrix, targets, groups = features(cohort, workers=args.workers)
    print(f"probe matrix {matrix.shape}, positives {targets.sum()}/{len(targets)}")

    text = text_baseline.evaluate(cohort, "tfidf+logreg", scrub=True, include_biopsy=False)
    _, head = fusion.load_image_out_of_fold(args.image_metrics, backbone="resnet50")

    branches = {"trained head": head}
    for method in METHODS if args.method == "all" else (args.method,):
        branches[f"probe {method}"] = out_of_fold(
            breast_ids, matrix, targets, groups, method=method
        )

    print("\nimage-branch score spread, pooled over every fold:")
    for label, oof in branches.items():
        values = np.array([v for repeat in oof.values() for v in repeat.values()])
        print(
            f"  {label:16s} min {values.min():.3f}  mean {values.mean():.3f}  "
            f"max {values.max():.3f}  sd {values.std():.3f}"
        )

    collected = {}
    for label, oof in branches.items():
        results, _note = fusion.evaluate(cohort, text.out_of_fold, oof)
        collected[label] = {r.combiner: r for r in results}
        print(f"\n=== image branch = {label} ===")
        for result in results:
            print(
                f"  {result.combiner:22s} ROC {result.mean('roc_auc'):.3f}  "
                f"PR {result.mean('pr_auc'):.3f}"
            )
        print(fusion.paired_delta(results, "pr_auc"))

    print("\n=== against the adopted pipeline, head + mean, paired on PR-AUC ===")
    base = collected["trained head"]["mean"].folds["pr_auc"]
    for label in branches:
        if label == "trained head":
            continue
        for combiner in ("mean", "stack_lr"):
            delta, better, n, p = _paired(base, collected[label][combiner].folds["pr_auc"])
            print(
                f"  {label:16s} {combiner:9s} {delta:+.3f}  better on {better}/{n}  p={p:.4f}"
            )

    print("\n=== monotonicity check: the branch alone must be unchanged by calibration ===")
    for label in branches:
        if label == "trained head":
            continue
        result = collected[label]["image_only"]
        print(
            f"  {label:16s} ROC {result.mean('roc_auc'):.4f}  PR {result.mean('pr_auc'):.4f}"
        )
    print(
        "\nPlatt preserves the ranking exactly, so it is a pure scale fix. Isotonic ties runs of\n"
        "scores at this sample size and costs the branch real PR-AUC, which is why it is not used."
    )


if __name__ == "__main__":
    main()
