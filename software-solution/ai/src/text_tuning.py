"""Tune the text branch honestly, and measure what tuning it dishonestly would have bought.

The text branch is the stronger of the two at 0.693 PR-AUC and was the only component whose
hyperparameters had never been searched: ``sublinear_tf``, ``min_df``, ``max_df``, the n-gram range,
the stop-word list and ``C`` were all chosen once and left. Searching them on the 25 folds the report
quotes would be the selection problem ``documentation/stage4-improvements.md`` §9 already admits,
except much worse -- four global choices become the best of several hundred, all scored on the folds
that are then reported.

So this produces two numbers, and the distance between them is as interesting as either.

**Nested** is the honest estimate of "a tuned text branch". Inside each outer training split a
patient-grouped inner cross-validation picks the configuration; that winner is refit on the whole
training split and applied to the untouched test fold. Folds may disagree about the best
configuration, and how often they do is itself a measurement: 18 distinct winners across 25 folds
means the inner estimate is too noisy at ~91 training breasts to identify anything stable.

**Flat** scores every configuration directly on the 25 outer folds and keeps the best mean PR-AUC.
That is what tuning on the reported folds produces, and it is not a legitimate estimate of anything.

The measured answer, on this cohort:

===========================================  =========
baseline, hand-chosen and never searched      0.6925
nested, honest                                0.6846
flat best of 288, optimistic                  0.7075
===========================================  =========

**Tuning does not improve this branch.** Nested is 0.008 *below* the baseline, better on 8 of 25
folds, p = 0.26. Even the optimistic best is only +0.015 over settings that were never searched, so
the original choices were close to the best the grid contains.

**Selection optimism is +0.023 PR-AUC**, the gap between flat best and nested. That is an upper bound
for one selection event over a large grid rather than a per-choice figure, but it is worth keeping in
view: it is the same size as the 0.021 difference §5.6 declined to claim between the adopted pipeline
and the calibrated one. A difference that small is the size of the bias a single round of tuning
introduces.

Roughly 1000 s on CPU, no GPU: 186 s for the flat sweep and 815 s for the nested one.

    python -m src.text_tuning              # both searches and the fusion comparison
    python -m src.text_tuning --flat-only  # the optimistic sweep alone, ~3 minutes
"""

import argparse
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from src import cohort as cohort_module
from src import fusion, splits, text_baseline

#: The search space. Every axis is a setting :func:`src.text_baseline._models` fixed without testing.
GRID = {
    "sublinear_tf": [True, False],
    "min_df": [1, 2, 3],
    "max_df": [0.9, 1.0],
    "ngram_range": [(1, 1), (1, 2), (1, 3)],
    "use_stop_words": [True, False],
    "C": [0.1, 0.3, 1.0, 3.0],
}

#: What ``text_baseline`` actually uses, so the search can be compared against it.
BASELINE = {
    "sublinear_tf": True,
    "min_df": 2,
    "max_df": 0.9,
    "ngram_range": (1, 2),
    "use_stop_words": True,
    "C": 1.0,
}

#: Folds of the inner, patient-grouped loop that does the selecting.
INNER_SPLITS = 5


def configurations() -> list[dict]:
    keys = list(GRID)
    return [dict(zip(keys, values)) for values in itertools.product(*(GRID[k] for k in keys))]


def build(config: dict) -> Pipeline:
    """One configuration, otherwise identical to the adopted text pipeline."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    sublinear_tf=config["sublinear_tf"],
                    min_df=config["min_df"],
                    max_df=config["max_df"],
                    ngram_range=config["ngram_range"],
                    stop_words=text_baseline.STOP_WORDS if config["use_stop_words"] else None,
                    strip_accents="unicode",
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=config["C"],
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=splits.SEED,
                ),
            ),
        ]
    )


def fit_predict(
    config: dict, documents: np.ndarray, targets: np.ndarray, train, test
) -> np.ndarray | None:
    """Positive-class probabilities, or ``None`` if this split leaves an empty vocabulary.

    A tight ``min_df`` on a small training split can remove every term. That is a property of the
    configuration, so the fold is skipped rather than the run aborted.
    """
    try:
        model = build(config).fit(documents[train].tolist(), targets[train])
    except ValueError:
        return None
    return model.predict_proba(documents[test].tolist())[:, 1]


def outer_folds(targets: np.ndarray, groups: list[str]) -> list:
    """The project's 25 evaluations, built the way ``fusion.evaluate`` builds them."""
    return [
        fold
        for repeat in range(splits.DEFAULT_REPEATS)
        for fold in splits.folds(
            targets.tolist(),
            groups,
            n_splits=splits.DEFAULT_SPLITS,
            seed=splits.SEED + repeat,
            repeat=repeat,
        )
    ]


def flat_search(grid, documents, targets, folds) -> dict[int, tuple[float, list[float]]]:
    """Every configuration on the reported folds. Optimistic by construction."""
    out = {}
    for index, config in enumerate(grid):
        scores = []
        for fold in folds:
            probabilities = fit_predict(
                config, documents, targets, list(fold.train), list(fold.test)
            )
            if probabilities is not None:
                scores.append(
                    average_precision_score(targets[list(fold.test)], probabilities)
                )
        out[index] = (float(np.mean(scores)) if scores else float("nan"), scores)
    return out


def nested_search(grid, documents, targets, groups, breast_ids, folds):
    """Selection inside each training split, evaluation on the untouched test fold."""
    pr, roc = [], []
    chosen: Counter = Counter()
    out_of_fold: dict[int, dict[str, float]] = {}
    for fold in folds:
        train, test = np.array(list(fold.train)), np.array(list(fold.test))
        y_train = targets[train]
        inner = list(
            StratifiedGroupKFold(
                n_splits=INNER_SPLITS, shuffle=True, random_state=splits.SEED
            ).split(np.zeros(len(train)), y_train, groups=[groups[i] for i in train])
        )
        scores = np.full(len(grid), np.nan)
        for index, config in enumerate(grid):
            values = []
            for inner_train, inner_validate in inner:
                probabilities = fit_predict(
                    config, documents, targets, train[inner_train], train[inner_validate]
                )
                if probabilities is not None:
                    values.append(
                        average_precision_score(
                            targets[train[inner_validate]], probabilities
                        )
                    )
            if values:
                scores[index] = float(np.mean(values))
        pick = int(np.nanargmax(scores))
        chosen[json.dumps(grid[pick], sort_keys=True, default=str)] += 1
        probabilities = fit_predict(grid[pick], documents, targets, train, test)
        pr.append(float(average_precision_score(targets[test], probabilities)))
        roc.append(float(roc_auc_score(targets[test], probabilities)))
        out_of_fold.setdefault(fold.repeat, {}).update(
            {breast_ids[i]: float(p) for i, p in zip(test, probabilities)}
        )
    return pr, roc, chosen, out_of_fold


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--flat-only", action="store_true", help="skip the nested search (~3 min instead of ~17)"
    )
    parser.add_argument(
        "--image-metrics",
        type=Path,
        default=Path("artifacts/image_baseline_metrics_768.json"),
        help="the adopted image branch, for the fusion comparison",
    )
    args = parser.parse_args()

    cohort = cohort_module.build(label_track="both", collections=("dense",))
    documents = np.asarray(
        text_baseline.build_features(cohort.records, False, True), dtype=object
    )
    targets = np.asarray(cohort.targets)
    groups = cohort.groups
    breast_ids = [record.breast_id for record in cohort.records]
    grid = configurations()
    folds = outer_folds(targets, groups)
    print(
        f"{len(documents)} documents, {targets.sum()} positive, "
        f"{len(grid)} configurations, {len(folds)} folds"
    )

    flat = flat_search(grid, documents, targets, folds)
    ranked = sorted((value[0], key) for key, value in flat.items() if not np.isnan(value[0]))
    best_flat_score, best_flat = ranked[-1]
    baseline_index = next(i for i, c in enumerate(grid) if c == BASELINE)
    print("\n=== flat search: every configuration on the reported folds (OPTIMISTIC) ===")
    print(f"  baseline, as adopted      PR-AUC {flat[baseline_index][0]:.4f}")
    print(f"  best of {len(grid)}               PR-AUC {best_flat_score:.4f}  {grid[best_flat]}")
    for score, index in ranked[-5:][::-1]:
        print(f"    {score:.4f}  {grid[index]}")

    if args.flat_only:
        print("\nThis number is not an estimate of anything: it is the best of a few hundred")
        print("configurations scored on the folds we report. Run without --flat-only for the")
        print("nested estimate, which is.")
        return

    pr, roc, chosen, nested_oof = nested_search(
        grid, documents, targets, groups, breast_ids, folds
    )
    print("\n=== nested search: selection inside each training split (HONEST) ===")
    print(f"  ROC-AUC {np.mean(roc):.4f}   PR-AUC {np.mean(pr):.4f}")
    print(f"  {len(chosen)} distinct configurations chosen across {len(folds)} folds")
    for config, count in chosen.most_common(5):
        print(f"    {count:2d}x  {config}")

    baseline_pr = flat[baseline_index][1]
    difference = np.array(pr) - np.array(baseline_pr)
    print(
        f"\n  nested minus baseline: {difference.mean():+.4f}  "
        f"better on {int((difference > 0).sum())}/{len(difference)}  "
        f"p={wilcoxon(baseline_pr, pr).pvalue:.4f}"
    )
    print(f"  SELECTION OPTIMISM (flat best minus nested): {best_flat_score - np.mean(pr):+.4f}")
    print(
        "\nTuning does not improve this branch, and the optimism above is the same size as\n"
        "differences this project has declined to claim elsewhere. Keep the adopted settings."
    )

    baseline_text = text_baseline.evaluate(
        cohort, "tfidf+logreg", scrub=True, include_biopsy=False
    )
    _, head = fusion.load_image_out_of_fold(args.image_metrics, backbone="resnet50")
    for label, text_oof in (
        ("baseline text (adopted)", baseline_text.out_of_fold),
        ("nested-tuned text", nested_oof),
    ):
        results, _note = fusion.evaluate(cohort, text_oof, head)
        print(f"\n=== fusion with {label} ===")
        for result in results:
            print(
                f"  {result.combiner:22s} ROC {result.mean('roc_auc'):.3f}  "
                f"PR {result.mean('pr_auc'):.3f}"
            )
        print(fusion.paired_delta(results, "pr_auc"))


if __name__ == "__main__":
    main()
