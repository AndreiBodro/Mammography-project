"""The coded tumour description as a third branch: what the radiologist wrote down as fields.

Raised in the stage-4 presentation: the model should be reading **the tumour and the doctor's
notes**, not hunting the axilla. The text branch already reads the notes as prose. This module
reads the part of the same examination that RDBMC publishes as *structured fields* -- BI-RADS,
breast composition, the mass's shape, margin and quadrant, and the patient's age -- which is the
most direct form the tumour's description comes in.

**Why this is admissible and the label is not in it.** The adenopathy label lives in
``Mass_Associated features``, and that column never enters a feature here; :class:`src.schema.Lesion`
excludes it at the loader. Everything used is a *mammographic* description of the primary tumour,
produced before any nodal specimen existed, which is exactly the evidence a clinician weighs when
judging nodal risk. One borderline case is recorded rather than hidden: a single cohort breast has
its mass localised to the ``axilla``, and that breast is a **negative**, so the quadrant field is
not a disguised label.

**What to expect, stated before the run.** Univariate, these fields are weak. Across the 114
breasts the only descriptor with an obvious gradient is BI-RADS -- 42.1% positive at BI-RADS 5
against 15.8% at BI-RADS 4 -- while shape and margin barely move the rate (spiculated 39.7% against
circumscribed 27.6%) and the quadrant codes scatter over cells of 3 to 59 breasts. A branch built
on them is therefore expected to be weak on its own. It is still worth measuring, for two reasons:
it is free, needing no GPU and no forward pass, and it is the cheapest possible test of whether the
*tumour* carries the nodal signal that the imaging branch has been struggling to extract.

**It is also partly redundant with the text branch by construction.** The fields and the Romanian
report describe the same examination, so a gain over text alone is the interesting number, not a
gain over chance. That comparison is paired over the shared folds like every other in this project.

    python -m src.tabular_baseline              # the branch alone and fused with text
    python -m src.tabular_baseline --fusion     # and the three-way combination
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import cohort as cohort_module
from src import fusion, paths, splits, text_baseline
from src.pooling_probe import _paired


def _p(value: float) -> str:
    """A p-value never prints as 0.0000: that claims a precision the test cannot deliver."""
    return "p < 0.0001" if value < 0.0001 else f"p = {value:.4f}"

#: Single-valued categorical columns, one-hot encoded.
CATEGORICAL = ("birads", "composition")

#: Multi-valued lesion descriptors: a breast with two lesions can be both irregular and lobulated,
#: so these are multi-hot rather than one-hot. Collapsing them to "the first lesion" would discard
#: the second, and 8 of 114 breasts have lesions in different halves of the breast.
MULTI = ("shapes", "margins", "localisations")

#: Numeric columns, standardised with the rest of the matrix by the pipeline's scaler.
NUMERIC = ("age", "lesion_rows")

#: Age is missing for a handful of breasts; the median of the cohort stands in, and a companion
#: indicator column records that it was imputed so the model can use the fact of missingness.
AGE_MISSING = "age_missing"


def vocabulary(records: list) -> dict[str, tuple[str, ...]]:
    """Every value each coded field takes in this cohort, sorted so the column order is stable."""
    vocab: dict[str, tuple[str, ...]] = {}
    for column in CATEGORICAL:
        vocab[column] = tuple(sorted({getattr(r, column) or "(blank)" for r in records}))
    for column in MULTI:
        values: set[str] = set()
        for record in records:
            values.update(getattr(record.lesion, column))
        vocab[column] = tuple(sorted(values))
    return vocab


def feature_names(vocab: dict[str, tuple[str, ...]]) -> list[str]:
    names = []
    for column in CATEGORICAL + MULTI:
        names.extend(f"{column}={value}" for value in vocab[column])
    names.extend(NUMERIC)
    names.append(AGE_MISSING)
    return names


def build_matrix(records: list) -> tuple[np.ndarray, list[str]]:
    """One row per breast of coded tumour description. No text, no pixels."""
    vocab = vocabulary(records)
    ages = [r.age for r in records if r.age is not None]
    median_age = float(np.median(ages)) if ages else 0.0

    rows = []
    for record in records:
        row: list[float] = []
        for column in CATEGORICAL:
            value = getattr(record, column) or "(blank)"
            row.extend(1.0 if value == option else 0.0 for option in vocab[column])
        for column in MULTI:
            present = set(getattr(record.lesion, column))
            row.extend(1.0 if option in present else 0.0 for option in vocab[column])
        row.append(float(record.age) if record.age is not None else median_age)
        row.append(float(record.lesion_rows))
        row.append(0.0 if record.age is not None else 1.0)
        rows.append(row)
    return np.asarray(rows, dtype=np.float64), feature_names(vocab)


def evaluate(
    matrix: np.ndarray,
    targets: np.ndarray,
    groups: list[str],
    breast_ids: list[str],
    seed: int = splits.SEED,
) -> tuple[dict, dict[int, dict[str, float]]]:
    """The project's 25 folds, returning per-fold metrics and out-of-fold probabilities.

    The out-of-fold dictionary is shaped for :func:`src.fusion.evaluate`, so the branch can be
    combined with the other two without any reshaping at the call site.
    """
    roc, pr = [], []
    out_of_fold: dict[int, dict[str, float]] = {}
    for repeat in range(splits.DEFAULT_REPEATS):
        out_of_fold[repeat] = {}
        for fold in splits.folds(
            targets.tolist(),
            groups,
            n_splits=splits.DEFAULT_SPLITS,
            seed=seed + repeat,
            repeat=repeat,
        ):
            train, test = list(fold.train), list(fold.test)
            pipeline = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000),
            )
            pipeline.fit(matrix[train], targets[train])
            probabilities = pipeline.predict_proba(matrix[test])[:, 1]
            if len(set(targets[test].tolist())) > 1:
                roc.append(float(roc_auc_score(targets[test], probabilities)))
                pr.append(float(average_precision_score(targets[test], probabilities)))
            for index, probability in zip(test, probabilities):
                out_of_fold[repeat][breast_ids[index]] = float(probability)
    return {"roc_auc": roc, "pr_auc": pr, "folds": len(roc)}, out_of_fold


def coefficients(matrix: np.ndarray, targets: np.ndarray, names: list[str]) -> list[tuple[str, float]]:
    """Which fields the branch leans on, fitted on every breast -- for reading, not for scoring.

    Fitted in-sample on purpose and never reported as performance: the question it answers is
    *which* coded field carries the signal, which the cross-validated score cannot show.
    """
    pipeline = make_pipeline(
        StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)
    ).fit(matrix, targets)
    weights = pipeline.steps[1][1].coef_[0]
    return sorted(zip(names, weights), key=lambda pair: -abs(pair[1]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fusion", action="store_true", help="combine with text and image too")
    parser.add_argument(
        "--image-metrics",
        default=str(paths.artifact_dir() / "image_baseline_metrics_768.json"),
        help="the adopted image run, for the three-way comparison",
    )
    args = parser.parse_args()

    built = cohort_module.build(label_track="both", collections=("dense",))
    targets = np.asarray(built.targets)
    matrix, names = build_matrix(built.records)
    print(f"{len(built)} breasts, {matrix.shape[1]} coded features: {matrix.shape}")

    breast_ids = [record.breast_id for record in built.records]
    result, tabular_oof = evaluate(matrix, targets, built.groups, breast_ids)
    print(
        f"\n=== coded tumour description alone, 25 folds ===\n"
        f"  ROC {np.mean(result['roc_auc']):.3f} +/- {np.std(result['roc_auc']):.3f}   "
        f"PR {np.mean(result['pr_auc']):.3f} +/- {np.std(result['pr_auc']):.3f}"
    )
    print(f"  chance PR-AUC at this prevalence is {built.prevalence:.3f}")

    print("\n=== which fields it leans on (in-sample, for reading only) ===")
    for name, weight in coefficients(matrix, targets, names)[:8]:
        print(f"  {name:34} {weight:+.3f}")

    payload = {
        "cohort": {"breasts": len(built), "prevalence": built.prevalence},
        "features": names,
        "tabular": {"roc_auc": result["roc_auc"], "pr_auc": result["pr_auc"]},
    }

    if args.fusion:
        text = text_baseline.evaluate(built, "tfidf+logreg", scrub=True)
        _, image_oof = fusion.load_image_out_of_fold(Path(args.image_metrics), "resnet50")

        print("\n=== fused, paired against text alone over the shared folds ===")
        combinations = {
            "text + tabular": (text.out_of_fold, tabular_oof),
            "text + image (adopted)": (text.out_of_fold, image_oof),
        }
        baseline = None
        for name, (first, second) in combinations.items():
            results, _ = fusion.evaluate(built, first, second)
            by_combiner = {r.combiner: r for r in results}
            if baseline is None:
                baseline = by_combiner["text_only"].folds["pr_auc"]
            mean_folds = by_combiner["mean"].folds["pr_auc"]
            delta, better, compared, pvalue = _paired(baseline, mean_folds)
            print(
                f"  {name:24} mean PR {np.nanmean(mean_folds):.3f}   "
                f"{delta:+.4f} vs text  better on {better}/{compared}  {_p(pvalue)}"
            )
            payload[name.replace(" ", "_")] = {"pr_auc": mean_folds}

        # Three-way: average the tabular branch into the adopted pair, which is the only way to
        # add a branch to `mean` without fitting anything.
        three_way: dict[int, dict[str, float]] = {}
        for repeat in text.out_of_fold:
            three_way[repeat] = {}
            for breast in text.out_of_fold[repeat]:
                values = [
                    image_oof.get(repeat, {}).get(breast),
                    tabular_oof.get(repeat, {}).get(breast),
                ]
                present = [v for v in values if v is not None]
                three_way[repeat][breast] = float(np.mean(present)) if present else float("nan")
        results, _ = fusion.evaluate(built, text.out_of_fold, three_way)
        by_combiner = {r.combiner: r for r in results}
        mean_folds = by_combiner["mean"].folds["pr_auc"]
        delta, better, compared, pvalue = _paired(baseline, mean_folds)
        print(
            f"  {'text + image + tabular':24} mean PR {np.nanmean(mean_folds):.3f}   "
            f"{delta:+.4f} vs text  better on {better}/{compared}  {_p(pvalue)}"
        )
        print(
            "  note the three-way row weights text 1/2 and the other two 1/4 each, because the\n"
            "  second slot is their average; it is not a symmetric three-way mean"
        )
        payload["text_image_tabular"] = {"pr_auc": mean_folds}

    target = paths.artifact_dir() / "tabular_metrics.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nwrote {target}")


if __name__ == "__main__":
    main()
