"""The biopsy histopathology as a branch: the half of ``metadata.csv`` nothing had read.

Stage 4 refused the *coded mammographic* description of the tumour as a branch
(:mod:`src.tabular_baseline`, -0.117 PR-AUC fused). That result is often misread as "the tumour
carries no nodal signal". It does not say that. It says the **radiologist's** description of the
tumour carries none, which is a statement about BI-RADS, shape, margin and quadrant.

This module tests the other description of the same tumour: what the **pathologist** found in the
core biopsy. RDBMC publishes Nottingham grade and its three components, ER and PR expression with
their Allred scores, HER2, Ki-67, E-cadherin, tumour-infiltrating lymphocytes, cellularity,
invasiveness and histological type. No model in this project had read any of them. They are also
precisely the inputs of the published sentinel-node nomograms, so this is the same prediction
problem approached from pathology instead of from pixels.

**Admissibility, which turns on timing rather than on content.** The label is a mammographic
observation and the biopsy happens after the mammogram, which sounds disqualifying until you notice
that cohort membership *requires* biopsy-confirmed malignancy. Pathology therefore exists for every
breast the model is ever asked about, and the decision it supports, sentinel-node biopsy against
axillary dissection, is taken at exactly that point. :class:`src.schema.Pathology` carries the full
argument, the one unresolved question (core biopsy or resection specimen) and the single
``metastasis``-coded breast, which is a negative.

**It is not redundant with the text branch**, which is the obvious worry and is settled by the
data rather than argued: RDBMC's ``Biopsy`` column is a boolean, not a narrative, so
:attr:`src.schema.Reports.biopsy` is empty for every dense breast and the text branch sees only the
mammography and ultrasound reports. Neither mentions grade, Ki-67 or receptor status anywhere in
the collection. Whatever this branch contributes is new information, not a re-reading of the prose.

**Three arms, because a 30-feature model on 91 training breasts is its own confound.** Stated
before the run, the univariate gradient is concentrated in one field:

=====================  ============================  =================
Field                  Positive rate                 Cohort coverage
=====================  ============================  =================
Nottingham grade       28.1% / 46.2% / 78.6%         106 of 114
invasiveness           14.3% in-situ, 39.6% invasive  113 of 114
HER2                   41.1% neg, 29.6% equivocal,    101 of 114
                       50.0% positive
ER present             38.9% positive, 45.5% negative 106 of 114
=====================  ============================  =================

Grade is the only clean monotone gradient, and it is a far stronger one than anything in the
mammographic fields (BI-RADS managed 15.8% against 42.1%). So ``grade_only`` is run beside the
``full`` matrix, with a ``nomogram`` arm in between holding the published predictors. If the
2-feature arm matches the 30-feature one, the honest branch is the small one.

**Imputation is transductive and label-free**, matching :mod:`src.tabular_baseline`: a missing
percentage takes the cohort median and a companion indicator records that it was imputed. The
project has measured what that kind of transduction is worth elsewhere (+0.010 PR-AUC for the text
vectoriser, no label leak), which is the scale to read any gain here against.

    python -m src.pathology_baseline              # the three arms alone
    python -m src.pathology_baseline --fusion     # and every fused comparison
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
from src import fusion, paths, rdbmc, splits, text_baseline
from src.pooling_probe import _paired

#: Nottingham scores, 1 to 3, worst lesion governing. Carried as one ordinal column each rather
#: than one-hot, because the scale is ordered and three levels on 114 breasts cannot afford to
#: spend two columns apiece.
ORDINAL = tuple(rdbmc.PATHOLOGY_ORDINAL)

#: Percentages, 0 to 100.
PERCENT = tuple(rdbmc.PATHOLOGY_PERCENT)

#: Multi-valued categorical fields, multi-hot over the values this cohort actually shows.
CATEGORICAL = tuple(rdbmc.PATHOLOGY_CATEGORICAL)

#: The arms. ``full`` is every column built; the other two are named subsets of it.
GRADE_ONLY = ("grade", "grade_missing")

#: The predictors the published sentinel-node nomograms use: grade, age, invasiveness, receptor
#: status, HER2 and histological type. Lobular carcinoma is included on its own because it spreads
#: differently from ductal, which is the clinical reason the type is recorded at all.
NOMOGRAM = (
    "grade",
    "grade_missing",
    "age",
    "age_missing",
    "invasiveness=in-situ",
    "er_present=negative",
    "pr_present=negative",
    "her2=positive",
    "her2=equivocal",
    "diagnoses=lobular carcinoma",
)

ARMS = ("grade_only", "nomogram", "full")

#: Not arms but a decomposition of the winning one, because ``grade_only`` carries a missingness
#: indicator and 8 breasts are ungraded with only 1 positive among them. If the indicator were
#: doing the work, the branch would be detecting which cases got a full biopsy workup rather than
#: anything about the tumour, and that is a process artefact, not biology. Splitting the two
#: columns settles it instead of leaving it as a caveat.
DIAGNOSTIC = {
    "grade, no indicator": ("grade",),
    "indicator alone": ("grade_missing",),
}


def _p(value: float) -> str:
    """A p-value never prints as 0.0000: that claims a precision the test cannot deliver."""
    return "p < 0.0001" if value < 0.0001 else f"p = {value:.4f}"


def build_frame(records: list) -> dict[str, np.ndarray]:
    """Every pathology feature as a named column, insertion-ordered.

    Built once for the whole cohort so the three arms are literally subsets of one matrix and a
    difference between them cannot come from a difference in encoding.
    """
    frame: dict[str, list[float]] = {}

    def column(name: str) -> list[float]:
        return frame.setdefault(name, [])

    # Ordinal and percentage columns, each with its own missingness indicator. The indicator is a
    # feature in its own right: an ungraded biopsy is a real category here, not noise.
    for field_name in ORDINAL + PERCENT:
        observed = [
            value
            for value in (getattr(r.pathology, field_name) for r in records)
            if value is not None
        ]
        median = float(np.median(observed)) if observed else 0.0
        for record in records:
            value = getattr(record.pathology, field_name)
            column(field_name).append(float(value) if value is not None else median)
            column(f"{field_name}_missing").append(0.0 if value is not None else 1.0)

    for field_name in CATEGORICAL:
        vocabulary = sorted(
            {value for r in records for value in getattr(r.pathology, field_name)}
        )
        for value in vocabulary:
            for record in records:
                present = value in getattr(record.pathology, field_name)
                column(f"{field_name}={value}").append(1.0 if present else 0.0)

    # Age is not pathology, but every nomogram uses it and it is complete enough to carry.
    ages = [r.age for r in records if r.age is not None]
    median_age = float(np.median(ages)) if ages else 0.0
    for record in records:
        column("age").append(float(record.age) if record.age is not None else median_age)
        column("age_missing").append(0.0 if record.age is not None else 1.0)

    lengths = {len(values) for values in frame.values()}
    assert lengths == {len(records)}, f"ragged frame: {lengths}"
    return {name: np.asarray(values, dtype=np.float64) for name, values in frame.items()}


def select(
    frame: dict[str, np.ndarray], names: tuple[str, ...]
) -> tuple[np.ndarray, list[str]]:
    """A design matrix of named columns out of the shared frame, in the order given."""
    absent = [name for name in names if name not in frame]
    if absent:
        raise KeyError(f"columns this cohort does not have: {absent}")
    return np.column_stack([frame[name] for name in names]), list(names)


def arm_matrix(frame: dict[str, np.ndarray], arm: str) -> tuple[np.ndarray, list[str]]:
    """One arm's design matrix. ``full`` is every column built; the others are named subsets."""
    if arm == "full":
        return select(frame, tuple(frame))
    return select(frame, {"grade_only": GRADE_ONLY, "nomogram": NOMOGRAM}[arm])


def evaluate(
    matrix: np.ndarray,
    targets: np.ndarray,
    groups: list[str],
    breast_ids: list[str],
    seed: int = splits.SEED,
) -> tuple[dict, dict[int, dict[str, float]]]:
    """The project's 25 folds, returning per-fold metrics and out-of-fold probabilities.

    Identical protocol to every other branch, including the shape of the out-of-fold dictionary, so
    the result drops straight into :func:`src.fusion.evaluate` and the folds are the shared ones a
    paired test needs.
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


def score_mean(
    cohort: cohort_module.Cohort,
    branches: list[dict[int, dict[str, float]]],
    seed: int = splits.SEED,
) -> dict[str, list[float]]:
    """Per-fold metrics for the unweighted mean of several branches, on the project's folds.

    :func:`src.fusion.evaluate` combines exactly two branches, and averaging a third into one of
    its slots gives that branch half the weight of the other. A three-branch comparison needs the
    symmetric mean, so it is scored here instead, reusing the same folds, the same ordering and the
    same treatment of a missing prediction (filled with the training split's prevalence, which is
    uninformative and computed without looking at the test fold).
    """
    breast_ids = [record.breast_id for record in cohort.records]
    targets = np.asarray(cohort.targets)
    folds: dict[str, list[float]] = {"roc_auc": [], "pr_auc": []}

    for repeat in range(splits.DEFAULT_REPEATS):
        rows = [
            np.array([branch.get(repeat, {}).get(b, np.nan) for b in breast_ids], dtype=float)
            for branch in branches
        ]
        for fold in splits.folds(
            targets.tolist(),
            cohort.groups,
            n_splits=splits.DEFAULT_SPLITS,
            seed=seed + repeat,
            repeat=repeat,
        ):
            train, test = list(fold.train), list(fold.test)
            if len(set(targets[test].tolist())) < 2:
                continue
            fill = float(targets[train].mean())
            filled = [np.where(np.isnan(row), fill, row) for row in rows]
            combined = np.mean([row[test] for row in filled], axis=0)
            folds["roc_auc"].append(float(roc_auc_score(targets[test], combined)))
            folds["pr_auc"].append(float(average_precision_score(targets[test], combined)))
    return folds


def coefficients(
    matrix: np.ndarray, targets: np.ndarray, names: list[str]
) -> list[tuple[str, float]]:
    """Which fields the branch leans on, fitted on every breast: for reading, not for scoring.

    In-sample on purpose and never reported as performance. The question it answers is *which*
    pathology field carries the signal, which a cross-validated score cannot show.
    """
    pipeline = make_pipeline(
        StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)
    ).fit(matrix, targets)
    weights = pipeline.steps[1][1].coef_[0]
    return sorted(zip(names, weights), key=lambda pair: -abs(pair[1]))


def coverage(records: list) -> str:
    """How many breasts actually have each pathology block, printed before any score."""
    graded = sum(1 for r in records if r.pathology.is_graded)
    receptors = sum(1 for r in records if r.pathology.er_present)
    her2 = sum(1 for r in records if r.pathology.her2)
    typed = sum(1 for r in records if r.pathology.diagnoses)
    total = len(records)
    return (
        f"  Nottingham grade {graded}/{total}   receptor panel {receptors}/{total}   "
        f"HER2 {her2}/{total}   histological type {typed}/{total}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fusion", action="store_true", help="combine with text and image too")
    parser.add_argument(
        "--image-metrics",
        default=str(paths.artifact_dir() / "image_baseline_metrics_768.json"),
        help="the adopted image run, for the comparison that matters",
    )
    args = parser.parse_args()

    built = cohort_module.build(label_track="both", collections=("dense",))
    targets = np.asarray(built.targets)
    breast_ids = [record.breast_id for record in built.records]
    frame = build_frame(built.records)

    print(f"{len(built)} breasts, {len(frame)} pathology columns built")
    print(coverage(built.records))
    print(f"  chance PR-AUC at this prevalence is {built.prevalence:.3f}")

    payload: dict = {
        "cohort": {"breasts": len(built), "prevalence": built.prevalence},
        "columns": list(frame),
        "arms": {},
    }
    out_of_fold: dict[str, dict[int, dict[str, float]]] = {}

    print("\n=== each arm alone, 25 folds ===")
    for arm in ARMS:
        matrix, names = arm_matrix(frame, arm)
        result, oof = evaluate(matrix, targets, built.groups, breast_ids)
        out_of_fold[arm] = oof
        payload["arms"][arm] = {
            "features": names,
            "roc_auc": result["roc_auc"],
            "pr_auc": result["pr_auc"],
        }
        print(
            f"  {arm:12} {len(names):2} features   "
            f"ROC {np.mean(result['roc_auc']):.3f} +/- {np.std(result['roc_auc']):.3f}   "
            f"PR {np.mean(result['pr_auc']):.3f} +/- {np.std(result['pr_auc']):.3f}"
        )

    print("\n=== is the grade arm riding on its missingness indicator? ===")
    payload["diagnostic"] = {}
    for label, columns in DIAGNOSTIC.items():
        matrix, names = select(frame, columns)
        result, _ = evaluate(matrix, targets, built.groups, breast_ids)
        payload["diagnostic"][label] = {
            "features": names,
            "roc_auc": result["roc_auc"],
            "pr_auc": result["pr_auc"],
        }
        print(
            f"  {label:20} ROC {np.mean(result['roc_auc']):.3f}   "
            f"PR {np.mean(result['pr_auc']):.3f}"
        )
    ungraded = [r for r in built.records if not r.pathology.is_graded]
    print(
        f"  {len(ungraded)} breasts are ungraded, "
        f"{sum(1 for r in ungraded if r.adenopathy.target == 1)} of them positive"
    )

    print("\n=== which fields the full arm leans on (in-sample, for reading only) ===")
    full_matrix, full_names = arm_matrix(frame, "full")
    for name, weight in coefficients(full_matrix, targets, full_names)[:8]:
        print(f"  {name:34} {weight:+.3f}")

    if args.fusion:
        text = text_baseline.evaluate(built, "tfidf+logreg", scrub=True)
        _, image_oof = fusion.load_image_out_of_fold(Path(args.image_metrics), "resnet50")

        adopted, note = fusion.evaluate(built, text.out_of_fold, image_oof)
        by_combiner = {r.combiner: r for r in adopted}
        text_folds = by_combiner["text_only"].folds["pr_auc"]
        adopted_folds = by_combiner["mean"].folds["pr_auc"]
        print(f"\n{note}")
        print(
            f"\n=== the two baselines this has to beat ===\n"
            f"  text alone                     PR {np.nanmean(text_folds):.3f}\n"
            f"  text + image (adopted)         PR {np.nanmean(adopted_folds):.3f}"
        )

        print("\n=== fused, paired over the shared folds ===")
        for arm in ARMS:
            pair, _ = fusion.evaluate(built, text.out_of_fold, out_of_fold[arm])
            mean_folds = {r.combiner: r for r in pair}["mean"].folds["pr_auc"]
            delta, better, compared, pvalue = _paired(text_folds, mean_folds)
            print(
                f"  text + {arm:12} PR {np.nanmean(mean_folds):.3f}   "
                f"{delta:+.4f} vs text          better on {better}/{compared}  {_p(pvalue)}"
            )
            payload["arms"][arm]["text_plus_arm_pr_auc"] = mean_folds

            three = score_mean(built, [text.out_of_fold, image_oof, out_of_fold[arm]])
            delta, better, compared, pvalue = _paired(adopted_folds, three["pr_auc"])
            print(
                f"  text + image + {arm:12} PR {np.mean(three['pr_auc']):.3f}   "
                f"{delta:+.4f} vs adopted  better on {better}/{compared}  {_p(pvalue)}"
            )
            payload["arms"][arm]["three_way_pr_auc"] = three["pr_auc"]

        # The comparison that gives the whole result its meaning: two columns read off a
        # spreadsheet against a frozen ResNet-50 over 142 mammograms, each used the same way, as
        # the second branch beside the same text branch on the same folds.
        grade_folds = payload["arms"]["grade_only"]["text_plus_arm_pr_auc"]
        delta, better, compared, pvalue = _paired(grade_folds, adopted_folds)
        print(
            "\n=== two spreadsheet columns against the image branch ===\n"
            f"  text + image  minus  text + grade_only   {delta:+.4f}   "
            f"image better on {better}/{compared}  {_p(pvalue)}"
        )

        payload["baselines"] = {"text_pr_auc": text_folds, "adopted_pr_auc": adopted_folds}
        print(
            "\n  the three-way rows are the symmetric mean of all three branches, not an average\n"
            "  folded into one slot of a two-branch combiner; see score_mean()"
        )

    target = paths.artifact_dir() / "pathology_metrics.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nwrote {target}")


if __name__ == "__main__":
    main()
