"""How precise is 0.768, and does it hold in subgroups? Two questions never asked here.

Every result in this project is reported as a mean over 25 folds with a fold standard deviation.
That number answers "how much does the score move when the split moves", which is worth knowing
and is **not** a confidence interval. It says nothing about how much the score would move if the
study had recruited a different 110 patients, and that is the question a reader of the report
actually has.

**The resampling unit is the patient, not the breast.** 114 breasts come from 110 patients, and a
patient's two breasts share her reports, her scanner session and her pathology. Resampling breasts
would treat those as independent and return an interval that is too narrow. :func:`bootstrap`
draws patients with replacement and takes all of each drawn patient's breasts.

**What the interval is for, stated precisely, because it is not the headline.** The headline 0.768
is the mean of 25 per-fold PR-AUCs. This module scores the **repeat-averaged out-of-fold vector**,
one prediction per breast pooled over the 5 repeats, which is a different estimator and gives a
different point value. Both are honest; they answer different questions, and quoting an interval
from one beside a point estimate from the other would be wrong. The report prints both.

**Two warnings about PR-AUC under a bootstrap.** Its baseline is the prevalence, so a resample that
happens to draw more node-positive patients raises PR-AUC for a reason that has nothing to do with
the model. The prevalence spread across resamples is therefore reported beside the interval, and
ROC-AUC, which is prevalence-invariant, is the cleaner of the two intervals. The **gain** of fusion
over text is computed within each resample, so the cohort variation that both branches share
cancels, which is the same logic as the paired Wilcoxon used everywhere else.

Recalibration does not appear here. It is monotone, so every metric in this module is identical
before and after it, which :mod:`src.calibration` establishes.

    python -m src.intervals                 # 2000 patient-level resamples, ~1 minute CPU
    python -m src.intervals --resamples 200 # quick pass while editing
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from src import cohort as cohort_module
from src import fusion, paths, text_baseline

#: Resamples. 2000 is enough for a 95% percentile interval to be stable in the third decimal.
DEFAULT_RESAMPLES = 2000

#: Fixed so the published interval is reproducible, not redrawn on every run.
SEED = 20261206

#: Below this many positives an AUC within a subgroup is not worth reading, and is reported with
#: the count rather than suppressed, so the reader can see why it is being discounted.
MIN_POSITIVES = 5


def repeat_averaged(
    out_of_fold: dict[int, dict[str, float]], breast_ids: list[str]
) -> np.ndarray:
    """One score per breast, averaged over the repeats. Every breast appears once per repeat."""
    repeats = sorted(out_of_fold)
    return np.array(
        [float(np.nanmean([out_of_fold[r].get(b, np.nan) for r in repeats])) for b in breast_ids],
        dtype=float,
    )


def scores(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """The two threshold-free metrics. Undefined on a single-class draw, which is reported."""
    if len(set(y.tolist())) < 2:
        return {"roc_auc": float("nan"), "pr_auc": float("nan")}
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
    }


def bootstrap(
    y: np.ndarray,
    vectors: dict[str, np.ndarray],
    groups: list[str],
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = SEED,
) -> dict:
    """Percentile intervals over patient-level resamples, plus the paired fusion gain.

    Returns, for each vector, the point estimate on the full cohort and the 2.5th and 97.5th
    percentiles of the resampled distribution; and for the gain, the same over the within-resample
    difference. Degenerate draws, where every drawn patient has the same label, are counted and
    excluded rather than silently scored as 0.5.
    """
    by_patient: dict[str, list[int]] = defaultdict(list)
    for index, patient in enumerate(groups):
        by_patient[patient].append(index)
    patients = sorted(by_patient)
    rng = np.random.default_rng(seed)

    point = {name: scores(y, vector) for name, vector in vectors.items()}
    draws: dict[str, dict[str, list[float]]] = {
        name: {"roc_auc": [], "pr_auc": []} for name in vectors
    }
    gain = {"roc_auc": [], "pr_auc": []}
    prevalences, degenerate = [], 0

    for _ in range(resamples):
        drawn = rng.choice(len(patients), size=len(patients), replace=True)
        rows = np.array(
            [index for position in drawn for index in by_patient[patients[position]]]
        )
        y_draw = y[rows]
        if len(set(y_draw.tolist())) < 2:
            degenerate += 1
            continue
        prevalences.append(float(y_draw.mean()))
        drawn_scores = {name: scores(y_draw, vector[rows]) for name, vector in vectors.items()}
        for name, values in drawn_scores.items():
            for metric in ("roc_auc", "pr_auc"):
                draws[name][metric].append(values[metric])
        for metric in ("roc_auc", "pr_auc"):
            gain[metric].append(drawn_scores["mean"][metric] - drawn_scores["text"][metric])

    def interval(values: list[float]) -> dict:
        array = np.asarray(values, dtype=float)
        return {
            "lo": round(float(np.percentile(array, 2.5)), 4),
            "hi": round(float(np.percentile(array, 97.5)), 4),
            "bootstrap_mean": round(float(array.mean()), 4),
        }

    return {
        "resamples": resamples,
        "usable": len(prevalences),
        "degenerate_draws": degenerate,
        "prevalence": {
            "cohort": round(float(y.mean()), 4),
            "resample_lo": round(float(np.percentile(prevalences, 2.5)), 4),
            "resample_hi": round(float(np.percentile(prevalences, 97.5)), 4),
        },
        "branches": {
            name: {
                metric: {"point": round(point[name][metric], 4), **interval(draws[name][metric])}
                for metric in ("roc_auc", "pr_auc")
            }
            for name in vectors
        },
        "gain_over_text": {
            metric: {
                "point": round(point["mean"][metric] - point["text"][metric], 4),
                **interval(gain[metric]),
                "excludes_zero": bool(
                    np.percentile(np.asarray(gain[metric]), 2.5) > 0
                    or np.percentile(np.asarray(gain[metric]), 97.5) < 0
                ),
            }
            for metric in ("roc_auc", "pr_auc")
        },
    }


def age_band(age: int | None, cuts: tuple[float, float]) -> str:
    if age is None:
        return "unknown"
    if age < cuts[0]:
        return f"under {int(cuts[0])}"
    if age < cuts[1]:
        return f"{int(cuts[0])} to {int(cuts[1]) - 1}"
    return f"{int(cuts[1])} and over"


def subgroups(
    cohort, y: np.ndarray, vectors: dict[str, np.ndarray]
) -> dict[str, list[dict]]:
    """Fusion and text within each subgroup, with the counts that say how far to trust them.

    Nothing is suppressed. A stratum with three positives gets its number printed next to the
    three, because a reader who cannot see the count cannot discount the number.
    """
    ages = [record.age for record in cohort.records]
    present = np.array([a for a in ages if a is not None], dtype=float)
    cuts = tuple(np.percentile(present, [33.3, 66.7]))

    definitions = {
        "BI-RADS": [record.birads or "unknown" for record in cohort.records],
        "density": [record.composition or "unknown" for record in cohort.records],
        "age": [age_band(a, cuts) for a in ages],
    }

    out: dict[str, list[dict]] = {}
    for name, labels in definitions.items():
        rows = []
        for value in sorted(set(labels)):
            index = np.array([i for i, v in enumerate(labels) if v == value])
            y_sub = y[index]
            positives = int(y_sub.sum())
            row = {
                "stratum": value,
                "breasts": len(index),
                "positives": positives,
                "prevalence": round(float(y_sub.mean()), 3),
                "assessable": bool(
                    positives >= MIN_POSITIVES and len(index) - positives >= MIN_POSITIVES
                ),
            }
            for branch, vector in vectors.items():
                row[branch] = {
                    metric: (None if np.isnan(v) else round(v, 4))
                    for metric, v in scores(y_sub, vector[index]).items()
                }
            if row["mean"]["pr_auc"] is not None and row["text"]["pr_auc"] is not None:
                row["gain_pr_auc"] = round(row["mean"]["pr_auc"] - row["text"]["pr_auc"], 4)
            rows.append(row)
        out[name] = rows
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--image-metrics", type=Path, default=Path("artifacts/image_baseline_metrics_768.json")
    )
    parser.add_argument("--resamples", type=int, default=DEFAULT_RESAMPLES)
    args = parser.parse_args()

    built = cohort_module.build(label_track="both", collections=("dense",))
    print(built.summary().splitlines()[0])
    breast_ids = [record.breast_id for record in built.records]
    y = np.asarray(built.targets)

    text = text_baseline.evaluate(built, "tfidf+logreg", scrub=True, include_biopsy=True)
    _, image_oof = fusion.load_image_out_of_fold(args.image_metrics, backbone="resnet50")
    text_vector = repeat_averaged(text.out_of_fold, breast_ids)
    image_vector = repeat_averaged(image_oof, breast_ids)
    vectors = {
        "text": text_vector,
        "image": image_vector,
        "mean": (text_vector + image_vector) / 2.0,
    }

    folds, _ = fusion.evaluate(built, text.out_of_fold, image_oof)
    fold_means = {
        row.combiner: float(np.nanmean(row.folds["pr_auc"]))
        for row in folds
        if row.combiner in ("text_only", "image_only", "mean")
    }

    result = bootstrap(y, vectors, built.groups, resamples=args.resamples)

    print(
        f"\n=== {result['usable']} usable patient-level resamples of "
        f"{len(built.patients)} patients, {result['degenerate_draws']} degenerate ==="
    )
    print(
        f"  prevalence {result['prevalence']['cohort']:.3f} in the cohort, "
        f"{result['prevalence']['resample_lo']:.3f} to "
        f"{result['prevalence']['resample_hi']:.3f} across resamples"
    )
    print(f"\n  {'branch':8s} {'ROC-AUC [95% CI]':28s} {'PR-AUC [95% CI]':28s} fold-mean PR")
    naming = {"text": "text_only", "image": "image_only", "mean": "mean"}
    for name in ("text", "image", "mean"):
        roc = result["branches"][name]["roc_auc"]
        pr = result["branches"][name]["pr_auc"]
        print(
            f"  {name:8s} {roc['point']:.3f} [{roc['lo']:.3f}, {roc['hi']:.3f}]        "
            f"{pr['point']:.3f} [{pr['lo']:.3f}, {pr['hi']:.3f}]        "
            f"{fold_means[naming[name]]:.3f}"
        )
    print(
        "\n  The fold-mean column is the headline estimator and is NOT what the interval covers;\n"
        "  the interval is on the pooled repeat-averaged vector. Two estimators, two numbers."
    )

    print("\n=== the research question: fusion minus text, paired within each resample ===")
    for metric in ("roc_auc", "pr_auc"):
        row = result["gain_over_text"][metric]
        print(
            f"  {metric:8s} {row['point']:+.4f} [{row['lo']:+.4f}, {row['hi']:+.4f}]  "
            f"{'excludes zero' if row['excludes_zero'] else 'INCLUDES ZERO'}"
        )

    strata = subgroups(built, y, vectors)
    print("\n=== subgroups, fusion PR-AUC, with the counts that bound how far to read them ===")
    for name, rows in strata.items():
        print(f"  {name}")
        for row in rows:
            mark = "" if row["assessable"] else "   (too few of one class to read)"
            pr = row["mean"]["pr_auc"]
            gain = row.get("gain_pr_auc")
            print(
                f"    {row['stratum']:14s} n={row['breasts']:3d}  pos={row['positives']:2d}  "
                f"prev={row['prevalence']:.3f}  PR={'n/a' if pr is None else f'{pr:.3f}'}  "
                f"gain={'n/a' if gain is None else f'{gain:+.3f}'}{mark}"
            )

    target = paths.artifact_dir() / "intervals_metrics.json"
    target.write_text(
        json.dumps(
            {
                "cohort": {
                    "breasts": len(built),
                    "patients": len(built.patients),
                    "prevalence": built.prevalence,
                },
                "protocol": {
                    "resampling_unit": "patient, with replacement",
                    "seed": SEED,
                    "estimator": (
                        "repeat-averaged out-of-fold vector, one score per breast; this is NOT "
                        "the 25-fold mean that the report quotes as the headline"
                    ),
                    "interval": "percentile, 2.5th to 97.5th",
                    "image_source": str(args.image_metrics),
                },
                "fold_mean_pr_auc_for_comparison": {k: round(v, 4) for k, v in fold_means.items()},
                "bootstrap": result,
                "subgroups": strata,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nwrote {target}")


if __name__ == "__main__":
    main()
