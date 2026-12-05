"""Ask whether the number the application shows is a probability.

Every figure this project quotes is a ranking metric. ROC-AUC and PR-AUC depend only on the order
of the scores, so both are blind to the question an application has to answer: when the model says
0.45, do roughly 45% of such breasts have adenopathy? That question was never measured here, and
two things now depend on it. ``src.export_model`` writes a **threshold** into the deployment
bundle, and ``src.predict`` returns a **probability** that an interface will put in front of a
clinician. A threshold on a mis-scaled score is arbitrary, and a mis-scaled probability misinforms.

**Why the fused score is the thing to fix, rather than a branch.** :mod:`src.probe_calibration`
calibrated the *image branch* and found it helps the fusion (PR-AUC 0.763 to 0.789), but averaging
two calibrated probabilities does not produce a calibrated one: the mean of two independent
estimates is systematically shrunk toward the middle. The number the application displays is the
fused one, so that is where a calibrator belongs.

**The property that makes this safe, and it is the reason to prefer it.** Platt scaling of the
final score is a strictly monotone map, so it cannot reorder the breasts, so **ROC-AUC and PR-AUC
are unchanged by construction**. The headline 0.768 cannot move, and the only thing recalibration
can change is calibration itself. :func:`check_monotone` asserts that rather than trusting it. The
same is not true of branch-level calibration, which does reorder the fused scores, which is exactly
why ``probe_calibration``'s +0.021 needed a significance test and lost it at p = 0.35.

**The rule, fixed before the run.** Adopt output recalibration for the deployed bundle if, paired
over the same 25 folds, the **Brier score** improves at p < 0.05, the pooled calibration slope
moves toward 1 and the expected calibration error falls. Reject otherwise and record it as another
refusal. The quoted headline stays 0.768 either way, because this comparison is not about ranking.

**Where the calibrator may be fitted, and the shortcut this measures.** Two arms do the same job
and only one is cheap:

``-> platt``
    The calibrator is fitted on the **training breasts' own out-of-fold fused scores**. Those are
    already computed, so this costs nothing and is what a deployment can actually do. It carries
    the residual optimism :func:`src.fusion.evaluate` documents for ``stack_lr``: a training row's
    out-of-fold score came from a model that never saw that row, but may have seen rows in this
    fold's test split. No label leaks; the independence is imperfect.
``-> platt (nested)``
    The calibrator is fitted on a second, **patient-grouped cross-validation inside the training
    split**, refitting both branches, so no model behind the calibrator's training data ever saw a
    test breast. Strictly honest and affordable only with the frozen probe as the image branch,
    because the trained head would need 125 further training runs.

The second exists to audit the first. If the cheap arm's calibration gain is much larger than the
nested arm's, the shortcut is inflating it and only the nested number may be quoted.

**Five arms.** ``head`` is the adopted pipeline and the reference. ``probe`` swaps in the frozen
probe, which is the control for that swap rather than a candidate. ``probe[platt]`` is
``probe_calibration``'s branch-level fix, reported here on the calibration metrics it was never
scored on.

    python -m src.calibration                  # all five arms, writes artifacts/calibration_metrics.json
    python -m src.calibration --bins 5         # coarser reliability bins
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

from src import cohort as cohort_module
from src import fusion, paths, probe_calibration, splits, text_baseline
from src.text_baseline import METRICS, _score

#: Equal-count reliability bins. Ten over 114 breasts leaves about 11 per bin; equal-*width* bins
#: leave several empty, which makes an unweighted average of their gaps meaningless.
DEFAULT_BINS = 10

ARMS = ("head", "head +cal", "probe", "probe +cal", "probe +cal nested", "probe[cal]")

#: Which arm each recalibrated arm must leave bit-identical on the ranking metrics.
MONOTONE_PAIRS = {
    "head +cal": "head",
    "probe +cal": "probe",
    "probe +cal nested": "probe",
}

#: The arm the deployment currently ships, and the primary candidate to replace it.
REFERENCE, CANDIDATE = "head", "head +cal"


def fit_platt(probabilities, y) -> tuple[float, float]:
    """The deployable form of the adopted calibrator: two numbers instead of a fitted object.

    ``calibrated = expit(slope * logit(p) + intercept)``, which :mod:`src.predict` can apply with
    nothing but numpy, so the bundle gains no new file and no new dependency.

    **The settings here must match :func:`src.probe_calibration.fit_calibrator`**, which is what
    the cross-validated measurement used: scikit-learn's default L2 at ``C = 1.0``, not the
    unpenalised fit of :func:`calibration_fit`. The two serve opposite purposes. A calibrator is a
    model and benefits from shrinkage on 114 points; a calibration *slope* is a measurement and
    shrinkage would bias it toward zero. :func:`src.export_model.main` asserts the agreement
    rather than trusting this comment.
    """
    clipped = np.clip(
        np.asarray(probabilities, float), probe_calibration.EPS, 1 - probe_calibration.EPS
    )
    model = LogisticRegression().fit(logit(clipped).reshape(-1, 1), np.asarray(y, int))
    return float(model.coef_[0][0]), float(model.intercept_[0])


def apply_platt(probabilities, slope: float, intercept: float) -> np.ndarray:
    """Apply :func:`fit_platt`'s coefficients. Strictly monotone, so it cannot reorder breasts."""
    clipped = np.clip(
        np.asarray(probabilities, float), probe_calibration.EPS, 1 - probe_calibration.EPS
    )
    return expit(slope * logit(clipped) + intercept)


def cached_features(cohort, workers: int = 2, refresh: bool = False):
    """The frozen feature matrix, saved under the image cache so a re-run skips the GPU pass.

    Lives in :func:`src.paths.cache_dir`, never in ``artifacts/``: these are 2048 floats per
    patient image and so are derived from patient data, which this project keeps out of git. The
    file records the breast identifiers it was built from and is recomputed rather than trusted if
    they no longer match, because a silently stale feature matrix would look like a result.
    """
    expected = [record.breast_id for record in cohort.records]
    target = (
        paths.cache_dir()
        / "features"
        / f"resnet50-{probe_calibration.SIZE}-{probe_calibration.CACHE}.npz"
    )
    if target.exists() and not refresh:
        stored = np.load(target, allow_pickle=True)
        if list(stored["breast_ids"]) == expected:
            print(f"  reusing cached features from {target}")
            return (
                list(stored["breast_ids"]),
                stored["matrix"],
                stored["targets"],
                list(stored["groups"]),
            )
        print(f"  cached features at {target} do not match this cohort, recomputing")
    breast_ids, matrix, targets, groups = probe_calibration.features(cohort, workers=workers)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        target, breast_ids=np.array(breast_ids), matrix=matrix, targets=targets,
        groups=np.array(groups),
    )
    return breast_ids, matrix, targets, groups


def brier(y: np.ndarray, p: np.ndarray) -> float:
    """Mean squared error of a probability. Proper, needs no binning, stable on 23 breasts."""
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = DEFAULT_BINS) -> float:
    """Count-weighted mean gap between predicted and observed rate, over equal-count bins."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    order = np.argsort(p, kind="stable")
    total = 0.0
    for chunk in np.array_split(order, bins):
        if chunk.size:
            total += chunk.size / p.size * abs(p[chunk].mean() - y[chunk].mean())
    return float(total)


def calibration_fit(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Cox calibration: slope and intercept of the outcome regressed on the logit of the score.

    Slope 1 with intercept 0 is perfect. A slope below 1 means the scores are spread too widely
    for the signal they carry, which is what averaging two branches is expected to do in reverse:
    the mean of two probabilities is too narrow, so the slope comes out above 1.

    The regression is **unpenalised**. scikit-learn's default L2 would shrink the coefficient
    toward zero, and that coefficient is the quantity being measured.
    """
    clipped = np.clip(np.asarray(p, float), probe_calibration.EPS, 1 - probe_calibration.EPS)
    model = LogisticRegression(penalty=None, max_iter=5000).fit(
        logit(clipped).reshape(-1, 1), np.asarray(y, int)
    )
    return float(model.coef_[0][0]), float(model.intercept_[0])


def reliability(y: np.ndarray, p: np.ndarray, bins: int = DEFAULT_BINS) -> list[dict]:
    """Equal-count reliability bins, for the figure and for reading the miscalibration's shape."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    order = np.argsort(p, kind="stable")
    rows = []
    for chunk in np.array_split(order, bins):
        if chunk.size:
            rows.append(
                {
                    "n": int(chunk.size),
                    "predicted": round(float(p[chunk].mean()), 4),
                    "observed": round(float(y[chunk].mean()), 4),
                }
            )
    return rows


def inner_fused(
    documents: np.ndarray,
    matrix: np.ndarray,
    targets: np.ndarray,
    groups: list[str],
    index: np.ndarray,
    seed: int = splits.SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Out-of-fold *fused* scores inside one training split, grouped on the patient.

    Both branches are refitted, so nothing behind these scores has seen a test breast. This is the
    calibrator's honest training data and the only reason the nested arm is affordable is that the
    image branch here is a frozen-feature probe rather than a trained head.
    """
    y = targets[index]
    text_held = np.full(len(index), np.nan)
    image_held = np.full(len(index), np.nan)
    splitter = StratifiedGroupKFold(
        n_splits=probe_calibration.INNER_SPLITS, shuffle=True, random_state=seed
    )
    for train, validate in splitter.split(
        np.zeros(len(index)), y, groups=[groups[i] for i in index]
    ):
        pipeline = text_baseline._models(seed)["tfidf+logreg"]
        pipeline.fit(documents[index[train]].tolist(), y[train])
        text_held[validate] = pipeline.predict_proba(documents[index[validate]].tolist())[:, 1]
        probe = probe_calibration.probe().fit(matrix[index[train]], y[train])
        image_held[validate] = probe.predict_proba(matrix[index[validate]])[:, 1]
    return (text_held + image_held) / 2.0, y


def evaluate(
    cohort,
    documents: np.ndarray,
    matrix: np.ndarray,
    breast_ids: list[str],
    text_oof: dict,
    image_oof: dict[str, dict],
) -> tuple[dict, dict, str]:
    """Score every arm on one shared set of folds.

    Folds are rebuilt exactly as :func:`src.fusion.evaluate` builds them, per repeat with
    ``SEED + repeat``, so these numbers and the committed fusion numbers cannot drift apart.
    Returns per-fold metrics, per-arm out-of-fold score dictionaries, and a coverage note.
    """
    targets = np.asarray(cohort.targets)
    groups = cohort.groups
    folds = {arm: {metric: [] for metric in (*METRICS, "brier")} for arm in ARMS}
    oof = {arm: {} for arm in ARMS}
    missing = 0

    for repeat in sorted(text_oof):
        text_row = np.array([text_oof[repeat][b] for b in breast_ids], dtype=float)
        rows = {}
        for name, source in image_oof.items():
            row = np.array([source[repeat].get(b, np.nan) for b in breast_ids], dtype=float)
            missing += int(np.isnan(row).sum()) if name == "head" else 0
            rows[name] = row
        for arm in ARMS:
            oof[arm][repeat] = {}

        for fold in splits.folds(
            targets.tolist(), groups, n_splits=splits.DEFAULT_SPLITS, seed=splits.SEED + repeat,
            repeat=repeat,
        ):
            train, test = np.array(list(fold.train)), np.array(list(fold.test))
            y_test = targets[test]
            if len(set(y_test.tolist())) < 2:
                continue  # a single-class fold makes every metric here undefined
            # Fill a missing image prediction with the training split's prevalence, as
            # fusion.evaluate does: uninformative, and computed without looking at the test fold.
            fill = float(targets[train].mean())
            filled = {n: np.where(np.isnan(r), fill, r) for n, r in rows.items()}

            fused = {
                "head": (text_row + filled["head"]) / 2.0,
                "probe": (text_row + filled["probe"]) / 2.0,
                "probe[cal]": (text_row + filled["probe_platt"]) / 2.0,
            }
            scored = {
                "head": fused["head"][test],
                "probe": fused["probe"][test],
                "probe[cal]": fused["probe[cal]"][test],
            }

            # The cheap fit, on both base scores: the calibrator sees the training breasts' own
            # out-of-fold fused scores. Applied to head and probe alike so that the audit below
            # varies only the fitting method and not the score being calibrated.
            for base in ("head", "probe"):
                calibrate = probe_calibration.fit_calibrator(
                    fused[base][train], targets[train], "sigmoid"
                )
                scored[f"{base} +cal"] = calibrate(fused[base][test])

            # The nested fit, on the probe base: both branches refitted inside the training split.
            held, y_inner = inner_fused(documents, matrix, targets, groups, train)
            usable = ~np.isnan(held)
            nested = probe_calibration.fit_calibrator(held[usable], y_inner[usable], "sigmoid")
            scored["probe +cal nested"] = nested(fused["probe"][test])

            for arm, probabilities in scored.items():
                values = _score(y_test, probabilities)
                for metric in METRICS:
                    folds[arm][metric].append(values[metric])
                folds[arm]["brier"].append(brier(y_test, probabilities))
                oof[arm][repeat].update(
                    {breast_ids[i]: float(p) for i, p in zip(test, probabilities, strict=True)}
                )

    note = (
        "image coverage: every cohort breast had a prediction in every repeat"
        if missing == 0
        else f"image coverage: {missing} breast-repeat slot(s) filled with the training prevalence"
    )
    return folds, oof, note


def pooled(oof: dict, cohort, breast_ids: list[str], bins: int) -> dict:
    """Per-repeat calibration over all 114 breasts at once, plus the repeat-averaged vector.

    Binning 23 test breasts into 10 bins is noise, so the binned measures are computed per repeat,
    where every breast is predicted exactly once. Five repeats give five values: enough for a mean
    and a range, not enough for a significance test, and they are not quoted as one.
    """
    targets = np.asarray(cohort.targets)
    per_repeat = []
    for repeat in sorted(oof):
        vector = np.array([oof[repeat][b] for b in breast_ids], dtype=float)
        slope, intercept = calibration_fit(targets, vector)
        per_repeat.append(
            {
                "ece": round(expected_calibration_error(targets, vector, bins), 4),
                "brier": round(brier(targets, vector), 4),
                "slope": round(slope, 3),
                "intercept": round(intercept, 3),
                "mean_predicted": round(float(vector.mean()), 4),
            }
        )
    averaged = np.array(
        [float(np.mean([oof[r][b] for r in sorted(oof)])) for b in breast_ids], dtype=float
    )
    slope, intercept = calibration_fit(targets, averaged)
    return {
        "per_repeat": per_repeat,
        "ece_mean": round(float(np.mean([r["ece"] for r in per_repeat])), 4),
        "slope_mean": round(float(np.mean([r["slope"] for r in per_repeat])), 3),
        "repeat_averaged": {
            "ece": round(expected_calibration_error(targets, averaged, bins), 4),
            "brier": round(brier(targets, averaged), 4),
            "slope": round(slope, 3),
            "intercept": round(intercept, 3),
            "mean_predicted": round(float(averaged.mean()), 4),
            "observed": round(float(targets.mean()), 4),
            "reliability": reliability(targets, averaged, bins),
        },
    }


def paired(reference: list[float], candidate: list[float]) -> dict:
    """Paired comparison over the shared folds. Lower is better, so the delta is candidate minus
    reference and a negative delta is an improvement."""
    a, b = np.asarray(reference, float), np.asarray(candidate, float)
    usable = ~(np.isnan(a) | np.isnan(b))
    a, b = a[usable], b[usable]
    difference = b - a
    identical = bool(np.allclose(a, b))
    return {
        "delta": round(float(difference.mean()), 5),
        "better_on": int((difference < 0).sum()),
        "folds": int(usable.sum()),
        "p": 1.0 if identical else round(float(wilcoxon(a, b).pvalue), 5),
    }


def check_monotone(folds: dict) -> list[str]:
    """A monotone recalibration cannot reorder breasts, so it cannot change a ranking metric."""
    lines = []
    for candidate, reference in MONOTONE_PAIRS.items():
        for metric in ("roc_auc", "pr_auc"):
            a = np.asarray(folds[reference][metric], float)
            b = np.asarray(folds[candidate][metric], float)
            gap = float(np.nanmax(np.abs(a - b)))
            verdict = "identical" if gap < 1e-12 else f"DIFFERS by {gap:.2e}"
            lines.append(f"  {candidate:16s} vs {reference:6s} {metric:8s} {verdict}")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--image-metrics",
        type=Path,
        default=Path("artifacts/image_baseline_metrics_768.json"),
        help="the adopted trained head's out-of-fold predictions",
    )
    parser.add_argument("--bins", type=int, default=DEFAULT_BINS)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--refresh-features", action="store_true", help="recompute the cached feature matrix"
    )
    args = parser.parse_args()

    built = cohort_module.build(label_track="both", collections=("dense",))
    print(built.summary().splitlines()[0])

    # include_biopsy is a no-op on this cohort: all 114 documents are byte-identical either way,
    # which is why the probe experiments (False) and the committed fusion run (True) agree.
    documents = np.asarray(
        text_baseline.build_features(built.records, include_biopsy=True, scrub=True), dtype=object
    )
    text = text_baseline.evaluate(built, "tfidf+logreg", scrub=True, include_biopsy=True)
    _, head = fusion.load_image_out_of_fold(args.image_metrics, backbone="resnet50")

    print("frozen features at the adopted resolution")
    breast_ids, matrix, targets, groups = cached_features(
        built, workers=args.workers, refresh=args.refresh_features
    )
    print(f"  probe matrix {matrix.shape}, positives {int(targets.sum())}/{len(targets)}")

    image_oof = {
        "head": head,
        "probe": probe_calibration.out_of_fold(breast_ids, matrix, targets, groups, method="none"),
        "probe_platt": probe_calibration.out_of_fold(
            breast_ids, matrix, targets, groups, method="sigmoid"
        ),
    }

    print("scoring every arm on the shared folds")
    folds, oof, note = evaluate(
        built, documents, matrix, breast_ids, text.out_of_fold, image_oof
    )
    print(f"  {note}")

    print("\n=== per-fold means over 25 folds ===")
    print(f"  {'arm':16s} {'brier':>7s} {'PR':>7s} {'ROC':>7s} {'acc':>7s} {'recall':>7s}")
    for arm in ARMS:
        f = folds[arm]
        print(
            f"  {arm:16s} {np.mean(f['brier']):7.4f} {np.nanmean(f['pr_auc']):7.4f} "
            f"{np.nanmean(f['roc_auc']):7.4f} {np.mean(f['accuracy']):7.4f} "
            f"{np.mean(f['recall']):7.4f}"
        )

    print("\n=== monotonicity check ===")
    monotone = check_monotone(folds)
    print("\n".join(monotone))

    pooled_rows = {arm: pooled(oof[arm], built, breast_ids, args.bins) for arm in ARMS}
    print("\n=== calibration, pooled over all breasts within each repeat ===")
    print(f"  {'arm':16s} {'ECE':>7s} {'slope':>7s} {'intercept':>10s} {'mean p':>8s}")
    for arm in ARMS:
        row = pooled_rows[arm]["repeat_averaged"]
        print(
            f"  {arm:16s} {row['ece']:7.4f} {row['slope']:7.3f} {row['intercept']:10.3f} "
            f"{row['mean_predicted']:8.4f}"
        )
    print(f"  observed prevalence {built.prevalence:.4f}")

    print(f"\n=== paired against '{REFERENCE}', lower is better, negative delta is better ===")
    comparisons = {}
    for arm in ARMS:
        if arm == REFERENCE:
            continue
        comparisons[arm] = {
            metric: paired(folds[REFERENCE][metric], folds[arm][metric])
            for metric in ("brier", "pr_auc", "accuracy", "f1")
        }
        row = comparisons[arm]["brier"]
        print(
            f"  {arm:16s} brier {row['delta']:+.5f}  better on {row['better_on']}/{row['folds']}"
            f"  p={row['p']:.4f}"
        )

    # Both rows calibrate the same probe-based score, so the only difference is where the
    # calibrator's training data came from. That is what makes this an audit of the shortcut.
    audit = {
        "cheap": paired(folds["probe"]["brier"], folds["probe +cal"]["brier"]),
        "nested": paired(folds["probe"]["brier"], folds["probe +cal nested"]["brier"]),
    }
    audit["cheap_vs_nested"] = paired(
        folds["probe +cal nested"]["brier"], folds["probe +cal"]["brier"]
    )
    print("\n=== the shortcut audit, both on the probe base score ===")
    for name in ("cheap", "nested", "cheap_vs_nested"):
        row = audit[name]
        print(
            f"  {name:16s} brier {row['delta']:+.5f}  better on {row['better_on']}/{row['folds']}"
            f"  p={row['p']:.4f}"
        )

    artifacts = paths.artifact_dir()
    artifacts.mkdir(parents=True, exist_ok=True)
    target = artifacts / "calibration_metrics.json"
    target.write_text(
        json.dumps(
            {
                "cohort": {
                    "breasts": len(built),
                    "patients": len(built.patients),
                    "prevalence": built.prevalence,
                },
                "protocol": {
                    "folds": f"{splits.DEFAULT_REPEATS} repeats x {splits.DEFAULT_SPLITS} splits",
                    "bins": args.bins,
                    "image_source": str(args.image_metrics),
                    "note": note,
                    "decision_rule": (
                        "adopt output recalibration if the Brier score improves at p < 0.05 "
                        "paired over the 25 folds, the calibration slope moves toward 1 and the "
                        "ECE falls; the quoted PR-AUC headline is unaffected by construction"
                    ),
                },
                "arms": {
                    arm: {"folds": folds[arm], "pooled": pooled_rows[arm]} for arm in ARMS
                },
                "paired_against_reference": comparisons,
                "shortcut_audit": audit,
                "monotonicity_check": monotone,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nwrote {target}")


if __name__ == "__main__":
    main()
