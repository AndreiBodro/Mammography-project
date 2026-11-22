"""Late fusion of the text and image branches -- the project's actual research question.

Text alone reaches ROC-AUC 0.801 on the 114 dense-collection breasts; the image branch is expected
to score lower. Neither number is the interesting one. The question this module answers is whether
the images carry signal that the reports do **not**, by asking whether combining them beats text
alone on the same folds.

**Why this can be done without re-running either branch.** Both branches record
``{repeat: {breast_id: probability}}`` out-of-fold predictions -- :attr:`Result.out_of_fold` in
:mod:`src.text_baseline` and :mod:`src.image_baseline`, identical field for field -- and both define
their folds by calling :func:`src.splits.repeated_folds` on the same cohort with the same seed. The
partitions therefore coincide exactly, so the two prediction sets are aligned by construction rather
than by a join this module has to get right. :func:`_check_alignment` verifies that claim instead of
trusting it.

**Four combiners, in increasing order of how much they can fool us.**

``mean``
    The average of the two probabilities. Fits nothing, so it cannot overfit; its weakness is that
    it assumes the two branches are calibrated alike, which they are not.
``rank_mean``
    The average of within-fold ranks. Scale-free, so it is the fair version of ``mean`` when one
    branch is systematically over-confident. Its output is a rank, not a probability, so only the
    threshold-free metrics mean anything -- the rest are reported as ``nan``.
``stack_lr``
    Logistic regression on the two probabilities, **fitted inside each fold** on the training
    breasts only. Two features and an intercept against ~91 training rows is about the least
    expressive meta-learner that can still learn to down-weight a branch.
``stack_lr_calibrated``
    The same, after a per-fold rank transform of each input. Separates "fusion helps" from "fusion
    helps once the scales are fixed", which are different findings.

    **This one is transductive, and that is a real caveat rather than a detail.** Ranking the test
    split uses that split's own distribution, so a given breast's score depends on which other
    breasts happen to share its fold. No labels leak, and the metrics are honest as a measure of
    *ranking quality within a batch*, but a clinic scoring one patient at a time could not reproduce
    it. ``rank_mean`` shares the same property. Treat both as diagnostics of whether scale
    mismatch is what limits ``mean``, and quote ``stack_lr`` -- which transforms nothing -- as the
    deployable number.

**The residual optimism, stated plainly.** For fold *k*, the meta-learner trains on the out-of-fold
predictions of the training breasts. Each of those was produced by a base model that never saw that
breast -- but it may have been produced by a base model trained on breasts that are in fold *k*'s
*test* split. So the meta-features for the training rows are not strictly independent of the test
split. This is the standard stacking compromise and the alternative is nested cross-validation the
cohort is far too small to support. It is why ``mean`` and ``rank_mean``, which fit nothing at all,
are reported alongside and why a fusion gain that appears only under ``stack_lr`` should be treated
as unproven rather than as a result.

At n=114 with 43 positives, a difference of a few points is well inside the split-to-split spread,
so :func:`report` prints the paired per-fold delta against text alone and its Wilcoxon statistic,
not just two means that happen to differ.

**Three properties this module was checked against**, because a fusion bug shows up as a plausible
number rather than a crash:

1. *The folds really are the branches' folds.* Fusing the text branch's predictions and comparing
   this module's ``text_only`` per-fold ROC-AUC against the text branch's own gives a maximum
   absolute difference of **0.0** over 10 folds. The partitions are recomputed here, so this is the
   check that they were recomputed identically.
2. *Fusing a branch with itself is the identity.* ``mean(text, text)`` reproduces ``text_only``
   exactly, which is what would break first on an indexing or scaling slip.
3. *A useless branch produces no gain.* Against the undertrained smoke run, whose image branch
   scores 0.466 -- below chance -- ``mean`` and ``rank_mean`` are correctly dragged down and the
   stacked combiners recover to roughly text alone, better on 2 of 5 folds at p~1.0. The module does
   not manufacture a gain out of noise.
"""

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, wilcoxon
from sklearn.linear_model import LogisticRegression

from src import cohort as cohort_module
from src import paths, splits, text_baseline
from src.text_baseline import METRICS, _score

#: Combiners that emit a rank rather than a probability, so a 0.5 threshold is meaningless for them.
RANK_SCALE = frozenset({"rank_mean"})

#: Metrics that need no threshold. The only ones comparable across every combiner.
THRESHOLD_FREE = ("roc_auc", "pr_auc")

COMBINERS = ("text_only", "image_only", "mean", "rank_mean", "stack_lr", "stack_lr_calibrated")


@dataclass
class FusionResult:
    """Fold-wise metrics for one combiner, on the same folds as the two branches."""

    combiner: str
    folds: dict[str, list[float]] = field(default_factory=dict)

    def mean(self, metric: str) -> float:
        values = [v for v in self.folds.get(metric, []) if not np.isnan(v)]
        return float(np.mean(values)) if values else float("nan")

    def std(self, metric: str) -> float:
        values = [v for v in self.folds.get(metric, []) if not np.isnan(v)]
        return float(np.std(values)) if values else float("nan")

    def line(self) -> str:
        cells = "  ".join(f"{self.mean(m):.3f}+/-{self.std(m):.3f}" for m in METRICS)
        return f"  {self.combiner:22} {cells}"


def load_image_out_of_fold(
    metrics_path: Path, backbone: str | None = None
) -> tuple[str, dict[int, dict[str, float]]]:
    """The image branch's out-of-fold predictions, read from its metrics JSON.

    ``image_baseline.py`` writes one entry per backbone. With ``backbone`` unset this picks the one
    with the best mean PR-AUC -- PR-AUC rather than ROC-AUC because that is the metric this project
    leads with, and choosing on the fused metric would be circular.
    """
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    entries = payload["results"] if isinstance(payload, dict) and "results" in payload else payload
    if isinstance(entries, dict):
        entries = list(entries.values())

    candidates = [e for e in entries if e.get("out_of_fold")]
    if not candidates:
        raise ValueError(
            f"{metrics_path} holds no out-of-fold predictions. Re-run image_baseline.py -- it "
            "records them for exactly this purpose."
        )
    if backbone is not None:
        candidates = [e for e in candidates if e.get("backbone") == backbone]
        if not candidates:
            raise ValueError(f"no entry for backbone {backbone!r} in {metrics_path}")

    def pr_auc(entry: dict) -> float:
        """Mean PR-AUC from either artifact shape.

        Older runs stored only the aggregates under ``metrics``; newer ones also store the per-fold
        lists under ``folds``. Prefer the fold list when present, since it is the raw material.
        """
        folds = (entry.get("folds") or {}).get("pr_auc")
        if folds:
            return float(np.mean(folds))
        aggregate = (entry.get("metrics") or {}).get("pr_auc")
        if isinstance(aggregate, dict) and "mean" in aggregate:
            return float(aggregate["mean"])
        return float("nan")

    best = max(candidates, key=pr_auc)
    # JSON object keys are strings; the repeat index is an int everywhere else.
    out_of_fold = {int(repeat): dict(values) for repeat, values in best["out_of_fold"].items()}
    return best.get("backbone", "unknown"), out_of_fold


def _image_settings(metrics_path: Path) -> dict:
    """The image run's own CLI settings, as recorded by ``image_baseline.py``.

    Returns an empty dict for an artifact written before those were stored, so a missing block
    means "unknown", never "default".
    """
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    settings = payload.get("settings") if isinstance(payload, dict) else None
    if not isinstance(settings, dict):
        return {}
    keep = ("backbone", "input_size", "batch_size", "epochs", "trainable_blocks", "learning_rate")
    return {k: settings[k] for k in keep if k in settings}


def _check_alignment(
    breast_ids: list[str],
    text_oof: dict[int, dict[str, float]],
    image_oof: dict[int, dict[str, float]],
) -> list[int]:
    """Assert the two branches really were evaluated on the same breasts and repeats.

    Fusion is meaningless if the partitions differ, and a mismatch would show up as a plausible
    number rather than an error, so this refuses rather than warns.
    """
    shared = sorted(set(text_oof) & set(image_oof))
    if not shared:
        raise ValueError(
            f"no repeats in common: text has {sorted(text_oof)}, image has {sorted(image_oof)}. "
            "Both branches must be run with the same --repeats."
        )

    known = set(breast_ids)
    for repeat in shared:
        for name, table in (("text", text_oof[repeat]), ("image", image_oof[repeat])):
            unknown = set(table) - known
            if unknown:
                raise ValueError(
                    f"{name} branch, repeat {repeat}: {len(unknown)} breast id(s) not in this "
                    f"cohort, e.g. {sorted(unknown)[:3]}. The two runs used different cohorts."
                )
        missing = known - set(text_oof[repeat])
        if missing:
            raise ValueError(
                f"text branch, repeat {repeat}: {len(missing)} cohort breast(s) never predicted. "
                "Every breast should be in exactly one test fold per repeat."
            )
    return shared


def evaluate(
    cohort: cohort_module.Cohort,
    text_oof: dict[int, dict[str, float]],
    image_oof: dict[int, dict[str, float]],
    n_splits: int = splits.DEFAULT_SPLITS,
    seed: int = splits.SEED,
) -> tuple[list[FusionResult], str]:
    """Score every combiner on the folds both branches used.

    Returns the results plus a note on image coverage: a breast with no usable mammogram has no
    image prediction, and such breasts are **kept** with the image branch falling back to the
    training-split prevalence. Dropping them would quietly change the cohort between the text and
    fused rows and make the comparison invalid.
    """
    breast_ids = [record.breast_id for record in cohort.records]
    targets = np.asarray(cohort.targets)
    groups = cohort.groups
    repeats = _check_alignment(breast_ids, text_oof, image_oof)

    results = {
        name: FusionResult(combiner=name, folds={m: [] for m in METRICS}) for name in COMBINERS
    }
    missing_total = 0

    for repeat in repeats:
        text_row = np.array([text_oof[repeat][b] for b in breast_ids], dtype=float)
        image_row = np.array(
            [image_oof[repeat].get(b, np.nan) for b in breast_ids], dtype=float
        )
        missing_total += int(np.isnan(image_row).sum())

        for fold in splits.folds(
            targets.tolist(), groups, n_splits=n_splits, seed=seed + repeat, repeat=repeat
        ):
            train, test = list(fold.train), list(fold.test)
            # Fill a missing image prediction with the training split's prevalence: uninformative,
            # and computed without looking at the test fold.
            fill = float(targets[train].mean())
            image = np.where(np.isnan(image_row), fill, image_row)

            y_test = targets[test]
            if len(set(y_test.tolist())) < 2:
                continue  # a single-class fold makes every metric here undefined

            scored = {
                "text_only": text_row[test],
                "image_only": image[test],
                "mean": (text_row[test] + image[test]) / 2.0,
                "rank_mean": (
                    rankdata(text_row[test]) + rankdata(image[test])
                ) / (2.0 * len(test)),
            }

            raw_train = np.column_stack([text_row[train], image[train]])
            raw_test = np.column_stack([text_row[test], image[test]])
            scored["stack_lr"] = _stack(raw_train, targets[train], raw_test, seed)

            # Rank-transform each feature within its own split, so the meta-learner sees two
            # comparably scaled inputs. Transductive by construction -- see the docstring: the test
            # ranks depend on the other test rows, which is why stack_lr is the headline and this is
            # the diagnostic beside it.
            cal_train = np.column_stack(
                [rankdata(text_row[train]) / len(train), rankdata(image[train]) / len(train)]
            )
            cal_test = np.column_stack(
                [rankdata(text_row[test]) / len(test), rankdata(image[test]) / len(test)]
            )
            scored["stack_lr_calibrated"] = _stack(cal_train, targets[train], cal_test, seed)

            for name, probabilities in scored.items():
                values = _score(y_test, probabilities)
                for metric in METRICS:
                    meaningless = name in RANK_SCALE and metric not in THRESHOLD_FREE
                    results[name].folds[metric].append(
                        float("nan") if meaningless else values[metric]
                    )

    note = (
        f"image coverage: every cohort breast had a prediction in all {len(repeats)} repeat(s)"
        if missing_total == 0
        else (
            f"image coverage: {missing_total} breast-repeat slot(s) had no image prediction and "
            "were filled with the training-split prevalence (see evaluate() docstring)"
        )
    )
    return [results[name] for name in COMBINERS], note


def _stack(
    train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray, seed: int
) -> np.ndarray:
    """Fit the two-feature meta-learner on one fold's training rows and score its test rows."""
    meta = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=seed)
    meta.fit(train_x, train_y)
    return meta.predict_proba(test_x)[:, 1]


def paired_delta(results: list[FusionResult], metric: str = "pr_auc") -> str:
    """Per-fold differences against text alone, with a paired signed-rank test.

    A difference in means is not evidence at this cohort size -- the fold-to-fold spread is larger
    than any plausible fusion gain -- so the comparison that matters is per-fold and paired. The
    Wilcoxon p-value is **approximate**: folds within a repeat partition one cohort and repeats
    reuse the same breasts, so the 25 differences are not independent draws. Read it as a rough
    guide to whether a gain is consistent, never as a significance claim for the report.
    """
    table = {r.combiner: r.folds.get(metric, []) for r in results}
    reference = np.asarray(table.get("text_only", []), dtype=float)
    lines = [f"paired per-fold delta vs text_only, {metric} (n={len(reference)} folds):"]
    for name in COMBINERS:
        if name == "text_only":
            continue
        other = np.asarray(table.get(name, []), dtype=float)
        if other.size != reference.size or other.size == 0:
            continue
        keep = ~(np.isnan(other) | np.isnan(reference))
        delta = other[keep] - reference[keep]
        if delta.size == 0:
            continue
        wins = int((delta > 0).sum())
        try:
            p = float(wilcoxon(delta).pvalue) if np.any(delta != 0) else 1.0
        except ValueError:
            p = float("nan")
        lines.append(
            f"  {name:22} mean {delta.mean():+.3f}  median {np.median(delta):+.3f}  "
            f"better on {wins}/{delta.size} folds  p~{p:.3f}"
        )
    return "\n".join(lines)


def report(
    cohort: cohort_module.Cohort, results: list[FusionResult], backbone: str, note: str
) -> str:
    """The fusion table, the paired comparison, and what the combination of the two means."""
    header = "  " + " " * 22 + "  ".join(f"{m:<15}" for m in METRICS)
    lines = [
        "late fusion of text and image branches",
        (
            f"  cohort {len(cohort)} breasts / {len(cohort.patients)} patients, "
            f"prevalence {cohort.prevalence:.1%}"
        ),
        f"  image branch: {backbone}",
        f"  {note}",
        "",
        header,
        *(r.line() for r in results),
        "",
        "  rank_mean emits a rank, not a probability, so its threshold metrics are nan by design.",
        "",
        paired_delta(results, "pr_auc"),
        "",
        paired_delta(results, "roc_auc"),
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--image-metrics",
        type=Path,
        default=None,
        help="image_baseline_metrics.json (default: the artifact dir's copy)",
    )
    parser.add_argument(
        "--backbone", default=None, help="which backbone to fuse (default: best PR-AUC)"
    )
    parser.add_argument("--text-model", default="tfidf+logreg")
    parser.add_argument("--collections", default="dense", help="comma-separated")
    parser.add_argument("--repeats", type=int, default=splits.DEFAULT_REPEATS)
    parser.add_argument("--splits", type=int, default=splits.DEFAULT_SPLITS)
    parser.add_argument("--no-scrub", action="store_true", help="disable nodal-sentence scrubbing")
    args = parser.parse_args()

    artifacts = paths.artifact_dir()
    metrics_path = args.image_metrics or artifacts / "image_baseline_metrics.json"
    if not metrics_path.exists():
        raise SystemExit(
            f"no image metrics at {metrics_path}. Run image_baseline.py first, or pass "
            "--image-metrics."
        )

    collections = tuple(c.strip() for c in args.collections.split(",") if c.strip())
    cohort = cohort_module.build(collections=collections)

    backbone, image_oof = load_image_out_of_fold(metrics_path, args.backbone)
    text = text_baseline.evaluate(
        cohort,
        args.text_model,
        scrub=not args.no_scrub,
        n_splits=args.splits,
        repeats=args.repeats,
    )

    results, note = evaluate(
        cohort, text.out_of_fold, image_oof, n_splits=args.splits, seed=splits.SEED
    )
    print(report(cohort, results, backbone, note))

    artifacts.mkdir(parents=True, exist_ok=True)
    target = artifacts / "fusion_metrics.json"
    target.write_text(
        json.dumps(
            {
                "cohort": {
                    "breasts": len(cohort),
                    "patients": len(cohort.patients),
                    "prevalence": cohort.prevalence,
                    "collections": list(collections),
                },
                "text_model": args.text_model,
                "image_backbone": backbone,
                # Which image run this was fused with. Without it the artifact cannot be told
                # apart from one built on a different resolution or epoch count -- the 384px and
                # 768px runs differ by +0.055 PR-AUC, so the distinction is not cosmetic.
                "image_source": {
                    "path": str(metrics_path),
                    "settings": _image_settings(metrics_path),
                },
                "note": note,
                "results": [{"combiner": r.combiner, "folds": r.folds} for r in results],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nwrote {target}")


if __name__ == "__main__":
    main()
