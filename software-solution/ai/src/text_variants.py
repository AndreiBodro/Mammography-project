"""Try the one axis the 288-configuration search never touched: the analyser.

:mod:`src.text_tuning` searched ``sublinear_tf``, ``min_df``, ``max_df``, the word n-gram range,
the stop-word list and ``C`` over 288 combinations and found nothing: nested cross-validation came
out 0.008 *below* the hand-chosen baseline. Every one of those configurations tokenised the same
way, on whitespace into words. This module varies the tokenisation instead.

**Why character n-grams are the obvious untried thing here.** These reports are Romanian, written
by several radiologists, with inconsistent diacritics and heavy inflection. ``ganglioni``,
``ganglionar``, ``ganglionara`` and ``limfoganglionar`` are four word types sharing a stem that a
word-level vectoriser treats as unrelated; ``adenopatie`` and ``adenopatii`` likewise. The pipeline
already folds diacritics with ``strip_accents``, which handles the spelling variation but not the
morphology. Character n-grams of 3 to 5 inside word boundaries are the textbook answer, and they
cost minutes on CPU.

**Four arms, fixed before the run, and no search inside them.** The adopted word-level vectoriser;
``char_wb`` at 3 to 5; ``char_wb`` at 2 to 6, which is the same idea with a wider window; and the
union of words and characters, which is what a practitioner would reach for if either alone helped.
Four arms rather than a grid because ``text_tuning`` measured what a grid costs on this cohort:
**selection optimism of +0.023 PR-AUC**, which is larger than any effect being looked for. Three
comparisons against the baseline are corrected by Holm.

**The rule, fixed before the run.** Adopt a variant only if it beats the adopted text branch on
PR-AUC paired over the same 25 folds at a Holm-corrected p < 0.05 **and** the fused pipeline
improves too. A text branch that improves alone but not in fusion is of no use to this project,
whose headline is the fused number.

Note that ``stop_words`` is silently inert for a character analyser in scikit-learn, so the
character arms drop the Romanian stop-word list by construction rather than by choice. That is a
confound between analyser and stop words which no arm here separates, and it is recorded rather
than resolved: if a character arm had won, separating the two would have been the next run.

    python -m src.text_variants          # four arms, text alone and fused, ~2 minutes CPU
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from src import cohort as cohort_module
from src import fusion, paths, splits, text_baseline
from src.text_baseline import METRICS, SEED, _score

#: Settings shared with the adopted branch, so only the analyser differs between arms.
SHARED = {"sublinear_tf": True, "min_df": 2, "max_df": 0.9, "strip_accents": "unicode"}

BASELINE = "word 1-2 (adopted)"


def _classifier(seed: int = SEED) -> LogisticRegression:
    return LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=seed)


def variants(seed: int = SEED) -> dict[str, Pipeline]:
    """The four arms. The baseline here must be the adopted branch, term for term."""
    word = TfidfVectorizer(
        ngram_range=(1, 2), stop_words=text_baseline.STOP_WORDS, **SHARED
    )
    char_35 = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), **SHARED)
    char_26 = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 6), **SHARED)
    union = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), stop_words=text_baseline.STOP_WORDS, **SHARED)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), **SHARED)),
        ]
    )
    return {
        BASELINE: Pipeline([("tfidf", word), ("clf", _classifier(seed))]),
        "char_wb 3-5": Pipeline([("tfidf", char_35), ("clf", _classifier(seed))]),
        "char_wb 2-6": Pipeline([("tfidf", char_26), ("clf", _classifier(seed))]),
        "word + char_wb 3-5": Pipeline([("tfidf", union), ("clf", _classifier(seed))]),
    }


def run_variant(
    pipeline: Pipeline, documents: np.ndarray, targets: np.ndarray, groups: list[str],
    breast_ids: list[str],
) -> tuple[dict[str, list[float]], dict[int, dict[str, float]], int]:
    """One arm over the same repeated patient-grouped folds every other module uses."""
    folds = {metric: [] for metric in METRICS}
    out_of_fold: dict[int, dict[str, float]] = {}
    features = 0
    for fold in splits.repeated_folds(
        targets.tolist(), groups, n_splits=splits.DEFAULT_SPLITS,
        repeats=splits.DEFAULT_REPEATS, seed=SEED,
    ):
        train, test = list(fold.train), list(fold.test)
        pipeline.fit(documents[train].tolist(), targets[train])
        probabilities = pipeline.predict_proba(documents[test].tolist())[:, 1]
        for metric, value in _score(targets[test], probabilities).items():
            folds[metric].append(value)
        out_of_fold.setdefault(fold.repeat, {}).update(
            {breast_ids[i]: float(p) for i, p in zip(test, probabilities, strict=True)}
        )
        step = pipeline.named_steps["tfidf"]
        features = max(
            features,
            sum(len(v.vocabulary_) for _, v in step.transformer_list)
            if isinstance(step, FeatureUnion)
            else len(step.vocabulary_),
        )
    return folds, out_of_fold, features


def paired(baseline: list[float], candidate: list[float]) -> dict:
    """Candidate minus baseline over the shared folds. Positive is better here."""
    a, b = np.asarray(baseline, float), np.asarray(candidate, float)
    usable = ~(np.isnan(a) | np.isnan(b))
    a, b = a[usable], b[usable]
    difference = b - a
    return {
        "delta": round(float(difference.mean()), 5),
        "better_on": int((difference > 0).sum()),
        "folds": int(usable.sum()),
        "p": round(float(wilcoxon(a, b).pvalue), 5) if np.any(difference) else 1.0,
    }


def holm(p_values: dict[str, float], alpha: float = 0.05) -> dict[str, dict]:
    """Holm-Bonferroni over the comparisons actually made, so three arms are not three chances."""
    ordered = sorted(p_values.items(), key=lambda item: item[1])
    total = len(ordered)
    out, still_rejecting = {}, True
    for rank, (name, p) in enumerate(ordered):
        threshold = alpha / (total - rank)
        rejected = still_rejecting and p <= threshold
        still_rejecting = rejected
        out[name] = {
            "p": p, "holm_threshold": round(threshold, 5), "significant": bool(rejected)
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--image-metrics", type=Path, default=Path("artifacts/image_baseline_metrics_768.json"),
        help="the adopted image branch, for the fused comparison",
    )
    args = parser.parse_args()

    built = cohort_module.build(label_track="both", collections=("dense",))
    print(built.summary().splitlines()[0])
    documents = np.asarray(
        text_baseline.build_features(built.records, include_biopsy=True, scrub=True), dtype=object
    )
    targets = np.asarray(built.targets)
    breast_ids = [record.breast_id for record in built.records]
    lengths = [len(d.split()) for d in documents]
    print(f"  {len(documents)} documents, median {int(np.median(lengths))} words")

    _, image_oof = fusion.load_image_out_of_fold(args.image_metrics, backbone="resnet50")

    rows, fused_rows, oof = {}, {}, {}
    for name, pipeline in variants().items():
        folds, out_of_fold, features = run_variant(
            pipeline, documents, targets, built.groups, breast_ids
        )
        rows[name] = {"folds": folds, "features": features}
        oof[name] = out_of_fold
        results, _note = fusion.evaluate(built, out_of_fold, image_oof)
        fused_rows[name] = {r.combiner: r for r in results}["mean"].folds
        print(
            f"  {name:22s} text PR {np.mean(folds['pr_auc']):.4f}  "
            f"fused PR {np.nanmean(fused_rows[name]['pr_auc']):.4f}  "
            f"{features} features"
        )

    print(f"\n=== paired against '{BASELINE}', positive delta is better ===")
    comparisons = {}
    for name in rows:
        if name == BASELINE:
            continue
        comparisons[name] = {
            "text": paired(rows[BASELINE]["folds"]["pr_auc"], rows[name]["folds"]["pr_auc"]),
            "fused": paired(fused_rows[BASELINE]["pr_auc"], fused_rows[name]["pr_auc"]),
        }
        for where in ("text", "fused"):
            row = comparisons[name][where]
            print(
                f"  {name:22s} {where:6s} {row['delta']:+.4f}  "
                f"better on {row['better_on']}/{row['folds']}  p={row['p']:.4f}"
            )

    corrected = holm({name: c["text"]["p"] for name, c in comparisons.items()})
    print("\n=== Holm correction over the three text comparisons ===")
    for name, row in corrected.items():
        print(
            f"  {name:22s} p={row['p']:.4f}  threshold {row['holm_threshold']:.4f}  "
            f"{'SIGNIFICANT' if row['significant'] else 'not significant'}"
        )

    adopted = [
        name for name, row in corrected.items()
        if row["significant"]
        and comparisons[name]["text"]["delta"] > 0
        and comparisons[name]["fused"]["delta"] > 0
    ]
    print(
        "\nverdict: "
        + (
            f"adopt {adopted}"
            if adopted
            else "no variant meets the rule; the adopted word-level analyser stands"
        )
    )

    target = paths.artifact_dir() / "text_variants_metrics.json"
    target.write_text(
        json.dumps(
            {
                "cohort": {"breasts": len(built), "prevalence": built.prevalence},
                "protocol": {
                    "folds": f"{splits.DEFAULT_REPEATS} repeats x {splits.DEFAULT_SPLITS} splits",
                    "baseline": BASELINE,
                    "image_source": str(args.image_metrics),
                    "decision_rule": (
                        "adopt only if PR-AUC beats the adopted text branch at Holm-corrected "
                        "p < 0.05 paired over the 25 folds AND the fused pipeline improves"
                    ),
                    "known_confound": (
                        "stop_words is inert for a character analyser, so the character arms also "
                        "drop the Romanian stop-word list; no arm separates the two"
                    ),
                },
                "arms": {
                    name: {
                        "features": rows[name]["features"],
                        "text_folds": rows[name]["folds"],
                        "fused_folds": fused_rows[name],
                    }
                    for name in rows
                },
                "paired_against_baseline": comparisons,
                "holm": corrected,
                "adopted": adopted,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nwrote {target}")


if __name__ == "__main__":
    main()
