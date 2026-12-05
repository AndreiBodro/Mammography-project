"""Does a second view help? The tomosynthesis previews, screened against the 2D branch.

The stage-5 queue put tomosynthesis first on the strength of one number: 86 of the 114 cohort
breasts have exactly one 2D view, and 79 of those have a tomosynthesis acquisition in a second
projection. Every limitation this project has written about the image branch, from the axilla
being out of frame to mean-pooling over views being a near no-op, traces back to that.

:mod:`src.fetch_tomo` explains what the files turned out to contain: the reconstruction slices are
locked in a Hologic private block, and what can be read is a **425 x 266** preview. This module
asks the only question that remains answerable. A second projection at one eighth the linear
resolution is still a second projection. Is it worth anything?

**Four arms on identical folds.** ``mam`` is the 2D branch as the project runs it, ``tr`` is the
previews alone, ``both`` mean-pools each breast over its 2D and preview views together, and
``fill`` adds a preview only where the breast has fewer than two 2D views, which is the queue's
claim as it was actually written. Every arm is restricted to the breasts present in all three, so the folds are literally the same folds
and the paired test is valid. The estimator is the frozen probe at C = 0.01, which is this
project's cheap screen, chosen here because it is deterministic and minutes rather than 45.

**Read a gain here as a reason to run the trained confirmation, not as a result.** That rule was
bought with the bicubic arm, where the probe moved +0.0105 at p = 0.0088 and the trained branch
then moved -0.002 at p = 0.94.

**The honest expectation, written before the run.** A 425 x 266 preview, cropped to tissue and
upsampled to a 768px input, carries less real detail than the 384px arm that scored 0.055 below
768px. So ``tr`` should be the weakest arm. ``both`` is the interesting one: if a second view
matters for its own sake, a blurry one should still add something to a breast that has none.

A separate cache is built so that the adopted 1024px cache, and therefore every committed run,
is untouched. Nothing here changes the adopted pipeline.

    python -m src.tomo_probe                 # build the cache, run the three arms
    python -m src.tomo_probe --fusion        # and against the text branch
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from src import cohort as cohort_module
from src import (
    feature_probe,
    fetch_images,
    fusion,
    paths,
    pooling_probe,
    splits,
    text_baseline,
)
from src import images as images_module
from src.pooling_probe import _paired

#: Suffix of a published basename, which is also what distinguishes the arms.
MAMMOGRAPHY = "_MAM"
RECONSTRUCTION = "_TR"

CACHE_SIZE, INPUT_SIZE, BATCH = 1024, 768, 8


def _p(value: float) -> str:
    """A p-value never prints as 0.0000: that claims a precision the test cannot deliver."""
    return "p < 0.0001" if value < 0.0001 else f"p = {value:.4f}"


def default_cache_dir() -> Path:
    """A cache of its own, so the committed 1024px cache keeps reproducing the adopted runs."""
    return paths.data_dir() / "processed_tomo"


def published_for(records: list, suffix: str) -> list[str]:
    """Basenames on disk, of one acquisition kind, belonging to a cohort breast."""
    codes = {record.breast_id.split("-", 1)[1] for record in records}
    return [
        path.stem
        for path in sorted(fetch_images.png_dir().glob(f"*{suffix}.png"))
        if "_".join(path.stem.split("_")[:4]) in codes
    ]


def views_per_breast(items: list) -> dict[str, int]:
    """How many images each breast contributes to an arm."""
    counts: dict[str, int] = {}
    for item in items:
        counts[item.record.breast_id] = counts.get(item.record.breast_id, 0) + 1
    return counts


def describe_views(counts: dict[str, int]) -> str:
    """The view-count distribution, which is the thing this experiment is trying to change."""
    histogram: dict[int, int] = {}
    for value in counts.values():
        histogram[value] = histogram.get(value, 0) + 1
    parts = [f"{breasts} breasts with {views}" for views, breasts in sorted(histogram.items())]
    return f"{len(counts)} breasts, " + ", ".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fusion", action="store_true", help="combine each arm with text")
    parser.add_argument("--cache-dir", default=str(default_cache_dir()))
    parser.add_argument("--overwrite", action="store_true", help="rebuild the cache")
    args = parser.parse_args()

    # paths resolves the environment on every call, so setting this before the first cache call
    # redirects every read and write below into a cache of this experiment's own.
    os.environ["MIRPR_CACHE_DIR"] = args.cache_dir

    built = cohort_module.build(label_track="both", collections=("dense",))
    print(built.summary().splitlines()[0])

    mammograms = published_for(built.records, MAMMOGRAPHY)
    previews = published_for(built.records, RECONSTRUCTION)
    print(f"\n{len(mammograms)} 2D mammograms and {len(previews)} previews on disk for the cohort")

    print(f"building the cache under {args.cache_dir}")
    tally = images_module.build_cache(
        sorted(set(mammograms) | set(previews)), size=CACHE_SIZE, overwrite=args.overwrite
    )
    print(f"  {tally}")

    items = images_module.items_for(built.records, size=CACHE_SIZE)
    mammogram_items = [item for item in items if item.basename.endswith(MAMMOGRAPHY)]
    two_dimensional = views_per_breast(mammogram_items)

    # ``fill`` is the hypothesis as it was actually stated. ``both`` hands a blurry duplicate even
    # to the 28 breasts that already have two sharp views, where it can only dilute the mean pool,
    # so a loss there would not be evidence against "a breast with one view needs a second".
    arms = {
        "mam": mammogram_items,
        "tr": [item for item in items if item.basename.endswith(RECONSTRUCTION)],
        "both": items,
        "fill": [
            item
            for item in items
            if item.basename.endswith(MAMMOGRAPHY)
            or two_dimensional.get(item.record.breast_id, 0) < 2
        ],
    }

    # Identical folds across arms means identical breasts across arms.
    shared = set.intersection(*(set(views_per_breast(arm)) for arm in arms.values()))
    dropped = {item.record.breast_id for item in items} - shared
    print(f"\n{len(shared)} breasts carry every arm; {len(dropped)} dropped: {sorted(dropped)}")
    for name, arm_items in arms.items():
        arms[name] = [item for item in arm_items if item.record.breast_id in shared]
        print(f"  {name:5} {describe_views(views_per_breast(arms[name]))}")

    payload: dict = {
        "cohort": {"breasts": len(shared), "dropped": sorted(dropped)},
        "preview_pixels": "425x266",
        "input_size": INPUT_SIZE,
        "arms": {},
    }
    per_fold: dict[str, list[float]] = {}
    out_of_fold: dict[str, dict] = {}

    print("\n=== the frozen probe on each arm, same folds ===")
    for name, arm_items in arms.items():
        features, grid = pooling_probe.extract(
            arm_items, size=INPUT_SIZE, cache_size=CACHE_SIZE, batch_size=BATCH
        )
        breast_ids, matrix, targets, groups = pooling_probe.to_breast(
            arm_items, features["avg"], built.records
        )
        result = feature_probe.evaluate(matrix, targets, groups)
        per_fold[name] = result["pr_auc"]
        out_of_fold[name] = pooling_probe.probe_out_of_fold(breast_ids, matrix, targets, groups)
        payload["arms"][name] = {
            "images": len(arm_items),
            "feature_grid": list(grid),
            "roc_auc": result["roc_auc"],
            "pr_auc": result["pr_auc"],
        }
        print(
            f"  {name:5} {len(arm_items):3} images   "
            f"ROC {np.mean(result['roc_auc']):.3f} +/- {np.std(result['roc_auc']):.3f}   "
            f"PR {np.mean(result['pr_auc']):.3f} +/- {np.std(result['pr_auc']):.3f}"
        )

    print("\n=== paired against the 2D branch, same folds ===")
    for name in ("tr", "both", "fill"):
        delta, better, compared, pvalue = _paired(per_fold["mam"], per_fold[name])
        print(
            f"  {name:5} vs mam   {delta:+.4f} PR-AUC   "
            f"better on {better}/{compared}  {_p(pvalue)}"
        )
        payload["arms"][name]["vs_mam"] = {
            "delta": delta,
            "better": better,
            "compared": compared,
            "p": pvalue,
        }

    if args.fusion:
        text = text_baseline.evaluate(built, "tfidf+logreg", scrub=True)
        print("\n=== fused with text, paired against text + the 2D branch ===")
        baseline = None
        for name in ("mam", "tr", "both", "fill"):
            pair, _ = fusion.evaluate(built, text.out_of_fold, out_of_fold[name])
            folds = {r.combiner: r for r in pair}["mean"].folds["pr_auc"]
            payload["arms"][name]["fused_with_text_pr_auc"] = folds
            if baseline is None:
                baseline = folds
                print(f"  text + {name:5} PR {np.nanmean(folds):.3f}   (the comparison baseline)")
                continue
            delta, better, compared, pvalue = _paired(baseline, folds)
            print(
                f"  text + {name:5} PR {np.nanmean(folds):.3f}   {delta:+.4f} vs text + mam   "
                f"better on {better}/{compared}  {_p(pvalue)}"
            )

    target = paths.artifact_dir() / "tomo_metrics.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nwrote {target}")
    print(f"  folds: {splits.DEFAULT_REPEATS} repeats x {splits.DEFAULT_SPLITS} splits")


if __name__ == "__main__":
    main()
