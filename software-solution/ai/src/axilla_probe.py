"""Crop to the axilla at native resolution, and see whether the branch wanted the pixels there.

The one input change this project's own measurements argue for. Three results point at it:

* The saliency work found the branch putting more attention in the upper-left corner than the
  tissue distribution explains, +0.138 on 99 of 114 MLO images, and found that where it looks is
  unrelated to where the tumour is. Whatever it reads, it reads it high and near the chest wall.
* Resolution is the one thing that has ever improved this branch: 768px beat 384px by +0.055.
* The clinical question is about **nodes**, which sit in the axillary tail, and a node is a
  5 to 15mm structure that a whole-breast downsample to 768px renders in a handful of pixels.

Put together: the pipeline spends most of its 768 x 768 on breast tissue, and the nodes get
whatever is left. Cropping to the axillary corner *before* the downsample and then spending the
whole 768 on it keeps roughly nine times the pixel density where the evidence is supposed to be.

**Why the 1536px failure does not already refute this.** That experiment fed the whole breast at a
higher resolution: the same field of view, more pixels, and it lost 0.073. This changes the field
of view instead, cropping before the downsample so that the same 768px input covers roughly a
ninth of the area. Magnification therefore rises with the crop rather than staying fixed, which is
the point and also the confound: an arm that wins has won on field of view and magnification
together, and the two cannot be separated here. If the branch is reading nodes, a crop onto them
should help; if the whole-breast arm is reading something diffuse about the parenchyma, it should
hurt.

**The crop is only defined for MLO.** After :func:`src.images.standardise_laterality` the chest
wall is the left edge and, in an MLO view, the top of the frame is superior, so the axilla is the
upper-left corner. A CC view is a cranio-caudal projection in which the axilla essentially does
not appear and the vertical axis is medial to lateral, so cropping its "upper-left" would cut out
a region that is not the axilla and is not anything else either. CC and tangential images
therefore pass through whole in every arm. Both arms then hold exactly the same images and the
same breasts, the folds are identical, and the only difference between them is what the MLO
pixels show.

**Four arms, one of them a control that matters.** ``whole`` is the pipeline as it runs today and
exists to be reproduced: it should return the documented 0.670, and if it does not, nothing else
in the table is readable. ``axilla_third`` takes the upper-left third in each dimension, the same
region the saliency measurement used, and ``axilla_half`` the upper-left half, since a third may
simply be too tight to contain the nodes. ``breast_complement`` takes what ``axilla_third`` throws
away. The control is the point: if the axillary crop beats the whole image, its complement should
not, and if both beat it the gain is about cropping rather than about the axilla.

Three comparisons against ``whole``, so a Bonferroni threshold is 0.017.

Each variant is a separate cache built from the published PNGs, under ``data/processed_axilla``,
so the adopted 1024px cache and every committed run stay untouched.

    python -m src.axilla_probe              # the four arms
    python -m src.axilla_probe --fusion     # and against the text branch
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from src import cohort as cohort_module
from src import feature_probe, fusion, paths, pooling_probe, text_baseline
from src import images as images_module
from src.pooling_probe import _paired

CACHE_SIZE, INPUT_SIZE, BATCH = 1024, 768, 8

#: ``(row span, column span)`` as fractions of the standardised, tissue-cropped image, with the
#: chest wall on the left edge and, for MLO, superior at the top. ``None`` means no crop.
REGIONS: dict[str, tuple[tuple[float, float], tuple[float, float]] | None] = {
    "whole": None,
    "axilla_third": ((0.0, 1 / 3), (0.0, 1 / 3)),
    "axilla_half": ((0.0, 0.5), (0.0, 0.5)),
    "breast_complement": ((1 / 3, 1.0), (1 / 3, 1.0)),
}

ARMS = tuple(REGIONS)

#: The crop is meaningful in this view and in no other; see the module docstring.
CROPPED_VIEW = "MLO"


def _p(value: float) -> str:
    """A p-value never prints as 0.0000: that claims a precision the test cannot deliver."""
    return "p < 0.0001" if value < 0.0001 else f"p = {value:.4f}"


def view_of(basename: str) -> str:
    """``MLO``, ``CC`` or ``TAN`` from a published basename."""
    parts = basename.split("_")
    return parts[4] if len(parts) > 4 else ""


def preprocess_region(
    path: Path,
    region: tuple[tuple[float, float], tuple[float, float]] | None,
    size: int = CACHE_SIZE,
) -> np.ndarray:
    """:func:`src.images.preprocess` with a crop inserted before the final resize.

    The order is what makes this worth anything. Windowing, the tissue bounding box and the
    laterality flip all happen at full published resolution, so the crop is taken from a
    3328 x 4096 image rather than from a 1024px cache, and the downsample that follows starts
    from real pixels. Cropping the cache instead would upsample and measure nothing, which is the
    failure :class:`src.images.BreastImageDataset` guards against at the other end of the pipeline.
    """
    array = images_module.window(images_module.load_grayscale(path))
    top, left, bottom, right = images_module.tissue_bbox(array)
    array = array[top:bottom, left:right]
    array = images_module.standardise_laterality(
        array, side=images_module.side_from_basename(path.stem)
    )
    if region is not None and view_of(path.stem) == CROPPED_VIEW:
        (row_from, row_to), (column_from, column_to) = region
        height, width = array.shape
        array = array[
            int(height * row_from) : max(int(height * row_to), int(height * row_from) + 1),
            int(width * column_from) : max(int(width * column_to), int(width * column_from) + 1),
        ]
    as_image = Image.fromarray((array * 255).astype(np.uint8), mode="L")
    return np.asarray(as_image.resize((size, size), Image.LANCZOS))


def select_cache(root: Path, arm: str) -> None:
    """Point the whole pipeline at this arm's cache.

    Two things have to happen together, and missing either one is a silent failure rather than an
    error. ``paths`` reads ``MIRPR_CACHE_DIR`` on every call, so setting it redirects both the
    build and the read; and :func:`src.images.cached_basenames` memoises on ``(size, filter)``
    alone, so without clearing it every arm after the first would read the first arm's file list.
    """
    os.environ["MIRPR_CACHE_DIR"] = str(root / arm)
    images_module.cached_basenames.cache_clear()


def build_variant(names: list[str], arm: str) -> dict:
    """Preprocess every image into the currently selected cache, skipping what is already there.

    The target comes from :func:`src.images.cache_path` rather than being assembled here. An
    earlier version of this function built the path by hand and dropped the ``rdbmc`` level that
    :func:`src.images.cache_root` adds, so the files were written somewhere nothing would read
    them and the arm came back with no images at all.
    """
    tally = {"written": 0, "skipped": 0}
    for name in names:
        target = images_module.cache_path(name, CACHE_SIZE)
        if target.exists():
            tally["skipped"] += 1
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        array = preprocess_region(images_module.png_dir() / f"{name}.png", REGIONS[arm])
        Image.fromarray(array, mode="L").save(target, optimize=True)
        tally["written"] += 1
    return tally


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fusion", action="store_true", help="combine each arm with text")
    parser.add_argument("--cache-root", default=str(paths.data_dir() / "processed_axilla"))
    args = parser.parse_args()

    built = cohort_module.build(label_track="both", collections=("dense",))
    codes = {record.breast_id.split("-", 1)[1] for record in built.records}
    names = sorted(
        path.stem
        for path in images_module.png_dir().glob("*_MAM.png")
        if "_".join(path.stem.split("_")[:4]) in codes
    )
    views = {name: view_of(name) for name in names}
    cropped = sum(1 for view in views.values() if view == CROPPED_VIEW)
    print(built.summary().splitlines()[0])
    print(
        f"{len(names)} cohort images: {cropped} {CROPPED_VIEW} that the crop applies to, "
        f"{len(names) - cropped} others passed through whole"
    )

    root = Path(args.cache_root)
    payload: dict = {
        "cohort": {"breasts": len(built), "images": len(names), "cropped": cropped},
        "regions": {arm: REGIONS[arm] for arm in ARMS},
        "arms": {},
    }
    per_fold: dict[str, list[float]] = {}
    out_of_fold: dict[str, dict] = {}

    print("\n=== the frozen probe on each arm, same folds ===")
    for arm in ARMS:
        select_cache(root, arm)
        print(f"  {arm:18} cache {build_variant(names, arm)}", end="  ")
        items = images_module.items_for(built.records, size=CACHE_SIZE)
        if not items:
            raise RuntimeError(f"{arm}: nothing cached under {images_module.cache_root()}")
        features, _ = pooling_probe.extract(
            items, size=INPUT_SIZE, cache_size=CACHE_SIZE, batch_size=BATCH
        )
        breast_ids, matrix, targets, groups = pooling_probe.to_breast(
            items, features["avg"], built.records
        )
        result = feature_probe.evaluate(matrix, targets, groups)
        per_fold[arm] = result["pr_auc"]
        out_of_fold[arm] = pooling_probe.probe_out_of_fold(breast_ids, matrix, targets, groups)
        payload["arms"][arm] = {"roc_auc": result["roc_auc"], "pr_auc": result["pr_auc"]}
        print(
            f"ROC {np.mean(result['roc_auc']):.3f} +/- {np.std(result['roc_auc']):.3f}   "
            f"PR {np.mean(result['pr_auc']):.3f} +/- {np.std(result['pr_auc']):.3f}"
        )

    print("\n=== paired against the whole image, same folds ===")
    for arm in ARMS[1:]:
        delta, better, compared, pvalue = _paired(per_fold["whole"], per_fold[arm])
        payload["arms"][arm]["vs_whole"] = {
            "delta": delta, "better": better, "compared": compared, "p": pvalue
        }
        print(f"  {arm:18} {delta:+.4f} PR-AUC   better on {better}/{compared}  {_p(pvalue)}")

    if args.fusion:
        text = text_baseline.evaluate(built, "tfidf+logreg", scrub=True)
        print("\n=== fused with text, paired against text + the whole image ===")
        baseline = None
        for arm in ARMS:
            pair, _ = fusion.evaluate(built, text.out_of_fold, out_of_fold[arm])
            folds = {r.combiner: r for r in pair}["mean"].folds["pr_auc"]
            payload["arms"][arm]["fused_with_text_pr_auc"] = folds
            if baseline is None:
                baseline = folds
                print(f"  text + {arm:18} PR {np.nanmean(folds):.3f}   (the baseline)")
                continue
            delta, better, compared, pvalue = _paired(baseline, folds)
            print(
                f"  text + {arm:18} PR {np.nanmean(folds):.3f}   {delta:+.4f}   "
                f"better on {better}/{compared}  {_p(pvalue)}"
            )

    out = paths.artifact_dir() / "axilla_metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
