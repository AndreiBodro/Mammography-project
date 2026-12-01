"""Does the resampling filter matter, and does its noise reach the classifier?

Raised in the stage-4 presentation: try **bicubic** instead of the adopted LANCZOS, for the noise
level. The pipeline resamples twice, so there are two filters and the suggestion applies to both:

1. the original ~3300x4100 PNG down to the 1024px cache (PIL, currently ``LANCZOS``), and
2. the cache down to the 768px model input (torchvision on a PIL image, currently ``BILINEAR``).

**Why a filter can change a result at all.** Going from 4100px to 1024px discards three quarters of
the linear resolution, and the filter decides what happens to the detail that cannot be represented.
A windowed-sinc kernel like LANCZOS keeps the most high-frequency contrast and pays for it with
*ringing*: a bright overshoot and a dark undershoot flanking every strong edge, which in a mammogram
means the skin line and the pectoral border. The Grad-CAM overlays in :mod:`src.gradcam` show
exactly those artefacts, and a linear head on ImageNet features has no reason to ignore a bright rim
that tracks the breast boundary. Bicubic has smaller negative lobes, bilinear has none, and a plain
box (area) average cannot overshoot at all, which makes it the natural reference rather than a
candidate.

**Two measurements, deliberately separate.**

*Image statistics, no model involved.* :func:`noise_report` reports two numbers per arm, and
**they measure different artefacts and do not agree**, which is the useful part:

* *ringing*, the fraction of pixels falling outside the local range of the box-averaged image of
  the same size. This one is unambiguous: an area average is bounded by what it averages, so it
  scores exactly 0 by construction, and anything above that is overshoot the filter invented.
  Measured: LANCZOS 3.78%, bicubic 1.90%, bilinear 0.16%, box 0.00%. Bicubic halves LANCZOS's
  ringing, which is the presentation's suggestion vindicated at the pixel level.
* *Immerkaer sigma*, the scaled mean absolute response to a 3x3 Laplacian. This is the usual noise
  estimator, but on a **downsampled** image it sums noise, aliasing and genuine fine detail and
  cannot separate them. Box scores the highest sigma (2.72) despite ringing zero, because a flat
  box kernel has poor stopband attenuation and folds high-frequency content back down as aliasing.
  So a low sigma is not automatically a better image: bilinear scores lowest (1.29) by blurring.

Neither number says which filter the classifier prefers, which is why the second measurement
exists. Quoting the sigma alone would have ranked bilinear best and box worst, the reverse of what
the ringing measure says.

*Whether the classifier notices.* The same frozen ResNet-50 probe used everywhere else, one forward
pass per arm, scored on the project's 25 folds and compared to the adopted arm **paired over the
shared folds**. A difference in means decides nothing here: the fold-to-fold sd is around 0.12 and
every effect this project has measured is smaller than that.

The probe rather than the trained head is the screen on purpose. It is minutes instead of 45, it is
deterministic, and it beats the trained head at every resolution already measured, so an arm that
cannot move the probe will not be rescued by training a head on it. Whichever arm wins here earns
the full ``image_baseline`` run; the others do not.

    python -m src.resample_probe --noise-only    # image statistics, CPU, no GPU needed
    python -m src.resample_probe                 # and the probe screen over every built arm
"""

import argparse
import json

import numpy as np
from PIL import Image

from src import cohort as cohort_module
from src import images as images_module
from src import paths
from src.feature_probe import evaluate as probe_evaluate
from src.image_baseline import device
from src.pooling_probe import _paired, extract, to_breast

#: ``(cache filter, input filter)``. The first row is the adopted pipeline and every comparison is
#: made against it. ``box`` is the no-overshoot reference rather than a serious candidate.
ARMS = (
    ("lanczos", "bilinear"),
    ("bicubic", "bilinear"),
    ("box", "bilinear"),
    ("bilinear", "bilinear"),
    ("lanczos", "bicubic"),
    ("bicubic", "bicubic"),
)

#: The adopted image-branch geometry, so the screen measures the filter and nothing else.
SIZE, CACHE, BATCH = 768, 1024, 8

#: 3x3 Laplacian-of-a-cross used by Immerkaer's estimator. Its response to a smooth ramp is zero,
#: so what it measures is noise rather than structure.
LAPLACIAN = np.array([[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]])


def _convolve3(array: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """A valid-mode 3x3 convolution written with slices, to avoid a scipy.ndimage dependency."""
    out = np.zeros((array.shape[0] - 2, array.shape[1] - 2), dtype=np.float64)
    for i in range(3):
        for j in range(3):
            out += kernel[i, j] * array[i : i + out.shape[0], j : j + out.shape[1]]
    return out


def immerkaer_sigma(array: np.ndarray) -> float:
    """Noise standard deviation in grey levels, from the mean absolute Laplacian response.

    Immerkaer (1996). The constant ``sqrt(pi / 2) / 6`` converts the mean absolute response of this
    particular kernel to a Gaussian sigma. It is a *relative* instrument here: what matters is that
    the same estimator is applied to every arm of the same images.

    **Read it with the module docstring's caveat.** On a downsampled image this quantity is noise
    plus aliasing plus surviving detail, and the estimator cannot tell them apart. The box arm
    scores the highest sigma of the four while ringing exactly zero, which is the demonstration
    that it is not a clean "noise level".
    """
    response = np.abs(_convolve3(array.astype(np.float64), LAPLACIAN))
    return float(np.sqrt(np.pi / 2.0) / 6.0 * response.mean())


def _local_range(array: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Elementwise min and max over each 3x3 neighbourhood, valid region only."""
    height, width = array.shape[0] - 2, array.shape[1] - 2
    stack = np.stack(
        [array[i : i + height, j : j + width] for i in range(3) for j in range(3)], axis=0
    )
    return stack.min(axis=0), stack.max(axis=0)


def ringing_fraction(arm: np.ndarray, reference: np.ndarray) -> float:
    """Share of pixels lying outside the local range of the area-averaged image.

    An area average is bounded by the source values it averages, so it cannot ring. A pixel that
    sits above every neighbouring reference pixel, or below every one of them, is overshoot the
    filter invented. Zero for ``box`` by construction, which is the check that the measure is right.
    """
    low, high = _local_range(reference.astype(np.float64))
    centre = arm.astype(np.float64)[1:-1, 1:-1]
    return float(((centre > high) | (centre < low)).mean())


def load_cached(basename: str, resample: str, size: int = CACHE) -> np.ndarray | None:
    path = images_module.cache_path(basename, size, resample)
    if not path.exists():
        return None
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.float32)


def noise_report(basenames: list[str], arms: tuple[str, ...], size: int = CACHE) -> list[dict]:
    """Per-arm noise and ringing over the cached images, with no model involved."""
    rows = []
    for arm in arms:
        sigmas, rings = [], []
        for basename in basenames:
            array = load_cached(basename, arm, size)
            if array is None:
                continue
            sigmas.append(immerkaer_sigma(array))
            reference = load_cached(basename, "box", size)
            if reference is not None:
                rings.append(ringing_fraction(array, reference))
        if not sigmas:
            continue
        rows.append(
            {
                "filter": arm,
                "images": len(sigmas),
                "noise_sigma": float(np.mean(sigmas)),
                "noise_sigma_sd": float(np.std(sigmas)),
                "ringing_fraction": float(np.mean(rings)) if rings else float("nan"),
            }
        )
    return rows


def built_arms() -> tuple[tuple[str, str], ...]:
    """The arms whose cache actually exists on this machine."""
    present = []
    for cache_filter, input_filter in ARMS:
        directory = images_module.cache_root() / images_module.cache_variant(CACHE, cache_filter)
        if directory.is_dir() and any(directory.glob("*.png")):
            present.append((cache_filter, input_filter))
    return tuple(present)


def screen(
    records: list,
    arms: tuple[tuple[str, str], ...],
    backbone: str = "resnet50",
    workers: int = 2,
) -> dict[tuple[str, str], dict]:
    """One forward pass per arm, then the probe over the project's 25 folds."""
    scores: dict[tuple[str, str], dict] = {}
    expected = len(images_module.items_for(records, size=CACHE, resample=ARMS[0][0]))
    for cache_filter, input_filter in arms:
        items = images_module.items_for(records, size=CACHE, resample=cache_filter)
        if not items:
            print(f"  {cache_filter:9} {input_filter:9} no cached images, skipped")
            continue
        # A half-built cache would quietly hand this arm a smaller cohort, and a cohort change is
        # not a filter change: the arm would be incomparable while still printing a plausible
        # number. Refuse it rather than report it.
        if len(items) != expected:
            print(
                f"  {cache_filter:9} {input_filter:9} {len(items)} images against the baseline's "
                f"{expected}: cache incomplete, skipped"
            )
            continue
        pooled, grid = extract(
            items,
            size=SIZE,
            cache_size=CACHE,
            batch_size=BATCH,
            backbone=backbone,
            workers=workers,
            resample=cache_filter,
            input_resample=input_filter,
        )
        _, matrix, targets, groups = to_breast(items, pooled["avg"], records)
        result = probe_evaluate(matrix, targets, groups)
        scores[(cache_filter, input_filter)] = result
        print(
            f"  {cache_filter:9} {input_filter:9} {len(items):4d} images  grid {grid[0]}x{grid[1]}"
            f"  ROC {np.mean(result['roc_auc']):.3f}  PR {np.mean(result['pr_auc']):.3f}"
        )
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", default="resnet50")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--noise-only", action="store_true", help="image statistics only, no GPU needed"
    )
    parser.add_argument(
        "--noise-images",
        type=int,
        default=0,
        help="limit the noise measurement to the first N images (0 = every cached image)",
    )
    args = parser.parse_args()

    built = cohort_module.build(label_track="both", collections=("dense",))
    arms = built_arms()
    if not arms:
        raise SystemExit("no caches built. Run python -m src.images --resample <filter> first.")
    print(f"arms built: {', '.join(f'{c}/{i}' for c, i in arms)}")

    items = images_module.items_for(built.records, size=CACHE)
    basenames = [item.basename for item in items]
    if args.noise_images:
        basenames = basenames[: args.noise_images]

    cache_filters = tuple(dict.fromkeys(c for c, _ in arms))
    print(f"\n=== noise and ringing over {len(basenames)} cohort images, no model ===")
    noise = noise_report(basenames, cache_filters)
    print(f"  {'filter':10} {'noise sigma':>12} {'ringing':>10}")
    for row in noise:
        print(
            f"  {row['filter']:10} {row['noise_sigma']:12.4f} {row['ringing_fraction']:9.3%}"
        )

    payload = {
        "cohort": {"breasts": len(built), "images": len(basenames)},
        "settings": {"input_size": SIZE, "cache_size": CACHE, "backbone": args.backbone},
        "noise": noise,
    }

    if not args.noise_only:
        print(f"\n=== frozen probe at {SIZE}px, one forward pass per arm ({device()}) ===")
        scores = screen(built.records, arms, backbone=args.backbone, workers=args.workers)
        baseline = ARMS[0]
        if baseline in scores:
            print(f"\n=== paired against the adopted {baseline[0]}/{baseline[1]} arm, PR-AUC ===")
            for arm, result in scores.items():
                if arm == baseline:
                    continue
                delta, better, compared, pvalue = _paired(
                    scores[baseline]["pr_auc"], result["pr_auc"]
                )
                print(
                    f"  {arm[0]:9} {arm[1]:9} {delta:+.4f}  better on {better}/{compared}"
                    f"  p = {pvalue:.4f}"
                )
        payload["probe"] = [
            {
                "cache_filter": cache_filter,
                "input_filter": input_filter,
                "roc_auc": result["roc_auc"],
                "pr_auc": result["pr_auc"],
                "folds": result["folds"],
            }
            for (cache_filter, input_filter), result in scores.items()
        ]

    target = paths.artifact_dir() / "resample_probe.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nwrote {target}")


if __name__ == "__main__":
    main()
