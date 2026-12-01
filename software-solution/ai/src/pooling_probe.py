"""Why the image branch gets worse above 768px, and whether a better branch would help.

Two questions, one forward pass each, both reported in ``documentation/report.md`` §5.5 and §5.6.

**Is the 1536px collapse the pooling?** The trained branch loses 0.073 PR-AUC going 768 -> 1536px.
ResNet-50 downsamples by 32, so its final feature map holds 144 / 576 / 2304 positions at
384 / 768 / 1536px and the model only ever sees it average-pooled. The obvious explanation was
dilution: past some size, averaging a locally-concentrated finding over more positions costs more
than the extra detail buys. That predicts **max** pooling, which keeps the strongest response per
channel and so cannot dilute, would not degrade the same way.

It does not. Max pooling is *worse* at 768px and at 1536px, and the 768 -> 1536 loss survives
average, max and concatenated reduction alike, so the degradation is in the representation rather
than in how it is reduced. The hypothesis is recorded here because the negative result is the useful
part: it rules out changing the head and points at the backbone instead.

The comparison is only fair because the spatial map is extracted **once** per resolution and reduced
three ways in the same pass, so every variant sees bit-identical features. Pooling to one row per
breast then mirrors :func:`src.feature_probe.pool_features`, and the folds come from
:func:`src.splits.repeated_folds` with the project seed, so these numbers sit on the same 25
evaluations as every other table in the report.

**Would the better branch help?** ``--fusion`` answers the question the first half raises. The probe
beats the trained head at every resolution, so it asks whether swapping the image branch moves the
fused headline, which is the project's actual result. It does not: ``mean`` cannot rescale a branch
whose probabilities sit on a different scale, so a 0.065 better branch returns nothing through it and
most of its value through ``stack_lr``. Run it before proposing any branch swap.

    python -m src.pooling_probe                  # the pooling table, 384/768/1536px
    python -m src.pooling_probe --fusion         # and the probe-as-branch fusion comparison
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from src import cohort as cohort_module
from src import fusion, splits, text_baseline
from src import images as images_module
from src.feature_probe import DEFAULT_C
from src.feature_probe import evaluate as probe_evaluate
from src.image_baseline import BACKBONES, device

#: ``(input size, cache to read, batch size)``. The batch sizes are forward-only, so they are larger
#: than the training runs could afford at the same resolution.
RESOLUTIONS = ((384, 1024, 16), (768, 1024, 8), (1536, 1536, 4))

#: How a spatial feature map is reduced to one vector per image.
POOLINGS = ("avg", "max", "both")


def trunk(backbone: str = "resnet50") -> torch.nn.Module:
    """The backbone up to its last convolutional block, i.e. before ``avgpool`` and the classifier.

    :mod:`src.feature_probe` replaces the classifier with an identity, which leaves the architecture's
    own global average pooling in place and so cannot see the map this module needs.
    """
    constructor, weights, _ = BACKBONES[backbone]
    return torch.nn.Sequential(*list(constructor(weights=weights).children())[:-2])


def extract(
    items: list[images_module.ImageItem],
    size: int,
    cache_size: int,
    batch_size: int,
    backbone: str = "resnet50",
    workers: int = 2,
    resample: str = images_module.DEFAULT_RESAMPLE,
    input_resample: str = images_module.DEFAULT_INPUT_RESAMPLE,
) -> tuple[dict[str, np.ndarray], tuple[int, int]]:
    """Every pooling of the same feature map, plus the map's spatial shape.

    ``eval()`` throughout, for the reason in :mod:`src.feature_probe`: it is what keeps BatchNorm on
    its pretrained running statistics.
    """
    target = device()
    model = trunk(backbone).to(target).eval()
    loader = DataLoader(
        images_module.BreastImageDataset(
            items,
            train=False,
            size=size,
            cache_size=cache_size,
            resample=resample,
            input_resample=input_resample,
        ),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
    )
    averaged: list[np.ndarray] = []
    maxed: list[np.ndarray] = []
    grid = (0, 0)
    with torch.no_grad():
        for batch, _ in loader:
            with torch.autocast("cuda", enabled=target.type == "cuda"):
                feature_map = model(batch.to(target)).float()
            grid = (int(feature_map.shape[-2]), int(feature_map.shape[-1]))
            averaged.append(feature_map.mean(dim=(2, 3)).cpu().numpy())
            maxed.append(feature_map.amax(dim=(2, 3)).cpu().numpy())
    avg, mx = np.concatenate(averaged), np.concatenate(maxed)
    return {"avg": avg, "max": mx, "both": np.concatenate([avg, mx], axis=1)}, grid


def to_breast(
    items: list[images_module.ImageItem], features: np.ndarray, records: list
) -> tuple[list[str], np.ndarray, np.ndarray, list[str]]:
    """One row per breast, mean-pooled over that breast's views."""
    by_breast: dict[str, list[int]] = {}
    for index, item in enumerate(items):
        by_breast.setdefault(item.record.breast_id, []).append(index)
    present = [r for r in records if r.breast_id in by_breast]
    matrix = np.stack([features[by_breast[r.breast_id]].mean(axis=0) for r in present])
    return (
        [r.breast_id for r in present],
        matrix,
        np.array([r.adenopathy.target for r in present]),
        [r.patient_id for r in present],
    )


def _paired(a: list[float], b: list[float]) -> tuple[float, int, int, float]:
    """Mean difference, folds improved, folds compared and the Wilcoxon p-value."""
    x, y = np.asarray(a, float), np.asarray(b, float)
    usable = ~(np.isnan(x) | np.isnan(y))
    x, y = x[usable], y[usable]
    difference = y - x
    return (
        float(difference.mean()),
        int((difference > 0).sum()),
        int(usable.sum()),
        float(wilcoxon(x, y).pvalue),
    )


def probe_out_of_fold(
    breast_ids: list[str],
    matrix: np.ndarray,
    targets: np.ndarray,
    groups: list[str],
    inverse_regularisation: float = DEFAULT_C,
) -> dict[int, dict[str, float]]:
    """Out-of-fold probe predictions, shaped for :func:`src.fusion.evaluate`.

    The folds are built the way ``fusion.evaluate`` builds them -- ``splits.folds`` per repeat with
    ``seed + repeat`` -- rather than via ``repeated_folds``, so the two cannot drift apart even
    though both are seeded identically today.
    """
    out: dict[int, dict[str, float]] = {}
    for repeat in range(splits.DEFAULT_REPEATS):
        out[repeat] = {}
        for fold in splits.folds(
            targets.tolist(),
            groups,
            n_splits=splits.DEFAULT_SPLITS,
            seed=splits.SEED + repeat,
            repeat=repeat,
        ):
            train, test = list(fold.train), list(fold.test)
            pipeline = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    C=inverse_regularisation, class_weight="balanced", max_iter=5000
                ),
            )
            pipeline.fit(matrix[train], targets[train])
            for index, probability in zip(test, pipeline.predict_proba(matrix[test])[:, 1]):
                out[repeat][breast_ids[index]] = float(probability)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", default="resnet50", choices=sorted(BACKBONES))
    parser.add_argument(
        "--fusion",
        action="store_true",
        help="also compare the probe against the trained head as the fused image branch",
    )
    parser.add_argument(
        "--image-metrics",
        type=Path,
        default=Path("artifacts/image_baseline_metrics_768.json"),
        help="the trained head's artifact, for the --fusion comparison",
    )
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    cohort = cohort_module.build(label_track="both", collections=("dense",))
    print(f"device: {device()} | {len(cohort.records)} breasts")

    scores: dict[tuple[int, str], dict] = {}
    best: dict[int, tuple] = {}
    for size, cache_size, batch_size in RESOLUTIONS:
        items = images_module.items_for(cohort.records, size=cache_size)
        if not items:
            raise SystemExit(
                f"no cached images at {cache_size}px. Run `python -m src.images "
                f"--size {cache_size}` first."
            )
        pooled, grid = extract(
            items, size, cache_size, batch_size, backbone=args.backbone, workers=args.workers
        )
        print(f"\n=== {size}px (cache {cache_size}) ===")
        print(f"  feature map {grid[0]}x{grid[1]}, {grid[0] * grid[1]} pooled positions")
        for name in POOLINGS:
            breast_ids, matrix, targets, groups = to_breast(items, pooled[name], cohort.records)
            result = probe_evaluate(matrix, targets, groups)
            scores[(size, name)] = result
            roc, pr = np.array(result["roc_auc"]), np.array(result["pr_auc"])
            print(
                f"  {name:5s} dim {matrix.shape[1]:5d}  ROC {roc.mean():.3f}+/-{roc.std():.3f}  "
                f"PR {pr.mean():.3f}+/-{pr.std():.3f}"
            )
            if name == "avg":
                best[size] = (breast_ids, matrix, targets, groups)

    print("\n=== max minus avg, paired over the shared folds ===")
    for size, _, _ in RESOLUTIONS:
        for metric in ("roc_auc", "pr_auc"):
            delta, better, n, p = _paired(scores[(size, "avg")][metric], scores[(size, "max")][metric])
            print(f"  {size:4d}px {metric:8s} {delta:+.3f}  better on {better}/{n}  p={p:.4f}")

    print("\n=== 768 -> 1536px within each pooling, paired ===")
    for name in POOLINGS:
        for metric in ("roc_auc", "pr_auc"):
            delta, better, n, p = _paired(scores[(768, name)][metric], scores[(1536, name)][metric])
            print(f"  {name:5s} {metric:8s} {delta:+.3f}  better on {better}/{n}  p={p:.4f}")
    print(
        "\nMax pooling does not rescue 1536px and the loss survives every reduction, so the\n"
        "degradation is in the representation, not the pooling. Do not re-test pooling."
    )

    if not args.fusion:
        return

    print("\n=== the probe as the fused image branch, 768px ===")
    breast_ids, matrix, targets, groups = best[768]
    probe_oof = probe_out_of_fold(breast_ids, matrix, targets, groups)
    text = text_baseline.evaluate(cohort, "tfidf+logreg", scrub=True, include_biopsy=False)
    _, head_oof = fusion.load_image_out_of_fold(args.image_metrics, backbone=args.backbone)

    collected = {}
    for label, image_oof in (("head", head_oof), ("probe", probe_oof)):
        results, _note = fusion.evaluate(cohort, text.out_of_fold, image_oof)
        collected[label] = {r.combiner: r for r in results}
        print(f"\n  image branch = {label}")
        for result in results:
            print(
                f"    {result.combiner:22s} ROC {result.mean('roc_auc'):.3f}  "
                f"PR {result.mean('pr_auc'):.3f}"
            )

    print("\n  probe minus head, paired:")
    for combiner in ("image_only", "mean", "stack_lr"):
        for metric in ("roc_auc", "pr_auc"):
            delta, better, n, p = _paired(
                collected["head"][combiner].folds[metric],
                collected["probe"][combiner].folds[metric],
            )
            print(f"    {combiner:12s} {metric:8s} {delta:+.3f}  better on {better}/{n}  p={p:.4f}")
    print(
        "\nThe better branch does not improve `mean`, which has no coefficient with which to\n"
        "rescale it. Calibrate the probe inside the training fold before proposing a swap."
    )


if __name__ == "__main__":
    main()
