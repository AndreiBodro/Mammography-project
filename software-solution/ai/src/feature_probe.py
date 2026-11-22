"""A scikit-learn linear probe on frozen backbone features -- the image branch's reference number.

This exists because of a bug it caught. :mod:`src.image_baseline` trains an
``nn.Linear(2048, 2)`` head on frozen ResNet-50 features. Fitting a logistic regression to those
same features with scikit-learn is *the same model*, so the two must agree within noise. For weeks
they did not: the probe reached 0.630 breast-level ROC-AUC while the trained head sat at 0.42-0.46,
below the calibrated null. The gap was the symptom of frozen ``BatchNorm`` layers still updating
their running statistics (see :func:`src.image_baseline.set_train_mode`), and comparing the two
routes is what located it.

So this is not a baseline to report -- it is a **control**. Run it after any change to the training
loop, the preprocessing or the transforms, and check that ``image_baseline`` lands near it:

    python -m src.feature_probe                     # expect ROC-AUC ~0.63 on the dense cohort

Two things make the comparison fair, and both matter:

* **The same folds.** It calls :func:`src.splits.repeated_folds` on the same cohort with the same
  seed, so the partitions are identical to both model branches rather than merely similar.
* **The same pooling.** Features are mean-pooled per breast exactly as
  :func:`src.image_baseline.pool_to_breast` mean-pools probabilities, so a two-view breast is
  weighted like a one-view breast in both.

The probe is deliberately the *stronger* regulariser of the two -- ``StandardScaler`` plus
``C=0.01`` -- because with 2048 features and ~91 training breasts the unregularised fit is
hopeless. That it beats a trained head at all is therefore not surprising; a trained head scoring
*0.2 below* it is.
"""

import argparse
import json

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from src import cohort as cohort_module
from src import images as images_module
from src import paths, splits
from src.image_baseline import BACKBONES, device

#: Strong L2. With 2048 features and ~91 training breasts, anything weaker simply memorises.
DEFAULT_C = 0.01


def extract_features(
    items: list[images_module.ImageItem],
    backbone: str = "resnet50",
    input_size: int = 384,
    batch_size: int = 16,
    workers: int = 2,
    cache_size: int = images_module.CACHE_SIZE,
) -> np.ndarray:
    """Penultimate-layer features for each image, with the backbone in eval mode throughout.

    ``eval()`` is the whole point: it is what keeps ``BatchNorm`` using its pretrained running
    statistics, which is the behaviour the trained branch has to match.
    """
    constructor, weights, head_path = BACKBONES[backbone]
    model = constructor(weights=weights)
    # Replace the classifier with an identity, whatever it is called on this architecture.
    parent, attribute = head_path.rsplit(".", 1) if "." in head_path else ("", head_path)
    holder = model
    for part in parent.split(".") if parent else []:
        holder = getattr(holder, part)
    setattr(holder, attribute, torch.nn.Identity())

    target = device()
    model = model.to(target).eval()

    loader = DataLoader(
        images_module.BreastImageDataset(
            items, train=False, size=input_size, cache_size=cache_size
        ),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
    )
    chunks = []
    with torch.no_grad():
        for batch, _ in loader:
            batch = batch.to(target)
            with torch.autocast("cuda", enabled=target.type == "cuda"):
                chunks.append(model(batch).float().cpu().numpy())
    return np.concatenate(chunks)


def pool_features(
    items: list[images_module.ImageItem], features: np.ndarray, records: list
) -> tuple[list[str], np.ndarray, np.ndarray, list[str]]:
    """Mean-pool image features to one row per breast, mirroring ``pool_to_breast``."""
    by_breast: dict[str, list[int]] = {}
    for index, item in enumerate(items):
        by_breast.setdefault(item.record.breast_id, []).append(index)

    present = [r for r in records if r.breast_id in by_breast]
    breast_ids = [r.breast_id for r in present]
    matrix = np.stack([features[by_breast[b]].mean(axis=0) for b in breast_ids])
    targets = np.array([r.adenopathy.target for r in present])
    groups = [r.patient_id for r in present]
    return breast_ids, matrix, targets, groups


def evaluate(
    matrix: np.ndarray,
    targets: np.ndarray,
    groups: list[str],
    inverse_regularisation: float = DEFAULT_C,
    n_splits: int = splits.DEFAULT_SPLITS,
    repeats: int = splits.DEFAULT_REPEATS,
    seed: int = splits.SEED,
) -> dict:
    """Repeated patient-grouped CV of the probe, returning per-fold metrics."""
    roc, pr = [], []
    out_of_fold: dict[int, dict[str, float]] = {}
    fold_list = splits.repeated_folds(
        targets.tolist(), groups, n_splits=n_splits, repeats=repeats, seed=seed
    )
    for fold in fold_list:
        train, test = list(fold.train), list(fold.test)
        pipeline = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=inverse_regularisation, class_weight="balanced", max_iter=5000
            ),
        )
        pipeline.fit(matrix[train], targets[train])
        probabilities = pipeline.predict_proba(matrix[test])[:, 1]
        if len(set(targets[test].tolist())) > 1:
            roc.append(float(roc_auc_score(targets[test], probabilities)))
            pr.append(float(average_precision_score(targets[test], probabilities)))
        out_of_fold.setdefault(fold.repeat, {})
    return {
        "roc_auc": roc,
        "pr_auc": pr,
        "folds": len(roc),
        "below_chance": sum(1 for a in roc if a < 0.5),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", default="resnet50", choices=sorted(BACKBONES))
    parser.add_argument("--input-size", type=int, default=384)
    parser.add_argument("--C", dest="inverse_regularisation", type=float, default=DEFAULT_C)
    parser.add_argument("--repeats", type=int, default=splits.DEFAULT_REPEATS)
    parser.add_argument("--splits", type=int, default=splits.DEFAULT_SPLITS)
    parser.add_argument("--collections", default="dense")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--cache-size",
        type=int,
        default=images_module.CACHE_SIZE,
        help="which preprocessing cache to read; must be >= --input-size",
    )
    args = parser.parse_args()

    collections = tuple(c.strip() for c in args.collections.split(",") if c.strip())
    cohort = cohort_module.build(collections=collections)
    items = images_module.items_for(cohort.records, size=args.cache_size)
    if not items:
        raise SystemExit(
            f"no cached images under {images_module.cache_root()}/{args.cache_size}. "
            f"Run `python -m src.images --size {args.cache_size}` first."
        )
    print(f"{len(items)} images over {len({i.record.breast_id for i in items})} breasts")

    features = extract_features(
        items,
        backbone=args.backbone,
        input_size=args.input_size,
        workers=args.workers,
        cache_size=args.cache_size,
    )
    _ids, matrix, targets, groups = pool_features(items, features, cohort.records)
    print(f"breast feature matrix {matrix.shape}, positives {targets.sum()}/{len(targets)}")

    scores = evaluate(
        matrix,
        targets,
        groups,
        inverse_regularisation=args.inverse_regularisation,
        n_splits=args.splits,
        repeats=args.repeats,
    )
    roc, pr = np.array(scores["roc_auc"]), np.array(scores["pr_auc"])
    print(
        f"\n{args.backbone} frozen features + logistic regression "
        f"(C={args.inverse_regularisation}), {scores['folds']} folds:"
    )
    print(f"  ROC-AUC {roc.mean():.3f} +/- {roc.std():.3f}")
    print(f"  PR-AUC  {pr.mean():.3f} +/- {pr.std():.3f}")
    print(f"  folds below 0.5: {scores['below_chance']}/{scores['folds']}")
    print(
        "\nThis is a control, not a reported baseline: `image_baseline` on the same backbone "
        "should land near it.\n"
        "A trained head scoring well below this means the training loop is broken -- that is "
        "exactly how the frozen-BatchNorm bug was found."
    )

    artifacts = paths.artifact_dir()
    artifacts.mkdir(parents=True, exist_ok=True)
    destination = artifacts / "feature_probe_metrics.json"
    destination.write_text(
        json.dumps(
            {
                "backbone": args.backbone,
                "input_size": args.input_size,
                "cache_size": args.cache_size,
                "C": args.inverse_regularisation,
                "cohort": {
                    "breasts": len(targets),
                    "positives": int(targets.sum()),
                    "collections": list(collections),
                },
                "roc_auc": {"mean": float(roc.mean()), "sd": float(roc.std())},
                "pr_auc": {"mean": float(pr.mean()), "sd": float(pr.std())},
                "folds": scores["folds"],
                "below_chance": scores["below_chance"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"wrote {destination}")


if __name__ == "__main__":
    main()
