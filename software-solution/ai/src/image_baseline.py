"""Image-only adenopathy baselines: pretrained CNN backbones under patient-grouped folds.

Deliberately CNNs rather than the stage-2 Vision Transformer. The lab's note on that choice was
correct: a ViT has no locality or translation-equivariance prior and learns spatial structure from
data, which is the wrong trade at 114 labelled breasts. Convolutional backbones carry that prior
architecturally, and the research review lists them as the mandatory baselines.

Three things here are not the obvious implementation.

**Folds are defined over breasts, then expanded to images.** The cross-validation unit must be the
breast so that this branch and the text branch see *identical* partitions -- otherwise their
out-of-fold predictions cannot be stacked for late fusion. Grouping remains the namespaced patient
id, so every image of a patient lands on one side of every split.

**Training is per image, scoring is per breast.** 28 of the 114 cohort breasts have two views and
86 have one, so at image level the class balance shifts to 48/94 (34% positive) from the breast
level 43/71 (37.7%). Training on images and scoring on images would silently reweight the cohort and
produce a number not comparable to the text baseline's 0.801. Predictions are therefore mean-pooled
per breast before any metric is computed.

**The default is a linear probe, and that is a considered choice.** With ~113 training images per
fold, any substantial fine-tuning memorises the split. ``--trainable-blocks 0`` trains only the
two-logit head -- 1.5k to 4.1k parameters depending on the backbone -- against 113 examples, which
is already a generous ratio.

Raising ``--trainable-blocks`` is supported but **the resulting models are not comparable across
backbones**, because one "stage" means something different in each architecture. Measured:

=====================  =================  ==================
backbone               blocks=0           blocks=1
=====================  =================  ==================
resnet50                   4.1k (0.0%)    14.97M (63.7%)
convnext_tiny              1.5k (0.0%)    14.29M (51.4%)
efficientnet_v2_s          2.6k (0.0%)     0.33M  (1.6%)
=====================  =================  ==================

ResNet-50's ``layer4`` is a 15M-parameter stage while EfficientNetV2-S's final ``features`` entry
is a small convolution, so ``blocks=1`` unfreezes 63.7% of one model and 1.6% of another. Only
``blocks=0`` compares the three backbones on equal terms; anything above it compares three different
amounts of fine-tuning and must be reported as such.

Run on a GPU node::

    python -m src.image_baseline --backbone resnet50
    python -m src.image_baseline --backbone all --repeats 5
    python -m src.image_baseline --smoke          # one fold, two epochs, to prove it runs
"""

import argparse
import json
import time
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models

from src import cohort as cohort_module
from src import images as images_module
from src import paths, splits
from src.schema import BreastRecord
from src.text_baseline import METRICS, _score

SEED = 42

#: Backbone name -> (torchvision constructor, default-weights enum, attribute path of the head).
BACKBONES = {
    "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2, "fc"),
    "convnext_tiny": (
        models.convnext_tiny,
        models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1,
        "classifier.2",
    ),
    "efficientnet_v2_s": (
        models.efficientnet_v2_s,
        models.EfficientNet_V2_S_Weights.IMAGENET1K_V1,
        "classifier.1",
    ),
}


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _get_module(model: nn.Module, path: str) -> tuple[nn.Module, str]:
    """Resolve a dotted attribute path to ``(parent module, final attribute name)``."""
    parts = path.split(".")
    parent = model
    for part in parts[:-1]:
        parent = parent[int(part)] if part.isdigit() else getattr(parent, part)
    return parent, parts[-1]


#: Normalisation layers that keep running statistics, and so change behaviour between train and
#: eval mode. LayerNorm and GroupNorm are deliberately absent: they normalise per sample and hold no
#: buffers, so freezing their parameters really does freeze them.
_NORM_WITH_RUNNING_STATS = (
    nn.BatchNorm1d,
    nn.BatchNorm2d,
    nn.BatchNorm3d,
    nn.SyncBatchNorm,
)


def _trainable_stages(model: nn.Module, name: str) -> list[nn.Module]:
    """The backbone's stages, outermost last, so the final ones can be unfrozen."""
    if name == "resnet50":
        return [model.layer1, model.layer2, model.layer3, model.layer4]
    # Both ConvNeXt and EfficientNetV2 expose their stages as `features`.
    return list(model.features)


def set_train_mode(model: nn.Module) -> int:
    """Put the model in training mode **without un-freezing frozen normalisation layers**.

    ``requires_grad = False`` freezes a module's *parameters*. A ``BatchNorm`` layer's
    ``running_mean`` and ``running_var`` are **buffers**, not parameters, so they are untouched by
    that and keep updating on every forward pass while the module is in training mode. The layer
    also normalises by the *current batch's* statistics rather than the pretrained running ones.

    On this project that was not a subtlety but the dominant effect. With ``--trainable-blocks 0``
    and a nominally frozen ResNet-50 trunk, 53 ``BatchNorm2d`` layers were silently re-estimating
    their statistics from 16-image mammogram batches: five epochs alone moved ``running_mean`` by a
    median of 5.7% (max absolute change 7.2). The head therefore trained against batch-normalised
    activations and was then evaluated, under ``model.eval()``, against drifted running statistics
    -- a train/test mismatch on top of a corrupted trunk. Breast-level ROC-AUC came out at
    **0.42-0.46**, consistently below chance across ten repeat-level evaluations, while the very
    same frozen features scored **0.630** under a plain scikit-learn probe.

    Returns the number of normalisation layers held in evaluation mode, so a caller can report it
    rather than take this on trust.

    Note that this asymmetry would have corrupted the three-backbone comparison in particular:
    ResNet-50 and EfficientNetV2-S use BatchNorm and are affected, while ConvNeXt-Tiny uses
    LayerNorm, which keeps no running statistics and so was never affected at all.
    """
    model.train()
    frozen = 0
    for module in model.modules():
        # Frozen if its own parameters are frozen (or it has none, e.g. affine=False).
        if isinstance(module, _NORM_WITH_RUNNING_STATS) and not any(
            p.requires_grad for p in module.parameters(recurse=False)
        ):
            module.eval()
            frozen += 1
    return frozen


def build_model(name: str, trainable_blocks: int = 1, dropout: float = 0.3) -> nn.Module:
    """An ImageNet-pretrained backbone with a fresh two-logit head.

    A dropout layer precedes the new head: it is the cheapest regulariser available and the one
    most likely to matter when the head sees ~113 examples per fold.
    """
    constructor, weights, head_path = BACKBONES[name]
    model = constructor(weights=weights)

    for parameter in model.parameters():
        parameter.requires_grad = False

    stages = _trainable_stages(model, name)
    for stage in stages[len(stages) - trainable_blocks :] if trainable_blocks else []:
        for parameter in stage.parameters():
            parameter.requires_grad = True

    parent, attribute = _get_module(model, head_path)
    existing = getattr(parent, attribute)
    in_features = existing.in_features
    setattr(parent, attribute, nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, 2)))
    return model


@dataclass
class Result:
    """Breast-level metrics for one backbone, plus the out-of-fold predictions fusion needs."""

    backbone: str
    trainable_blocks: int
    folds: dict[str, list[float]] = field(default_factory=dict)
    #: ``{repeat: {breast_id: probability}}`` -- each breast predicted exactly once per repeat.
    out_of_fold: dict[int, dict[str, float]] = field(default_factory=dict)
    seconds: float = 0.0

    def mean(self, metric: str) -> float:
        return float(np.mean(self.folds[metric]))

    def std(self, metric: str) -> float:
        return float(np.std(self.folds[metric]))

    def line(self) -> str:
        cells = "  ".join(f"{self.mean(m):.3f}+/-{self.std(m):.3f}" for m in METRICS)
        return f"  {self.backbone:20} blocks={self.trainable_blocks}  {cells}"


def _loaders(
    train_items: list[images_module.ImageItem],
    test_items: list[images_module.ImageItem],
    batch_size: int,
    input_size: int,
    workers: int,
    cache_size: int,
    resample: str = images_module.DEFAULT_RESAMPLE,
) -> tuple[DataLoader, DataLoader]:
    train_set = images_module.BreastImageDataset(
        train_items, train=True, size=input_size, cache_size=cache_size, resample=resample
    )
    test_set = images_module.BreastImageDataset(
        test_items, train=False, size=input_size, cache_size=cache_size, resample=resample
    )
    common = {"num_workers": workers, "pin_memory": torch.cuda.is_available()}
    return (
        DataLoader(train_set, batch_size=batch_size, shuffle=True, drop_last=False, **common),
        DataLoader(test_set, batch_size=batch_size, shuffle=False, **common),
    )


def _class_weights(items: list[images_module.ImageItem], target: torch.device) -> torch.Tensor:
    """Inverse-frequency weights, so the rarer class is not simply ignored.

    At 34% positive, an unweighted model can reach 66% accuracy by always predicting negative --
    which is exactly the failure the all-breasts text ablation showed.
    """
    labels = np.array([i.record.adenopathy.target for i in items])
    counts = np.array([(labels == 0).sum(), (labels == 1).sum()], dtype=np.float64)
    counts[counts == 0] = 1.0
    weights = counts.sum() / (2.0 * counts)
    return torch.tensor(weights, dtype=torch.float32, device=target)


def _predict(model: nn.Module, loader: DataLoader, target: torch.device) -> np.ndarray:
    model.eval()
    probabilities: list[float] = []
    with torch.no_grad():
        for batch, _ in loader:
            batch = batch.to(target, non_blocking=True)
            with torch.autocast("cuda", enabled=target.type == "cuda"):
                logits = model(batch)
            probabilities.extend(torch.softmax(logits.float(), dim=1)[:, 1].cpu().tolist())
    return np.asarray(probabilities)


def pool_to_breast(
    items: list[images_module.ImageItem], probabilities: np.ndarray
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Mean-pool image predictions to one score per breast.

    Returns ``(breast ids, pooled probabilities, breast labels)``. Mean rather than max: with at
    most two views there is no reason to assume the more suspicious view is the informative one, and
    max would bias every two-view breast upward relative to the 86 single-view ones.
    """
    grouped: dict[str, list[float]] = defaultdict(list)
    labels: dict[str, int] = {}
    for item, probability in zip(items, probabilities, strict=True):
        grouped[item.record.breast_id].append(float(probability))
        labels[item.record.breast_id] = item.record.adenopathy.target
    breast_ids = sorted(grouped)
    pooled = np.array([float(np.mean(grouped[b])) for b in breast_ids])
    targets = np.array([labels[b] for b in breast_ids])
    return breast_ids, pooled, targets


def train_fold(
    train_items: list[images_module.ImageItem],
    test_items: list[images_module.ImageItem],
    backbone: str,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    trainable_blocks: int,
    input_size: int,
    workers: int,
    cache_size: int,
    target: torch.device,
    resample: str = images_module.DEFAULT_RESAMPLE,
) -> np.ndarray:
    """Train on one partition and return image-level probabilities for the test items."""
    torch.manual_seed(SEED)
    train_loader, test_loader = _loaders(
        train_items, test_items, batch_size, input_size, workers, cache_size, resample
    )

    model = build_model(backbone, trainable_blocks).to(target)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimiser = torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=max(epochs, 1))
    criterion = nn.CrossEntropyLoss(weight=_class_weights(train_items, target))
    scaler = torch.amp.GradScaler("cuda", enabled=target.type == "cuda")

    for _epoch in range(epochs):
        # NOT model.train(): that would un-freeze the trunk's BatchNorm statistics. See
        # set_train_mode, which documents what that cost.
        set_train_mode(model)
        for batch, labels in train_loader:
            batch = batch.to(target, non_blocking=True)
            labels = labels.to(target, non_blocking=True)
            optimiser.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=target.type == "cuda"):
                loss = criterion(model(batch), labels)
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
        scheduler.step()

    return _predict(model, test_loader, target)


def evaluate(
    records: list[BreastRecord],
    backbone: str,
    epochs: int = 8,
    batch_size: int = 16,
    learning_rate: float = 3e-4,
    trainable_blocks: int = 0,
    input_size: int = images_module.INPUT_SIZE,
    cache_size: int = images_module.CACHE_SIZE,
    resample: str = images_module.DEFAULT_RESAMPLE,
    n_splits: int = splits.DEFAULT_SPLITS,
    repeats: int = splits.DEFAULT_REPEATS,
    workers: int = 2,
    verbose: bool = True,
) -> Result:
    """Run one backbone over repeated patient-grouped folds, scoring at breast level."""
    target = device()
    items = images_module.items_for(records, size=cache_size, resample=resample)
    if not items:
        variant = images_module.cache_variant(cache_size, resample)
        raise RuntimeError(
            f"no cached images found under {images_module.cache_root()}/{variant}. "
            f"Run `python -m src.images --size {cache_size} --resample {resample}` first "
            "(and `python -m src.fetch_images` before that)."
        )

    # Folds are over breasts, so this branch and the text branch share partitions exactly.
    present = [r for r in records if any(i.record.breast_id == r.breast_id for i in items)]
    by_breast: dict[str, list[images_module.ImageItem]] = defaultdict(list)
    for item in items:
        by_breast[item.record.breast_id].append(item)

    targets = [r.adenopathy.target for r in present]
    groups = [r.patient_id for r in present]

    result = Result(backbone=backbone, trainable_blocks=trainable_blocks)
    result.folds = {metric: [] for metric in METRICS}
    started = time.time()

    fold_list = splits.repeated_folds(targets, groups, n_splits=n_splits, repeats=repeats, seed=SEED)
    for position, fold in enumerate(fold_list, start=1):
        train_items = [i for index in fold.train for i in by_breast[present[index].breast_id]]
        test_items = [i for index in fold.test for i in by_breast[present[index].breast_id]]

        probabilities = train_fold(
            train_items,
            test_items,
            backbone,
            epochs,
            batch_size,
            learning_rate,
            trainable_blocks,
            input_size,
            workers,
            cache_size,
            target,
            resample,
        )
        breast_ids, pooled, breast_targets = pool_to_breast(test_items, probabilities)
        for metric, value in _score(breast_targets, pooled).items():
            result.folds[metric].append(value)
        result.out_of_fold.setdefault(fold.repeat, {}).update(dict(zip(breast_ids, pooled.tolist(), strict=True)))

        if verbose:
            print(
                f"  [{position}/{len(fold_list)}] repeat {fold.repeat} fold {fold.fold}: "
                f"{len(train_items)} train / {len(test_items)} test images, "
                f"roc_auc {result.folds['roc_auc'][-1]:.3f}",
                flush=True,
            )

    result.seconds = time.time() - started
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", default="resnet50", help=f"one of {sorted(BACKBONES)} or 'all'")
    parser.add_argument("--label-track", default="both")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument(
        "--trainable-blocks",
        type=int,
        default=0,
        help="0 = linear probe (head only); above 0 is NOT comparable across backbones, see module docstring",
    )
    parser.add_argument("--input-size", type=int, default=images_module.INPUT_SIZE)
    parser.add_argument(
        "--resample",
        choices=sorted(images_module.RESAMPLE),
        default=images_module.DEFAULT_RESAMPLE,
        help=(
            "which cache to train from, by the filter that built it. The default reproduces every "
            "committed run; see src/resample_probe.py for why bicubic is worth confirming."
        ),
    )
    parser.add_argument(
        "--cache-size",
        type=int,
        default=images_module.CACHE_SIZE,
        help="which preprocessing cache to read; must be >= --input-size or the run upsamples",
    )
    parser.add_argument("--repeats", type=int, default=splits.DEFAULT_REPEATS)
    parser.add_argument("--splits", type=int, default=splits.DEFAULT_SPLITS)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="one repeat, two epochs: proves the pipeline runs before committing GPU hours",
    )
    args = parser.parse_args()

    if args.smoke:
        args.repeats, args.epochs = 1, 2

    built = cohort_module.build(label_track=args.label_track, collections=("dense",))
    print(built.summary())
    print(
        f"device: {device()} | cache {args.cache_size}px {args.resample}, "
        f"{len(images_module.cached_basenames(args.cache_size, args.resample))} images | "
        f"input {args.input_size}px"
    )
    print()

    names = sorted(BACKBONES) if args.backbone == "all" else [args.backbone]
    results = []
    for name in names:
        print(f"=== {name} ===", flush=True)
        results.append(
            evaluate(
                built.records,
                name,
                epochs=args.epochs,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                trainable_blocks=args.trainable_blocks,
                input_size=args.input_size,
                cache_size=args.cache_size,
                resample=args.resample,
                n_splits=args.splits,
                repeats=args.repeats,
                workers=args.workers,
            )
        )

    print()
    print("breast-level metrics, mean +/- sd over folds:")
    print("  " + " " * 32 + "  ".join(f"{m:<15}" for m in METRICS))
    for result in results:
        print(result.line())

    artifact_dir = paths.artifact_dir()
    artifact_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "cohort": {
            "n_breasts": len(built),
            "n_patients": len(built.patients),
            "prevalence": built.prevalence,
        },
        "settings": vars(args),
        "device": str(device()),
        "results": [
            {
                "backbone": r.backbone,
                "trainable_blocks": r.trainable_blocks,
                "seconds": r.seconds,
                "metrics": {m: {"mean": r.mean(m), "sd": r.std(m)} for m in METRICS},
                # The per-fold lists as well as the aggregates: a mean and an sd cannot support the
                # paired per-fold comparison that a cohort this small needs (see src/fusion.py).
                "folds": r.folds,
                "out_of_fold": r.out_of_fold,
            }
            for r in results
        ],
    }
    destination = artifact_dir / "image_baseline_metrics.json"
    destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nwrote {destination}")


if __name__ == "__main__":
    main()
