"""Fine-tuning and evaluation of a pretrained Vision Transformer on the DMID subset.

The project brief asks for Transformer-based architectures, so the classifier is a ViT pretrained on
ImageNet-21k with a fresh two-class head. With only ~126 training images, training the whole
backbone would overfit immediately and is slow on CPU, so by default every parameter is frozen
except the final encoder blocks and the head. That is the standard transfer-learning recipe for
small data: reuse the general visual features, relearn only the task-specific top.

Run as a script::

    python -m src.train --epochs 15
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader
from transformers import ViTForImageClassification

from src.data import CLASSES, MammogramDataset, Record, load_records, stratified_split

CHECKPOINT = "google/vit-base-patch16-224-in21k"

ARTIFACT_DIR = Path(__file__).resolve().parent.parent / "artifacts"
WEIGHTS_PATH = ARTIFACT_DIR / "vit_dmid.pt"
METRICS_PATH = ARTIFACT_DIR / "metrics.json"

SEED = 42

# "abnormal" is the positive class: the clinically costly error is missing it.
POSITIVE_INDEX = CLASSES.index("abnormal")


@dataclass
class Metrics:
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float

    def __str__(self) -> str:
        return (
            f"acc {self.accuracy:.3f}  prec {self.precision:.3f}  "
            f"recall {self.recall:.3f}  f1 {self.f1:.3f}  auc {self.roc_auc:.3f}"
        )


def set_seed(seed: int = SEED) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def _encoder_blocks(vit: nn.Module) -> nn.ModuleList:
    """The transformer blocks, across transformers versions.

    transformers 5 exposes them directly as ``vit.layers``; earlier releases nest them under
    ``vit.encoder.layer``.
    """
    if hasattr(vit, "layers"):
        return vit.layers
    return vit.encoder.layer


def build_model(trainable_blocks: int = 2) -> ViTForImageClassification:
    """Load the pretrained ViT, freezing all but the top ``trainable_blocks`` and the head."""
    model = ViTForImageClassification.from_pretrained(
        CHECKPOINT,
        num_labels=len(CLASSES),
        id2label=dict(enumerate(CLASSES)),
        label2id={name: index for index, name in enumerate(CLASSES)},
    )

    for parameter in model.vit.parameters():
        parameter.requires_grad = False

    layers = _encoder_blocks(model.vit)
    for layer in layers[len(layers) - trainable_blocks :]:
        for parameter in layer.parameters():
            parameter.requires_grad = True
    for parameter in model.vit.layernorm.parameters():
        parameter.requires_grad = True

    return model


def evaluate(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[Metrics, np.ndarray]:
    """Compute the metric set and the confusion matrix on one split."""
    model.eval()
    probabilities: list[float] = []
    predictions: list[int] = []
    targets: list[int] = []

    with torch.no_grad():
        for images, labels in loader:
            logits = model(pixel_values=images.to(device)).logits
            probability = torch.softmax(logits, dim=1)[:, POSITIVE_INDEX]
            probabilities.extend(probability.cpu().tolist())
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
            targets.extend(labels.tolist())

    metrics = Metrics(
        accuracy=accuracy_score(targets, predictions),
        precision=precision_score(targets, predictions, pos_label=POSITIVE_INDEX, zero_division=0),
        recall=recall_score(targets, predictions, pos_label=POSITIVE_INDEX, zero_division=0),
        f1=f1_score(targets, predictions, pos_label=POSITIVE_INDEX, zero_division=0),
        # A single-class split would make AUC undefined; report 0.5 (chance) rather than crash.
        roc_auc=roc_auc_score(targets, probabilities) if len(set(targets)) > 1 else 0.5,
    )
    return metrics, confusion_matrix(targets, predictions, labels=list(range(len(CLASSES))))


def _loader(records: list[Record], train: bool, batch_size: int) -> DataLoader:
    return DataLoader(MammogramDataset(records, train=train), batch_size=batch_size, shuffle=train)


def train(
    epochs: int = 15,
    batch_size: int = 8,
    learning_rate: float = 3e-5,
    trainable_blocks: int = 2,
) -> dict:
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    records = load_records()
    train_records, val_records, test_records = stratified_split(records)
    print(
        f"split: train {len(train_records)}  val {len(val_records)}  test {len(test_records)} "
        f"(of {len(records)} images) on {device}"
    )

    train_loader = _loader(train_records, True, batch_size)
    val_loader = _loader(val_records, False, batch_size)
    test_loader = _loader(test_records, False, batch_size)

    model = build_model(trainable_blocks).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"training {trainable:,} of {total:,} parameters ({trainable / total:.1%})")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=learning_rate, weight_decay=0.01
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    history = []
    best_auc = -1.0
    ARTIFACT_DIR.mkdir(exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for images, labels in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(pixel_values=images.to(device)).logits, labels.to(device))
            loss.backward()
            optimizer.step()
            running += loss.item() * len(labels)
        scheduler.step()

        train_loss = running / len(train_loader.dataset)
        val_metrics, _ = evaluate(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": train_loss, **asdict(val_metrics)})
        print(f"epoch {epoch:2}/{epochs}  loss {train_loss:.4f}  val {val_metrics}")

        # Select on validation AUC: it is threshold-free, so it is the stabler signal on 27 images.
        if val_metrics.roc_auc > best_auc:
            best_auc = val_metrics.roc_auc
            torch.save(model.state_dict(), WEIGHTS_PATH)

    print(f"\nreloading best checkpoint (val auc {best_auc:.3f})")
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device))

    test_metrics, matrix = evaluate(model, test_loader, device)
    print(f"TEST  {test_metrics}")
    print(f"confusion matrix (rows true {CLASSES}):\n{matrix}")

    report = {
        "checkpoint": CHECKPOINT,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "trainable_blocks": trainable_blocks,
        "split": {
            "train": len(train_records),
            "val": len(val_records),
            "test": len(test_records),
        },
        "history": history,
        "test": asdict(test_metrics),
        "confusion_matrix": matrix.tolist(),
    }
    METRICS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {METRICS_PATH}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--trainable-blocks", type=int, default=2)
    args = parser.parse_args()
    train(args.epochs, args.batch_size, args.learning_rate, args.trainable_blocks)


if __name__ == "__main__":
    main()
