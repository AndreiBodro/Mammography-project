"""Fine-tune a pretrained ResNet-50 on the stage 2 DMID subset.

This is the convolutional counterpart to :mod:`src.train`: it uses the same data, seeded
train/validation/test split, small-data transfer-learning setup, and evaluation metrics.

Run from ``software-solution/ai``::

    python -m src.train_resnet50 --epochs 15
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
from torchvision.models import ResNet50_Weights, resnet50

from src.data import CLASSES, MammogramDataset, Record, load_records, stratified_split

WEIGHTS = ResNet50_Weights.DEFAULT
CHECKPOINT = f"torchvision/resnet50-{WEIGHTS.name}"
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)

ARTIFACT_DIR = Path(__file__).resolve().parent.parent / "artifacts"
WEIGHTS_PATH = ARTIFACT_DIR / "resnet50_dmid.pt"
METRICS_PATH = ARTIFACT_DIR / "metrics_resnet50.json"

SEED = 42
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


def build_model(trainable_layers: int = 1) -> nn.Module:
    """Load ImageNet-pretrained ResNet-50; fine-tune its top layers and binary head."""
    if not 1 <= trainable_layers <= 4:
        raise ValueError("trainable_layers must be between 1 and 4")

    model = resnet50(weights=WEIGHTS)
    for parameter in model.parameters():
        parameter.requires_grad = False

    feature_layers = (model.layer1, model.layer2, model.layer3, model.layer4)
    for layer in feature_layers[4 - trainable_layers :]:
        for parameter in layer.parameters():
            parameter.requires_grad = True

    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    return model


def evaluate(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[Metrics, np.ndarray]:
    """Compute the stage 2 metrics and confusion matrix for a data split."""
    model.eval()
    probabilities: list[float] = []
    predictions: list[int] = []
    targets: list[int] = []

    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device))
            probability = torch.softmax(logits, dim=1)[:, POSITIVE_INDEX]
            probabilities.extend(probability.cpu().tolist())
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
            targets.extend(labels.tolist())

    metrics = Metrics(
        accuracy=accuracy_score(targets, predictions),
        precision=precision_score(targets, predictions, pos_label=POSITIVE_INDEX, zero_division=0),
        recall=recall_score(targets, predictions, pos_label=POSITIVE_INDEX, zero_division=0),
        f1=f1_score(targets, predictions, pos_label=POSITIVE_INDEX, zero_division=0),
        # A single-class split makes AUC undefined; use chance-level AUC rather than failing.
        roc_auc=roc_auc_score(targets, probabilities) if len(set(targets)) > 1 else 0.5,
    )
    matrix = confusion_matrix(targets, predictions, labels=list(range(len(CLASSES))))
    return metrics, matrix


def _loader(records: list[Record], train: bool, batch_size: int) -> DataLoader:
    dataset = MammogramDataset(records, train=train, mean=IMAGE_MEAN, std=IMAGE_STD)
    return DataLoader(dataset, batch_size=batch_size, shuffle=train)


def train(
    epochs: int = 15,
    batch_size: int = 8,
    learning_rate: float = 3e-5,
    trainable_layers: int = 1,
) -> dict:
    """Train, select the best validation checkpoint, and evaluate on the held-out test split."""
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")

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

    model = build_model(trainable_layers).to(device)
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    total = sum(parameter.numel() for parameter in model.parameters())
    print(f"training {trainable:,} of {total:,} parameters ({trainable / total:.1%})")

    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=learning_rate,
        weight_decay=0.01,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    history = []
    best_auc = -1.0
    ARTIFACT_DIR.mkdir(exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        # Keep pretrained, frozen BatchNorm statistics stable on the small training split.
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d) and not any(
                parameter.requires_grad for parameter in module.parameters()
            ):
                module.eval()

        running = 0.0
        for images, labels in train_loader:
            optimizer.zero_grad()
            logits = model(images.to(device))
            loss = criterion(logits, labels.to(device))
            loss.backward()
            optimizer.step()
            running += loss.item() * len(labels)
        scheduler.step()

        train_loss = running / len(train_loader.dataset)
        val_metrics, _ = evaluate(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": train_loss, **asdict(val_metrics)})
        print(f"epoch {epoch:2}/{epochs}  loss {train_loss:.4f}  val {val_metrics}")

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
        "trainable_layers": trainable_layers,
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
    parser.add_argument("--trainable-layers", type=int, default=1)
    args = parser.parse_args()
    train(args.epochs, args.batch_size, args.learning_rate, args.trainable_layers)


if __name__ == "__main__":
    main()
