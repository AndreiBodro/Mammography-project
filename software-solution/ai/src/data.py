"""Dataset and splits for the stage 2 mammogram classifier."""

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
IMAGE_DIR = DATA_DIR / "images"
LABELS_CSV = DATA_DIR / "labels.csv"

CLASSES = ("normal", "abnormal")
CLASS_TO_INDEX = {name: index for index, name in enumerate(CLASSES)}

# The model input size; images are stored at 512px to leave room for random cropping.
INPUT_SIZE = 224

SEED = 42

# ViT checkpoints published by Google expect inputs centred on 0.5 rather than ImageNet statistics.
_MEAN = (0.5, 0.5, 0.5)
_STD = (0.5, 0.5, 0.5)


@dataclass(frozen=True)
class Record:
    """One image and its binary label. Findings are collapsed to image level."""

    image_id: str
    label: str

    @property
    def target(self) -> int:
        return CLASS_TO_INDEX[self.label]


def load_records(path: Path = LABELS_CSV) -> list[Record]:
    """Read ``labels.csv`` and de-duplicate it to one record per image."""
    seen: dict[str, str] = {}
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            seen[row["image_id"]] = row["label"]
    return [Record(image_id, label) for image_id, label in sorted(seen.items())]


def stratified_split(
    records: list[Record],
    fractions: tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = SEED,
) -> tuple[list[Record], list[Record], list[Record]]:
    """Split into train/val/test keeping the class ratio of the full set in each part.

    Splitting per class rather than globally matters at this size: a random split of 180 images can
    easily leave one class badly under-represented in the 27-image test set.
    """
    generator = torch.Generator().manual_seed(seed)
    by_class: dict[str, list[Record]] = defaultdict(list)
    for record in records:
        by_class[record.label].append(record)

    parts: tuple[list[Record], list[Record], list[Record]] = ([], [], [])
    for label in sorted(by_class):
        group = by_class[label]
        order = torch.randperm(len(group), generator=generator).tolist()
        shuffled = [group[index] for index in order]

        n_train = round(len(shuffled) * fractions[0])
        n_val = round(len(shuffled) * fractions[1])
        parts[0].extend(shuffled[:n_train])
        parts[1].extend(shuffled[n_train : n_train + n_val])
        parts[2].extend(shuffled[n_train + n_val :])

    return parts


def build_transforms(
    train: bool,
    mean: tuple[float, float, float] = _MEAN,
    std: tuple[float, float, float] = _STD,
) -> transforms.Compose:
    """Augmentation for training, a deterministic resize for evaluation.

    Horizontal flipping is safe here because left and right breasts are already mirror images of
    one another in this dataset, so a flipped mammogram is still a plausible mammogram. Rotation is
    kept small since views are acquired at standard angles.
    """
    if train:
        steps: list[transforms.Transform] = [
            transforms.RandomResizedCrop(INPUT_SIZE, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
        ]
    else:
        steps = [transforms.Resize((INPUT_SIZE, INPUT_SIZE))]

    # Grayscale is expanded to three channels for the pretrained image classifiers.
    steps += [
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ]
    return transforms.Compose(steps)


class MammogramDataset(Dataset):
    """Serves the stored PNGs with their binary label."""

    def __init__(
        self,
        records: list[Record],
        train: bool,
        image_dir: Path = IMAGE_DIR,
        mean: tuple[float, float, float] = _MEAN,
        std: tuple[float, float, float] = _STD,
    ) -> None:
        self.records = records
        self.image_dir = image_dir
        self.transform = build_transforms(train, mean=mean, std=std)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        record = self.records[index]
        with Image.open(self.image_dir / f"{record.image_id}.png") as image:
            tensor = self.transform(image.convert("L"))
        return tensor, record.target
