"""Fetch the slice of DMID used for stage 2 and convert it to a training-ready form.

The published TIFFs are high-resolution and uncompressed (~10.5 MB each, ~5.2 GB in total), which is
far more than a small-data experiment needs. This module therefore downloads only a stratified
sample, rescales it to a manageable resolution and writes 8-bit PNGs plus a label table. The PNGs
are small enough to commit, so the data actually used for the experiment lives with the code.

Run as a script::

    python -m src.download --count 180
"""

import argparse
import csv
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download, list_repo_files
from PIL import Image

from src.metadata import Finding, image_labels, load_findings

REPO_ID = "MyTwinLab/DMID_Breast_Cancer_Mammography_Dataset"
REPO_TYPE = "dataset"

METADATA_FILE = "Metadata.xlsx"
IMAGE_DIR = "TIFF Images/TIFF Images"
MASK_DIR = "ROI Masks/ROI Masks"

# Stored larger than the 224px the model consumes, to leave room for random-crop augmentation.
STORED_SIZE = 512

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_DIR = DATA_DIR / "raw"
IMAGE_OUT = DATA_DIR / "images"
LABELS_CSV = DATA_DIR / "labels.csv"

SEED = 42


@dataclass(frozen=True)
class Sample:
    image_id: str
    label: str
    source_width: int
    source_height: int


def _fetch(filename: str) -> Path:
    return Path(
        hf_hub_download(
            repo_id=REPO_ID, repo_type=REPO_TYPE, filename=filename, local_dir=str(RAW_DIR)
        )
    )


def available_image_ids() -> set[str]:
    """Image ids that actually have a published TIFF.

    The metadata sheet references more images than the repository ships, so the usable set is the
    intersection of the two.
    """
    prefix = f"{IMAGE_DIR}/"
    return {
        Path(name).stem
        for name in list_repo_files(REPO_ID, repo_type=REPO_TYPE)
        if name.startswith(prefix) and name.lower().endswith((".tif", ".tiff"))
    }


def stratified_sample(labels: dict[str, str], count: int, seed: int = SEED) -> list[str]:
    """Pick ``count`` image ids split as evenly as possible between the two classes."""
    rng = random.Random(seed)
    by_class: dict[str, list[str]] = {}
    for image_id, label in sorted(labels.items()):
        by_class.setdefault(label, []).append(image_id)

    per_class = count // len(by_class)
    picked = []
    for label in sorted(by_class):
        pool = by_class[label]
        if len(pool) < per_class:
            raise ValueError(f"class {label!r} has {len(pool)} images, need {per_class}")
        picked.extend(rng.sample(pool, per_class))
    rng.shuffle(picked)
    return picked


def to_png(tiff_path: Path, out_path: Path, size: int = STORED_SIZE) -> tuple[int, int]:
    """Convert one mammogram to a square 8-bit PNG, returning the source dimensions.

    Mammograms are stored with a high bit depth and most of their dynamic range unused, so the
    intensities are rescaled on the 1st/99th percentiles before being reduced to 8 bits; a plain
    cast would wash the tissue out. The aspect ratio is not preserved: the model sees a fixed square
    and the annotation geometry is normalised the same way, so the two stay consistent.
    """
    with Image.open(tiff_path) as image:
        array = np.asarray(image).astype(np.float32)
        source_width, source_height = image.size

    if array.ndim == 3:
        array = array.mean(axis=2)

    low, high = np.percentile(array, (1, 99))
    if high <= low:
        low, high = float(array.min()), float(array.max()) or 1.0
    array = np.clip((array - low) / (high - low), 0, 1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((array * 255).astype(np.uint8), mode="L").resize(
        (size, size), Image.Resampling.LANCZOS
    ).save(out_path, optimize=True)

    return source_width, source_height


def write_labels(samples: list[Sample], findings: list[Finding], path: Path = LABELS_CSV) -> None:
    """Write one row per finding, with the annotation circle normalised to ``[0, 1]``.

    Normalising against the *source* dimensions means the geometry survives the resize, and matches
    the convention the backend API already uses for risk areas.
    """
    by_id = {sample.image_id: sample for sample in samples}
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["image_id", "label", "view", "tissue", "abnormality", "severity", "cx", "cy", "radius"]
        )
        for finding in findings:
            sample = by_id.get(finding.image_id)
            if sample is None:
                continue
            if finding.has_geometry:
                cx = finding.x / sample.source_width
                cy = finding.y / sample.source_height
                radius = finding.radius / max(sample.source_width, sample.source_height)
                geometry = [f"{cx:.6f}", f"{cy:.6f}", f"{radius:.6f}"]
            else:
                geometry = ["", "", ""]
            writer.writerow(
                [
                    finding.image_id,
                    sample.label,
                    finding.view,
                    finding.tissue,
                    finding.abnormality,
                    finding.severity,
                    *geometry,
                ]
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=180, help="images to sample (split by class)")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    print("downloading metadata ...")
    findings = load_findings(_fetch(METADATA_FILE))
    labels = image_labels(findings)
    print(f"  {len(findings)} findings over {len(labels)} referenced images")

    available = available_image_ids()
    usable = {image_id: label for image_id, label in labels.items() if image_id in available}
    print(f"  {len(available)} published TIFFs, {len(usable)} usable after reconciliation")

    picked = stratified_sample(usable, args.count, args.seed)
    print(f"sampling {len(picked)} images ...")

    samples = []
    for index, image_id in enumerate(picked, start=1):
        tiff = _fetch(f"{IMAGE_DIR}/{image_id}.tif")
        width, height = to_png(tiff, IMAGE_OUT / f"{image_id}.png")
        samples.append(Sample(image_id, usable[image_id], width, height))
        tiff.unlink(missing_ok=True)  # the PNG is what we keep; the TIFF is just a staging file
        print(f"  [{index}/{len(picked)}] {image_id} ({usable[image_id]}) {width}x{height}")

    write_labels(samples, findings)
    print(f"\nwrote {len(samples)} images to {IMAGE_OUT} and labels to {LABELS_CSV}")


if __name__ == "__main__":
    main()
