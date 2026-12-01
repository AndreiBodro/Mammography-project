"""Loading and preprocessing the dense collection's 2D mammograms.

Four decisions here, each of which changes what the model can see.

**Laterality is standardised, not augmented away.** A left and a right mammogram are mirror images,
so without normalisation a model must learn every feature twice. More importantly for *this* task,
the axilla sits on the chest-wall side of an MLO view, and which image edge that is depends on the
breast. :func:`standardise_laterality` flips right breasts so the chest wall is always on the left,
which puts the axilla in a consistent place. Note this makes a horizontal-flip augmentation
counterproductive -- it would undo the normalisation -- which is the opposite of the stage-2 DMID
pipeline, where flipping was safe because nothing depended on anatomical side.

**The background is cropped away.** A mammogram is mostly black air. Cropping to the breast's
bounding box before resizing means the tissue keeps a far larger share of the output pixels, which
matters when the informative structure is a few millimetres of nodal cortex.

**Intensity is windowed on percentiles.** These PNGs are 8-bit already, but their useful dynamic
range is narrow and varies between acquisitions; a plain resize leaves the tissue washed out. The
1st/99th percentile window is the same recipe the stage-2 pipeline used on DMID TIFFs, kept for
comparability.

**Resolution is a deliberate compromise.** Section 5.1 of the research review is right that 224px
destroys the cortical-thickening signal: these images are ~3300x4100, so 224px is a ~15x
reduction. But the cohort is 114 breasts and there is no GPU on this machine, so full-resolution
training is not available. The compromise is to cache at :data:`CACHE_SIZE` and let the model
consume :data:`INPUT_SIZE`, so raising the input resolution later costs a re-read rather than a
re-download.
"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from src import paths
from src.schema import BreastRecord

# These are large single-channel images, not a decompression bomb.
Image.MAX_IMAGE_PIXELS = None

def png_dir() -> Path:
    """Where the source mammograms are; set ``MIRPR_RDBMC_PNG_DIR`` on a cluster node."""
    return paths.rdbmc_png_dir()


def cache_root() -> Path:
    """Where preprocessed images are cached; set ``MIRPR_CACHE_DIR``."""
    return paths.cache_dir() / "rdbmc"

#: Side of the square cached, preprocessed image. Large enough that the model input can be raised
#: without re-reading the originals, small enough that 494 of them fit in a few hundred megabytes.
CACHE_SIZE = 1024

#: What the model actually consumes. 384 rather than 224: still a heavy reduction, but it roughly
#: triples the linear resolution of the tissue over the stage-2 setup at a tolerable CPU cost.
INPUT_SIZE = 384

#: Resampling filters for the downsample from the ~3300x4100 original to the cache.
#:
#: This matters for noise, not for sharpness. Going from 4100px to 1024px throws away three
#: quarters of the linear resolution, and how the discarded detail is folded back in is the filter's
#: choice. ``lanczos`` has a windowed-sinc kernel with negative lobes: it preserves the most
#: high-frequency contrast, and the price is ringing -- a bright overshoot and a dark undershoot --
#: at every strong edge, which in a mammogram means the skin line and the pectoral border. Grad-CAM
#: overlays showed exactly those artefacts. ``bicubic`` has smaller negative lobes, ``bilinear``
#: none, and ``box`` is a plain area average, which is the only one of the four that cannot
#: introduce an overshoot at all. Quantised and compared in :mod:`src.resample_probe`.
RESAMPLE = {
    "lanczos": Image.Resampling.LANCZOS,
    "bicubic": Image.Resampling.BICUBIC,
    "bilinear": Image.Resampling.BILINEAR,
    "box": Image.Resampling.BOX,
}

#: The filter the adopted pipeline uses. Kept as the default so the existing cache stays valid and
#: every committed number reproduces bit-identically; an arm is selected explicitly.
DEFAULT_RESAMPLE = "lanczos"

#: Filters for the second resize, cache -> model input, done by torchvision on a PIL image.
INPUT_RESAMPLE = {
    "bilinear": transforms.InterpolationMode.BILINEAR,
    "bicubic": transforms.InterpolationMode.BICUBIC,
    "lanczos": transforms.InterpolationMode.LANCZOS,
    "nearest": transforms.InterpolationMode.NEAREST,
}

#: What the adopted pipeline uses for cache -> input. Also the torchvision default.
DEFAULT_INPUT_RESAMPLE = "bilinear"

#: Percentiles for intensity windowing.
WINDOW = (1.0, 99.0)

#: Fraction of the maximum intensity above which a pixel counts as tissue rather than air.
TISSUE_THRESHOLD = 0.06

#: ImageNet statistics, for the CNN backbones. ViT checkpoints want 0.5-centred inputs instead.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_grayscale(path: Path) -> np.ndarray:
    """One mammogram as a 2D float array in ``[0, 1]``.

    The published PNGs are RGBA holding a grey image -- verified over a sample of six: every one had
    exactly zero pixels where the channels differed, so there is no burned-in colour annotation to
    preserve or remove. The alpha channel is dropped and the colour channels collapsed.
    """
    with Image.open(path) as image:
        array = np.asarray(image.convert("L")).astype(np.float32)
    return array / 255.0


def window(array: np.ndarray, percentiles: tuple[float, float] = WINDOW) -> np.ndarray:
    """Rescale intensities onto the given percentile range, clipped to ``[0, 1]``."""
    low, high = np.percentile(array, percentiles)
    if high <= low:
        low, high = float(array.min()), float(array.max())
        if high <= low:
            return np.zeros_like(array)
    return np.clip((array - low) / (high - low), 0.0, 1.0)


def tissue_bbox(array: np.ndarray, threshold: float = TISSUE_THRESHOLD) -> tuple[int, int, int, int]:
    """Bounding box ``(top, left, bottom, right)`` of the breast within the frame.

    Thresholding is enough here: a mammogram's background is near-zero and the breast is a single
    connected bright region, so there is nothing for a smarter segmentation to add. Returns the full
    frame if the threshold finds nothing, rather than an empty crop.
    """
    mask = array > threshold
    rows = np.flatnonzero(mask.any(axis=1))
    columns = np.flatnonzero(mask.any(axis=0))
    if rows.size == 0 or columns.size == 0:
        return 0, 0, array.shape[0], array.shape[1]
    return int(rows[0]), int(columns[0]), int(rows[-1]) + 1, int(columns[-1]) + 1


def chest_wall_on_left(array: np.ndarray) -> bool:
    """Whether the chest wall is on the image's left edge, read from the pixels.

    In both CC and MLO projections the breast is thickest at the chest wall and tapers towards the
    nipple, so the half carrying more summed intensity is the chest-wall half.

    RDBMC's convention, measured rather than assumed: **the chest wall lies against the image edge
    matching the breast side** -- a left breast's tissue is flush with column 0, a right breast's
    with the final column. Checked on 16 images spanning both sides and both views, this heuristic
    agreed with the ``L``/``R`` token in the filename **16/16**. The token is still preferred by
    :func:`standardise_laterality`, since metadata beats an intensity guess; this function is the
    fallback and the cross-check.
    """
    midpoint = array.shape[1] // 2
    return float(array[:, :midpoint].sum()) >= float(array[:, midpoint:].sum())


def standardise_laterality(array: np.ndarray, side: str | None = None) -> np.ndarray:
    """Mirror the image if needed so the chest wall -- and so the axilla -- is on the left.

    ``side`` is the ``L``/``R`` token from the filename and is used when supplied, because it is
    recorded metadata rather than an inference. Without it the orientation is read from the pixels
    by :func:`chest_wall_on_left`.

    See the module docstring: this normalisation is why horizontal-flip augmentation must *not* be
    used in this pipeline.
    """
    if side is not None:
        already_left = side.upper() == "L"
    else:
        already_left = chest_wall_on_left(array)
    return array if already_left else np.ascontiguousarray(array[:, ::-1])


def side_from_basename(basename: str) -> str | None:
    """The ``L``/``R`` token of a ``{patient}_{session}_{class}_{side}_{view}_{type}`` basename."""
    parts = basename.split("_")
    return parts[3] if len(parts) > 3 and parts[3] in ("L", "R") else None


def preprocess(
    path: Path, size: int = CACHE_SIZE, resample: str = DEFAULT_RESAMPLE
) -> np.ndarray:
    """The full pipeline: load, window, crop to tissue, standardise side, resize to a square.

    The aspect ratio is not preserved. That is deliberate and matches the stage-2 convention, so the
    two pipelines stay comparable; a square input also keeps the whole breast in frame rather than
    letterboxing it with the air that was just cropped away.

    Cropping precedes the mirror so that the flip operates on the breast, not on the frame: the
    original images pad the non-chest-wall side with a variable amount of air, so flipping first
    would leave the chest wall at a different column in every image.
    """
    array = window(load_grayscale(path))
    top, left, bottom, right = tissue_bbox(array)
    array = array[top:bottom, left:right]
    array = standardise_laterality(array, side=side_from_basename(Path(path).stem))
    as_image = Image.fromarray((array * 255).astype(np.uint8), mode="L")
    return np.asarray(as_image.resize((size, size), RESAMPLE[resample]))


def cache_variant(size: int, resample: str = DEFAULT_RESAMPLE) -> str:
    """The cache subdirectory for one ``(size, filter)`` pair.

    The default filter keeps the bare ``{size}`` name, so the 210 MB cache already on the cluster
    stays valid and the committed runs reproduce from it unchanged. Only an arm gets a suffix.
    """
    return f"{size}" if resample == DEFAULT_RESAMPLE else f"{size}-{resample}"


def cache_path(
    basename: str, size: int = CACHE_SIZE, resample: str = DEFAULT_RESAMPLE
) -> Path:
    return cache_root() / cache_variant(size, resample) / f"{basename}.png"


def build_cache(
    basenames: list[str],
    size: int = CACHE_SIZE,
    overwrite: bool = False,
    resample: str = DEFAULT_RESAMPLE,
) -> dict:
    """Preprocess the named images once and store them, so training does not redo this per epoch.

    Preprocessing a 3300x4100 PNG takes about a second; doing it inside the data loader would
    dominate training time on CPU for no benefit, since the result is deterministic.
    """
    tally = {"written": 0, "skipped": 0, "missing": 0}
    for basename in basenames:
        source = png_dir() / f"{basename}.png"
        target = cache_path(basename, size, resample)
        if not source.exists():
            tally["missing"] += 1
            continue
        if target.exists() and not overwrite:
            tally["skipped"] += 1
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(preprocess(source, size, resample), mode="L").save(target, optimize=True)
        tally["written"] += 1
    return tally


def build_transforms(
    train: bool, size: int = INPUT_SIZE, input_resample: str = DEFAULT_INPUT_RESAMPLE
) -> transforms.Compose:
    """Augmentation for training, a deterministic resize for evaluation.

    **No horizontal flip**, unlike the stage-2 DMID pipeline: :func:`standardise_laterality` has
    already put every breast in the same orientation, and flipping would throw that away. Rotation
    and translation stay small because mammographic positioning is standardised, and the remaining
    augmentations are intensity jitter, which mimics real variation between acquisitions.
    """
    interpolation = INPUT_RESAMPLE[input_resample]
    if train:
        steps: list = [
            transforms.RandomResizedCrop(
                size, scale=(0.85, 1.0), ratio=(0.95, 1.05), interpolation=interpolation
            ),
            transforms.RandomAffine(degrees=8, translate=(0.03, 0.03)),
            transforms.ColorJitter(brightness=0.12, contrast=0.12),
        ]
    else:
        steps = [transforms.Resize((size, size), interpolation=interpolation)]

    # The pretrained backbones expect three channels; a mammogram has one.
    steps += [
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
    return transforms.Compose(steps)


@dataclass(frozen=True)
class ImageItem:
    """One cached image together with the breast it belongs to."""

    basename: str
    record: BreastRecord


class BreastImageDataset(Dataset):
    """Serves cached mammograms with their adenopathy label.

    One item is one *image*, not one breast, so a breast with both CC and MLO views contributes two
    items. That is fine for a plain classifier but means predictions must be pooled back to the
    breast before scoring, and that the grouping key for cross-validation remains the patient --
    never the image. :func:`breast_groups` supplies the keys.
    """

    def __init__(
        self,
        items: list[ImageItem],
        train: bool,
        size: int = INPUT_SIZE,
        cache_size: int = CACHE_SIZE,
        resample: str = DEFAULT_RESAMPLE,
        input_resample: str = DEFAULT_INPUT_RESAMPLE,
    ) -> None:
        if size > cache_size:
            # Upsampling a cached image back above the size it was cached at invents no detail, so a
            # resolution experiment run this way measures nothing. It is a silent failure otherwise:
            # the run completes and the numbers look plausible. Rebuild the cache instead:
            #     python -m src.images --size <cache_size>
            raise ValueError(
                f"input size {size} exceeds the cache size {cache_size}: this would upsample and "
                f"measure nothing. Build the cache at {size}px first "
                f"(python -m src.images --size {size}), then pass --cache-size {size}."
            )
        self.items = items
        self.transform = build_transforms(train, size, input_resample)
        self.cache_size = cache_size
        self.resample = resample

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        item = self.items[index]
        with Image.open(cache_path(item.basename, self.cache_size, self.resample)) as image:
            tensor = self.transform(image.convert("L"))
        target = item.record.adenopathy.target
        if target is None:
            raise ValueError(f"{item.record.breast_id} has no adenopathy label")
        return tensor, target


def breast_groups(items: list[ImageItem]) -> list[str]:
    """The namespaced patient id per item -- the only valid cross-validation grouping key."""
    return [item.record.patient_id for item in items]


def breast_codes(items: list[ImageItem]) -> list[str]:
    """The breast id per item, for pooling image-level predictions back to the breast."""
    return [item.record.breast_id for item in items]


@lru_cache(maxsize=8)
def cached_basenames(size: int = CACHE_SIZE, resample: str = DEFAULT_RESAMPLE) -> frozenset[str]:
    """Which images have already been preprocessed."""
    directory = cache_root() / cache_variant(size, resample)
    if not directory.exists():
        return frozenset()
    return frozenset(path.stem for path in directory.glob("*.png"))


def items_for(
    records: list[BreastRecord], size: int = CACHE_SIZE, resample: str = DEFAULT_RESAMPLE
) -> list[ImageItem]:
    """Pair every cached image with its breast record.

    Only images that are actually on disk are returned, so a partial cache yields a smaller but
    valid dataset rather than failing at the first missing file during training.
    """
    available = cached_basenames(size, resample)
    by_code = {r.breast_id.split("-", 1)[1]: r for r in records if r.collection == "dense"}
    items = []
    for basename in sorted(available):
        code = "_".join(basename.split("_")[:4])
        record = by_code.get(code)
        if record is not None:
            items.append(ImageItem(basename=basename, record=record))
    return items


def main() -> None:
    """Build the preprocessing cache. ``python -m src.images [--size N] [--overwrite]``."""
    import argparse

    parser = argparse.ArgumentParser(description="Preprocess the downloaded mammograms once.")
    parser.add_argument("--size", type=int, default=CACHE_SIZE)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--resample",
        choices=sorted(RESAMPLE),
        default=DEFAULT_RESAMPLE,
        help="filter for the downsample to the cache; non-default filters get their own directory",
    )
    parser.add_argument(
        "--cohort",
        action="store_true",
        help="only the adenopathy cohort's images rather than every downloaded mammogram",
    )
    args = parser.parse_args()

    if args.cohort:
        from src import cohort as cohort_module
        from src import fetch_images

        built = cohort_module.build(label_track="both", collections=("dense",))
        basenames = [i.basename for i in fetch_images.for_codes({r.code for r in built.records})]
    else:
        basenames = sorted(path.stem for path in png_dir().glob("*.png"))

    destination = cache_root() / cache_variant(args.size, args.resample)
    print(
        f"preprocessing {len(basenames)} images at {args.size}px, {args.resample} -> {destination}"
    )
    tally = build_cache(
        basenames, size=args.size, overwrite=args.overwrite, resample=args.resample
    )
    print(f"cache: {tally}")


if __name__ == "__main__":
    main()
