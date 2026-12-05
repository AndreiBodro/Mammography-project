"""Fetch the tomosynthesis previews, which are all of the tomosynthesis that can be read.

The stage-5 audit put tomosynthesis at the top of the queue: 86 of the 114 cohort breasts have
exactly one 2D view, and 113 of them have a tomosynthesis reconstruction, with 79 of the
single-view breasts gaining a second view from it. This module exists because probing the files
turned that from a data problem into a format problem.

**What a TR or TP file actually contains.** The published DICOMs are Hologic Selenia Dimensions
originals. Their standard ``PixelData`` (7FE0,0010) holds a single **425 x 266** image, which is
the scanner's low-resolution preview. The reconstruction itself, 39 to 79 slices depending on
breast thickness, lives in the private block ``(7E01,1010)`` as a Hologic ``GITT``/``HLXS``
container, which is a proprietary lossy format with no open decoder. ``ImagesInAcquisition`` names
the slice count that is in there but unreachable. Five files from five patients were checked and
all five are the same, so this is the collection's format and not one bad export.

So the choice is not "2D mammogram against tomosynthesis". It is "nothing" against a 425 x 266
preview, next to 2D mammograms the pipeline reads at 3328 x 4096. The preview is a legible
mammogram and, for a breast with only an MLO acquisition, it is a genuine second projection. It is
also about one eighth of the linear resolution, and this project has measured that resolution
matters: 384px scored 0.055 below 768px. Expect it to behave like a very small image, because that
is what it is.

The DICOM is deleted as soon as its preview is extracted. Keeping 4 GB of volumes whose pixels
cannot be decoded, to retain 217 thumbnails, would be pointless.

    python -m src.fetch_tomo --cohort          # reconstructions for the cohort's breasts
    python -m src.fetch_tomo --cohort --kind projection
"""

import argparse
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pydicom
from PIL import Image

from src import cohort as cohort_module
from src import fetch, fetch_images, paths

RECONSTRUCTION = "Tomosynthesis Reconstruction"
PROJECTION = "Tomosynthesis Projection"
KINDS = {"reconstruction": RECONSTRUCTION, "projection": PROJECTION}

#: Hologic's private block, holding the slices this module cannot read.
PRIVATE_BLOCK = (0x7E01, 0x1010)

#: 10 bits stored, so the preview's full scale is 0 to 1023. Mapped linearly onto 8 bits with no
#: windowing: :func:`src.images.window` does the percentile window later, exactly as it does for
#: the published 2D PNGs, and windowing twice would not be comparable.
FULL_SCALE = 1023.0


@dataclass(frozen=True)
class Preview:
    """One extracted preview and what it cost."""

    basename: str
    rows: int
    columns: int
    slices: int | None
    megabytes: float


def scratch_dir() -> Path:
    """Where a DICOM lands before its preview is taken and the file is deleted."""
    return paths.rdbmc_dir() / ".tomo_tmp"


def dataset_path(ref: fetch_images.ImageRef) -> str:
    """Where this acquisition lives inside the Kaggle dataset."""
    patient, session = ref.patient_session.split("_")
    return f"img/{patient}/{session}/{ref.basename}.dcm"


def tomo_refs(kind: str = RECONSTRUCTION, codes: set[str] | None = None) -> list:
    """Every published acquisition of one tomosynthesis kind, optionally for given breasts."""
    refs = [image for image in fetch_images.available_images() if image.kind == kind]
    if codes is not None:
        refs = [image for image in refs if image.breast_code in codes]
    return refs


def extract_preview(dicom_path: Path, target: Path) -> Preview:
    """Write the standard-tag preview as an 8-bit PNG beside the published 2D mammograms."""
    with pydicom.dcmread(dicom_path) as dataset:
        array = dataset.pixel_array.astype(np.float32)
        slices = dataset.get("ImagesInAcquisition")
        scaled = np.clip(array / FULL_SCALE, 0.0, 1.0)
        target.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray((scaled * 255).astype(np.uint8), mode="L").save(target, optimize=True)
        return Preview(
            basename=target.stem,
            rows=int(dataset.Rows),
            columns=int(dataset.Columns),
            slices=int(slices) if slices is not None else None,
            megabytes=dicom_path.stat().st_size / 1e6,
        )


def fetch_one(ref: fetch_images.ImageRef) -> Preview | None:
    """Fetch one acquisition, keep its preview, delete the DICOM. Idempotent."""
    target = fetch_images.png_dir() / f"{ref.basename}.png"
    if target.exists() and target.stat().st_size > 0:
        return None

    workspace = scratch_dir() / ref.basename
    shutil.rmtree(workspace, ignore_errors=True)
    try:
        resolved = Path(fetch.download("dense", path=dataset_path(ref), out=workspace))
        source = resolved if resolved.is_file() else next(resolved.rglob("*.dcm"))
        return extract_preview(source, target)
    finally:
        shutil.rmtree(workspace, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", action="store_true", help="only the adenopathy cohort")
    parser.add_argument("--kind", choices=sorted(KINDS), default="reconstruction")
    parser.add_argument("--limit", type=int, default=0, help="stop after N, for a dry run")
    args = parser.parse_args()

    codes = None
    if args.cohort:
        built = cohort_module.build(label_track="both", collections=("dense",))
        codes = {record.breast_id.split("-", 1)[1] for record in built.records}
        print(f"{len(built)} cohort breasts")

    refs = tomo_refs(KINDS[args.kind], codes)
    if args.limit:
        refs = refs[: args.limit]
    print(f"{len(refs)} {args.kind} acquisitions to consider")

    fetched, skipped, failed, downloaded_mb = 0, 0, 0, 0.0
    shapes: set[tuple[int, int]] = set()
    for index, ref in enumerate(refs, start=1):
        try:
            preview = fetch_one(ref)
        except Exception as exc:  # noqa: BLE001 - one bad file must not discard a long job
            failed += 1
            print(f"  [{index}/{len(refs)}] {ref.basename} FAILED {type(exc).__name__}: {exc}")
            continue
        if preview is None:
            skipped += 1
            continue
        fetched += 1
        downloaded_mb += preview.megabytes
        shapes.add((preview.rows, preview.columns))
        if fetched % 25 == 0 or index == len(refs):
            print(
                f"  [{index}/{len(refs)}] {fetched} previews, {skipped} already here, "
                f"{downloaded_mb / 1000:.1f} GB downloaded and discarded"
            )

    print(
        f"\n{fetched} new, {skipped} already present, {failed} failed.  "
        f"{downloaded_mb / 1000:.2f} GB of DICOM read and deleted.\n"
        f"preview sizes seen: {sorted(shapes)}"
    )
    shutil.rmtree(scratch_dir(), ignore_errors=True)


if __name__ == "__main__":
    main()
