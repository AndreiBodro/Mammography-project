"""Fetch the 2D mammograms of the dense collection, one file at a time.

RDBMC is 51 GB because most of it is tomosynthesis: of 2246 published images, 877 are tomosynthesis
projections and 875 reconstructions, leaving only **494 actual 2D mammograms**. Those 494 are what
a 2D classifier trains on, and they come to about 3 GB -- so the whole dataset is never downloaded.

``image_types.csv`` is the index that makes this possible. It is a cross-tab: three header rows give
the side, view and type of each column, and each data row is one ``{patient}_{session}``. A cell
holds the basename of the image at that (side, view, type) coordinate, or is blank if the patient
has no such acquisition. :func:`available_images` inverts it into a flat lookup.

One property of the collection shapes the modelling: **445 of the 494 mammograms are MLO and only
47 are CC.** That is convenient rather than limiting. Axillary nodes project into the field of view
on the MLO view, which is why Abel et al. 2022 used MLO exclusively and never tested CC, so an
MLO-dominated collection suits a task about the axilla. It does mean a multi-view model has little
to work with: 86 of the 114 labelled cohort breasts have exactly one 2D view.

Run as a script::

    python -m src.fetch_images              # all 494 dense 2D mammograms (~3 GB)
    python -m src.fetch_images --cohort     # only the adenopathy cohort's 142 images (~0.9 GB)
"""

import argparse
import csv
import shutil
from dataclasses import dataclass
from pathlib import Path

from src import fetch, paths


def image_index() -> Path:
    return paths.rdbmc_image_index()


def png_dir() -> Path:
    return paths.rdbmc_png_dir()

#: Staging area for per-file downloads. kagglehub refuses a non-empty ``output_dir``, so each file
#: is fetched into its own scratch directory and then moved to its final name.
def tmp_dir() -> Path:
    return paths.rdbmc_dir() / ".fetch_tmp"

MAMMOGRAPHY = "Mammography"


@dataclass(frozen=True)
class ImageRef:
    """One published image and the breast it belongs to."""

    basename: str
    patient_session: str
    side: str
    view: str
    kind: str

    @property
    def dataset_path(self) -> str:
        """Where the PNG lives inside the Kaggle dataset."""
        return f"pngs/{self.basename}.png"

    @property
    def filename(self) -> str:
        return f"{self.basename}.png"

    @property
    def breast_code(self) -> str:
        """The ``Code`` this image belongs to, e.g. ``0002_1_M_L``.

        Recovered from the basename rather than rebuilt, because the basename carries the class
        token and the index row key does not.
        """
        return "_".join(self.basename.split("_")[:4])


def available_images(index_path: Path | None = None) -> list[ImageRef]:
    """Flatten ``image_types.csv`` into one entry per published image."""
    rows = list(csv.reader((index_path or image_index()).open(encoding="utf-8")))
    sides, views, kinds = rows[0], rows[1], rows[2]

    found = []
    for row in rows[3:]:
        if not row or not row[0].strip():
            continue
        patient_session = row[0].strip()
        for column in range(1, min(len(row), len(sides))):
            basename = row[column].strip()
            if not basename:
                continue
            found.append(
                ImageRef(
                    basename=basename,
                    patient_session=patient_session,
                    side=sides[column],
                    view=views[column],
                    kind=kinds[column],
                )
            )
    return found


def mammograms(index_path: Path | None = None) -> list[ImageRef]:
    """Only the 2D mammograms -- not the tomosynthesis projections or reconstructions."""
    return [image for image in available_images(index_path) if image.kind == MAMMOGRAPHY]


def for_codes(codes: set[str], index_path: Path | None = None) -> list[ImageRef]:
    """The 2D mammograms belonging to the given breast codes."""
    return [image for image in mammograms(index_path) if image.breast_code in codes]


def fetch_one(image: ImageRef, dest_dir: Path | None = None) -> tuple[Path, bool]:
    """Fetch one PNG unless it is already on disk. Returns ``(path, downloaded)``.

    Idempotent, because this is a long job that will be interrupted: a re-run skips what it already
    has rather than starting over.
    """
    dest_dir = dest_dir or png_dir()
    target = dest_dir / image.filename
    if target.exists() and target.stat().st_size > 0:
        return target, False

    scratch = tmp_dir() / image.basename
    if scratch.exists():
        shutil.rmtree(scratch, ignore_errors=True)

    resolved = Path(fetch.download("dense", path=image.dataset_path, out=scratch))
    source = resolved if resolved.is_file() else next(resolved.rglob("*.png"))

    dest_dir.mkdir(parents=True, exist_ok=True)
    shutil.move(str(source), str(target))
    shutil.rmtree(scratch, ignore_errors=True)
    return target, True


def fetch_all(images: list[ImageRef], dest_dir: Path | None = None) -> dict[str, int]:
    """Fetch every image, reporting progress and surviving individual failures.

    A single 404 or a token that expired mid-run should not discard the work already done, so
    failures are counted and listed at the end rather than raised.
    """
    dest_dir = dest_dir or png_dir()
    dest_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir().mkdir(parents=True, exist_ok=True)

    tally = {"downloaded": 0, "skipped": 0, "failed": 0}
    failures = []
    total = len(images)

    for position, image in enumerate(images, start=1):
        try:
            path, downloaded = fetch_one(image, dest_dir)
            tally["downloaded" if downloaded else "skipped"] += 1
            if downloaded:
                size = path.stat().st_size / 1024 / 1024
                print(f"[{position}/{total}] {image.filename}  {size:.1f} MB", flush=True)
        except Exception as error:  # noqa: BLE001 - one bad file must not end the run
            tally["failed"] += 1
            failures.append((image.filename, f"{type(error).__name__}: {error}"))
            print(f"[{position}/{total}] FAILED {image.filename}: {error}", flush=True)

    shutil.rmtree(tmp_dir(), ignore_errors=True)
    print(f"\ndone: {tally}", flush=True)
    for name, reason in failures:
        print(f"  failed: {name}  {reason}", flush=True)
    return tally


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cohort",
        action="store_true",
        help="restrict to the adenopathy cohort's breasts instead of all dense 2D mammograms",
    )
    parser.add_argument("--label-track", default="both")
    args = parser.parse_args()

    if args.cohort:
        from src import cohort as cohort_module

        built = cohort_module.build(label_track=args.label_track, collections=("dense",))
        images = for_codes({r.code for r in built.records})
        print(f"cohort: {len(built)} breasts -> {len(images)} 2D mammograms")
    else:
        images = mammograms()
        print(f"all dense 2D mammograms: {len(images)}")

    expiry = fetch.token_expiry()
    if expiry:
        print(f"Kaggle token expires at {expiry.isoformat()}")
    print(f"destination: {png_dir()}")
    fetch_all(images)


if __name__ == "__main__":
    main()
