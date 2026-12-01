"""Where the data lives -- resolved once, overridable by environment variable.

Development happens on a laptop where the images are fetched per file into the repository's own
``data/`` tree; training happens on a cluster node where the full dataset is already unpacked
somewhere else entirely, typically on scratch rather than in a home directory. Hard-coding either
layout breaks the other, so every path is a function of a small number of environment variables
with repository-relative defaults.

=============================  ===========================================================
Variable                       What it points at
=============================  ===========================================================
``MIRPR_DATA_DIR``             the data root (default: ``software-solution/ai/data``)
``MIRPR_RDBMC_DIR``            RDBMC's own directory, holding ``metadata.csv`` and ``pngs/``
``MIRPR_RDBMC_PNG_DIR``        the 2D mammogram PNGs, if not ``<RDBMC_DIR>/pngs``
``MIRPR_RABMC_DIR``            the adipose collection's directory
``MIRPR_CACHE_DIR``            preprocessed images (default: ``<DATA_DIR>/processed``)
``MIRPR_ARTIFACT_DIR``         metrics and checkpoints (default: ``ai/artifacts``)
=============================  ===========================================================

On a cluster node where the dataset was unzipped to scratch, that is usually just::

    export MIRPR_RDBMC_DIR=/scratch/$USER/rdbmc
    export MIRPR_CACHE_DIR=/scratch/$USER/mirpr-cache

Unzipping the published archive gives a top-level ``RDBMC/`` directory containing ``pngs/`` and
``metadata.csv``, so ``MIRPR_RDBMC_DIR`` should point at that inner directory, not at its parent.
:func:`describe` prints what resolved and whether it exists, which is the first thing to run on a
new machine.
"""

import os
from pathlib import Path

_AI_ROOT = Path(__file__).resolve().parent.parent


def _from_env(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else default


def data_dir() -> Path:
    return _from_env("MIRPR_DATA_DIR", _AI_ROOT / "data")


def rdbmc_dir() -> Path:
    """The dense collection's directory."""
    return _from_env("MIRPR_RDBMC_DIR", data_dir() / "raw" / "rdbmc")


def rabmc_dir() -> Path:
    """The adipose collection's directory."""
    return _from_env("MIRPR_RABMC_DIR", data_dir() / "raw" / "rabmc")


def rdbmc_png_dir() -> Path:
    """The 2D mammogram PNGs of the dense collection.

    Separate from :func:`rdbmc_dir` because the published archive nests them under ``pngs/`` but a
    node may have them extracted flat, or only the needed subset copied in.
    """
    return _from_env("MIRPR_RDBMC_PNG_DIR", rdbmc_dir() / "pngs")


def rdbmc_metadata() -> Path:
    return rdbmc_dir() / "metadata.csv"


def rdbmc_image_index() -> Path:
    return rdbmc_dir() / "image_types.csv"


def rabmc_metadata() -> Path:
    return rabmc_dir() / "metadata_sheet.csv"


def cache_dir() -> Path:
    """Preprocessed images. Cheap to regenerate, so scratch is a fine home for it."""
    return _from_env("MIRPR_CACHE_DIR", data_dir() / "processed")


def artifact_dir() -> Path:
    """Metrics and checkpoints. Should *not* be scratch -- these are the reported results."""
    return _from_env("MIRPR_ARTIFACT_DIR", _AI_ROOT / "artifacts")


def figure_dir() -> Path:
    """Rendered figures for the report. Committed: they hold metrics, never patient pixels."""
    return _from_env("MIRPR_FIGURE_DIR", _AI_ROOT.parent.parent / "documentation" / "figures")


def describe() -> str:
    """Every resolved path and whether it exists. Run this first on a new machine."""
    entries = {
        "data_dir": data_dir(),
        "rdbmc_dir": rdbmc_dir(),
        "rdbmc_metadata": rdbmc_metadata(),
        "rdbmc_image_index": rdbmc_image_index(),
        "rdbmc_png_dir": rdbmc_png_dir(),
        "rabmc_dir": rabmc_dir(),
        "rabmc_metadata": rabmc_metadata(),
        "cache_dir": cache_dir(),
        "artifact_dir": artifact_dir(),
        "figure_dir": figure_dir(),
    }
    lines = []
    for name, path in entries.items():
        if path.is_dir():
            count = sum(1 for _ in path.glob("*"))
            state = f"dir, {count} entries"
        elif path.is_file():
            state = f"file, {path.stat().st_size / 1024:.0f} KiB"
        else:
            state = "MISSING"
        lines.append(f"  {name:20} {state:22} {path}")
    return "resolved paths:\n" + "\n".join(lines)


if __name__ == "__main__":
    print(describe())
