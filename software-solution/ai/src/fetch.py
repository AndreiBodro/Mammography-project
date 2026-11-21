"""Fetching the two Romanian mammography collections from Kaggle.

Neither collection needs to be downloaded whole. Between them they are 112 GB of DICOM and
tomosynthesis volumes, while the cohort we actually train on is a few hundred 2D mammograms. So
this module fetches **per file**, driven by the cohort list.

Two access tiers, established by testing the API rather than assumed:

*Root-level files need no credentials.* RDBMC's ``metadata.csv``, ``image_counts.csv``,
``image_types.csv`` and ``README.md`` are served straight from
``/api/v1/datasets/download/{owner}/{slug}/{filename}``. That is enough to build and validate the
whole label and split pipeline before any image is downloaded. :func:`fetch_public_metadata` uses
this path.

*Images need a token.* Anything under ``img/`` or ``pngs/`` returns 404 unauthenticated.

Credentials are resolved by :func:`ensure_credentials`, which never logs or echoes the token::

    1. KAGGLE_API_TOKEN in the environment          (kagglehub reads this itself)
    2. a local, gitignored token file               (see TOKEN_FILE)
    3. kagglehub's own chain                        (~/.kaggle/kaggle.json, etc.)

The adipose collection is a **private share**: it is reachable only by an account the owner has
granted access to, and its clinical metadata is not in the dataset at all -- it lives in a separate
Google Sheet (see :mod:`src.rabmc`). Its Kaggle licence field reads "Unknown", so nothing derived
from it may be committed until the owner confirms terms.
"""

import json
import os
import urllib.request
from datetime import datetime
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_DIR = DATA_DIR / "raw"

#: Where a token may be kept locally. Gitignored. Create it yourself; it is never written by code.
#: Prefer :data:`CLI_CREDENTIALS` -- a static copy goes stale within the hour.
TOKEN_FILE = Path(__file__).resolve().parent.parent / ".kaggle_token"

TOKEN_ENV_VAR = "KAGGLE_API_TOKEN"

#: Written by ``kaggle`` CLI >= 1.8.0 / kagglehub >= 0.4.1 after an interactive login. Holds an
#: OAuth ``access_token`` that expires about hourly, plus the ``refresh_token`` the CLI uses to
#: renew it. kagglehub 1.0.3 does **not** read this file itself -- its own chain is
#: ``KAGGLE_API_TOKEN`` -> ``KAGGLE_USERNAME``/``KAGGLE_KEY`` -> ``kaggle.json`` -> Colab -- so it is
#: read here and handed over via ``set_kaggle_api_token``. Reading it fresh on every call is what
#: keeps a long image fetch from dying halfway through on an expired token.
CLI_CREDENTIALS = Path.home() / ".kaggle" / "credentials.json"

#: Kaggle handles. ``dense`` is public (CC BY 4.0); ``adipose`` is a private share, licence unknown.
HANDLES = {
    "dense": "bajcsiadel96/romanian-dense-breast-mammography-collection",
    "adipose": "bajcsiadel96/romanian-adipose-breast-mammogram-collection",
}

#: Local destination per collection.
RAW_SUBDIR = {"dense": "rdbmc", "adipose": "rabmc"}

#: Files RDBMC serves without credentials.
PUBLIC_ROOT_FILES = ("metadata.csv", "image_counts.csv", "image_types.csv", "README.md")

_PUBLIC_URL = "https://www.kaggle.com/api/v1/datasets/download/{handle}/{filename}"


def _read_token_file() -> str | None:
    """The token from :data:`TOKEN_FILE`, if that file exists and is non-empty."""
    try:
        token = TOKEN_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return token or None


def _read_cli_credentials() -> tuple[str, str | None] | None:
    """The access token written by the Kaggle CLI, with its expiry, or ``None``.

    Returns ``(access_token, expiry)``. The expiry is returned rather than enforced: this module
    cannot refresh the token (only the CLI holds the refresh flow), so the useful behaviour is to
    use it and let :func:`token_expiry` warn, not to refuse a token that may still work.
    """
    try:
        payload = json.loads(CLI_CREDENTIALS.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    token = (payload.get("access_token") or "").strip()
    if not token:
        return None
    return token, payload.get("access_token_expiration")


def token_expiry() -> datetime | None:
    """When the CLI's access token expires, if one is on disk.

    Call this before a long fetch. ``kaggle auth login`` (or any CLI command) renews it.
    """
    credentials = _read_cli_credentials()
    if not credentials or not credentials[1]:
        return None
    try:
        return datetime.fromisoformat(credentials[1])
    except ValueError:
        return None


def ensure_credentials() -> bool:
    """Make a Kaggle token available to kagglehub, without ever printing it.

    Resolution order, most to least current:

    1. ``KAGGLE_API_TOKEN`` in the environment -- kagglehub reads this itself, and it keeps the
       secret out of the working tree entirely.
    2. :data:`CLI_CREDENTIALS`, re-read on every call so a token the CLI has refreshed is picked up
       mid-session rather than cached until it expires.
    3. :data:`TOKEN_FILE`, a manually placed static token.
    4. kagglehub's own chain (legacy ``~/.kaggle/kaggle.json``).
    """
    from kagglehub import config

    if os.environ.get(TOKEN_ENV_VAR):
        return True

    credentials = _read_cli_credentials()
    if credentials:
        config.set_kaggle_api_token(credentials[0])
        return True

    token = _read_token_file()
    if token:
        config.set_kaggle_api_token(token)
        return True

    return config.get_kaggle_credentials() is not None


def whoami() -> dict | None:
    """Confirm the token works and report the account it belongs to, or ``None`` if unauthenticated.

    Worth calling before a long fetch: an expired token otherwise surfaces as a confusing 404 on the
    first image rather than an auth error.
    """
    if not ensure_credentials():
        return None
    import kagglehub
    from kagglehub.exceptions import KaggleApiHTTPError, UnauthenticatedError

    try:
        return kagglehub.whoami(verbose=False)
    except (KaggleApiHTTPError, UnauthenticatedError, OSError):
        # An expired or wrong token, or no network. Either way the answer is "not usable".
        return None


def fetch_public_metadata(dest: Path | None = None) -> list[Path]:
    """Download RDBMC's root-level files with no credentials.

    This is the unauthenticated path described in the module docstring. Only the dense collection
    exposes these -- the adipose collection is private, and its metadata lives in a Google Sheet.
    """
    dest = dest or RAW_DIR / RAW_SUBDIR["dense"]
    dest.mkdir(parents=True, exist_ok=True)

    written = []
    for filename in PUBLIC_ROOT_FILES:
        url = _PUBLIC_URL.format(handle=HANDLES["dense"], filename=filename)
        target = dest / filename
        # A generic client name: the dataset owner has no need for our identity.
        request = urllib.request.Request(url, headers={"User-Agent": "mirpr-research-client"})
        with urllib.request.urlopen(request) as response, target.open("wb") as handle:
            handle.write(response.read())
        written.append(target)
    return written


def download(collection: str, path: str | None = None, out: Path | None = None) -> Path:
    """Fetch one file or one directory from a collection.

    ``path`` is a path *inside* the dataset, e.g. ``"pngs/0029_1_M_R_MLO_MAM.png"`` or
    ``"ground_truth"``. Omit it to fetch the whole collection -- which for these two means 51 GB and
    61 GB respectively, so do not do that casually.

    ``out`` bypasses kagglehub's cache so the bytes are stored once rather than twice.
    """
    if collection not in HANDLES:
        raise ValueError(f"unknown collection {collection!r}; expected one of {sorted(HANDLES)}")
    if not ensure_credentials():
        raise RuntimeError(
            f"no Kaggle credentials. Set {TOKEN_ENV_VAR} in the environment, or write the token to "
            f"{TOKEN_FILE} (gitignored)."
        )

    import kagglehub

    resolved = kagglehub.dataset_download(HANDLES[collection], path=path, output_dir=str(out) if out else None)
    return Path(resolved)


def list_folder(collection: str, folder: str) -> list[str]:
    """Names of the files directly inside ``folder`` of a collection.

    Uses kagglehub's folder-listing helper. That helper is not part of kagglehub's documented public
    API, so this is the one place in the package that could break on a kagglehub upgrade; it is
    isolated here deliberately and is only ever used for exploration, never on a training path.
    """
    if not ensure_credentials():
        raise RuntimeError(f"no Kaggle credentials; see {TOKEN_FILE}")

    from kagglehub.handle import parse_dataset_handle
    from kagglehub.http_resolver import _list_dataset_folder_files

    handle = parse_dataset_handle(HANDLES[collection])
    return list(_list_dataset_folder_files(handle, folder))
