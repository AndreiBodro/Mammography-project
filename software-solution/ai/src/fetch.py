"""Fetching the two Romanian mammography collections from Kaggle.

Neither collection needs to be downloaded whole. Between them they are 112 GB of DICOM and
tomosynthesis volumes, while the cohort we actually train on is a few hundred 2D mammograms. So
this module fetches **per file**, driven by the cohort list.

Two access tiers, established by testing the API rather than assumed:

*The dense collection needs no credentials at all.* Its root files -- ``metadata.csv``,
``image_counts.csv``, ``image_types.csv``, ``README.md``, plus the undocumented
``pngs/image_info.csv`` -- are served straight from
``/api/v1/datasets/download/{owner}/{slug}/{filename}``, which is enough to build and validate the
whole label and split pipeline before any image is downloaded. :func:`fetch_public_metadata` uses
that path.

**So are its images.** Re-tested on 2026-11-22 with ``HOME`` pointed at an empty directory and
``KAGGLE_API_TOKEN`` unset: listing ``pngs/`` returned all 989 entries and
``pngs/0001_1_B_R_MLO_MAM.png`` downloaded in full, 7158545 bytes, through both the plain URL and
``kagglehub.dataset_download``. An earlier version of this docstring claimed "Images need a token --
anything under ``img/`` or ``pngs/`` returns 404 unauthenticated", and a long detour through Kaggle
authentication was built on that claim. It no longer holds for the dense collection, whether because
the dataset's visibility changed or because the original 404 had another cause. **A fresh clone can
therefore fetch everything the dense pipeline needs with no Kaggle account.**

*The adipose collection is different and still needs a token*, because it is a private share rather
than a public dataset. Credentials are therefore still resolved, and the dense tier is treated as
"no token required" rather than "no token accepted" -- if the owner re-gates it, a token in the
environment keeps working without a code change.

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
#:
#: ``pngs/image_info.csv`` is not advertised anywhere in the dataset description -- it only turns up
#: by listing the folder (:func:`list_folder`) -- but it is served on the same unauthenticated path
#: as the root files and is worth having: one row per image with its ``shape``, ``dtype``, ``min``,
#: ``max`` and DICOM bit-depth fields. It is what establishes that all 494 images are 12-bit stored
#: in unsigned ``uint16`` with no MONOCHROME1 inversion, which is the assumption
#: :mod:`src.images` percentile-windowing rests on.
PUBLIC_ROOT_FILES = (
    "metadata.csv",
    "image_counts.csv",
    "image_types.csv",
    "README.md",
    "pngs/image_info.csv",
)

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
        # A nested name must be percent-encoded in the URL but kept as a path locally, so that
        # pngs/image_info.csv lands beside the images rather than as a file called "pngs%2F...".
        url = _PUBLIC_URL.format(handle=HANDLES["dense"], filename=filename.replace("/", "%2F"))
        target = dest / filename
        target.parent.mkdir(parents=True, exist_ok=True)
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

    # Opportunistic. The dense collection downloads unauthenticated (see the module docstring), so
    # refusing locally without a token would block the one collection that needs none. A token is
    # still used when present, which is what the private adipose share requires.
    authenticated = ensure_credentials()

    import kagglehub

    try:
        resolved = kagglehub.dataset_download(
            HANDLES[collection], path=path, output_dir=str(out) if out else None
        )
    except Exception as error:
        if authenticated:
            raise
        # Without credentials a gated file surfaces as a bare 404, which is the single most
        # confusing failure in this module's history. Say what it probably means.
        raise RuntimeError(
            f"could not fetch {path or 'the whole collection'!r} from the {collection!r} "
            f"collection, and no Kaggle credentials were available ({type(error).__name__}: "
            f"{error}). The dense collection is public, so this most likely means it has been "
            f"re-gated or the adipose share was requested. Log in with "
            f"`kaggle auth login --no-launch-browser`, or set {TOKEN_ENV_VAR} in the environment, "
            f"then re-run -- fetches are idempotent."
        ) from error
    return Path(resolved)


def list_folder(collection: str, folder: str) -> list[str]:
    """Paths of the files under ``folder`` in a collection, recursively.

    Uses kagglehub's folder-listing helper. That helper is not part of kagglehub's documented public
    API, so this is the one place in the package that could break on a kagglehub upgrade; it is
    isolated here deliberately and is only ever used for exploration, never on a training path.

    Three things the helper requires, each of which it fails on rather than arranging itself, and
    all three of which are why calling it is not a one-liner:

    * an API client, which must come from the ``build_kaggle_client`` context manager -- that is
      what applies the resolved credentials, so a client built outside it stays anonymous;
    * a **versioned** handle. The helper raises ``ValueError("No version provided")`` otherwise,
      because the Kaggle file-tree endpoint takes a version number, not "latest";
    * a normalised path, so ``"pngs"``, ``"pngs/"`` and ``"/pngs"`` all resolve alike.

    Listing follows the same access tiers as the rest of the module: the dense collection's tree is
    public -- verified unauthenticated, 989 entries under ``pngs/`` -- and the adipose share's is
    not.

    Written against kagglehub 1.0.3, whose signature is
    ``_list_dataset_folder_files(api_client, handle, folder)``. Earlier releases took
    ``(handle, folder)``; if this raises :class:`TypeError` after an upgrade, that argument list has
    moved again.
    """
    if collection not in HANDLES:
        raise ValueError(f"unknown collection {collection!r}; expected one of {sorted(HANDLES)}")

    # Opportunistic, not required. Listing the *public* dense collection needs no credentials --
    # verified with HOME pointed at an empty directory and KAGGLE_API_TOKEN unset, which still
    # returned all 989 entries under ``pngs/``. So this mirrors :func:`fetch_public_metadata`: use a
    # token when one is around (the adipose share does need it) and let Kaggle refuse otherwise,
    # rather than refusing locally and making the dense collection look gated when it is not.
    ensure_credentials()

    from kagglehub.clients import build_kaggle_client
    from kagglehub.dataset_paths import normalize_dataset_path
    from kagglehub.handle import parse_dataset_handle
    from kagglehub.http_resolver import _get_current_version, _list_dataset_folder_files

    handle = parse_dataset_handle(HANDLES[collection])
    with build_kaggle_client() as api_client:
        if not handle.is_versioned():
            handle = handle.with_version(_get_current_version(api_client, handle))
        return list(_list_dataset_folder_files(api_client, handle, normalize_dataset_path(folder)))
