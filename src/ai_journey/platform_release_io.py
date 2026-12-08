"""Errors, strict reads and field checks that the Day 90 platform release shares.

The release reads two configs: the definition of done that ``gates`` checks
and the audit plan that ``audit`` runs. Both follow the strict rules of the
earlier labs. A read takes one regular, non-symlink file of at most 256 KiB
and decodes strict UTF-8 JSON that refuses duplicate keys, NaN, infinity and
integer literals that are too long. Every object must hold its exact key
set, and ``schema_version`` must be the integer 1.

The helpers here wrap the shared ``kernel_launch_io`` and ``kernel_launch_plan``
code, so each error becomes a ``PlatformReleaseError``. Only the standard
library is imported.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path

from .kernel_launch_config import KernelLaunchError
from .kernel_launch_io import loads_strict, read_bounded
from .kernel_launch_plan import _fields

SCHEMA_VERSION = 1
MAX_CONFIG_BYTES = 256 * 1024
_SLUG = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?")
# A repository-relative POSIX path: no absolute path, no "." or ".." part and
# no backslash. A part may start with a dot, as in ".github".
_PART = r"[A-Za-z0-9_.][A-Za-z0-9._-]{0,99}"
_REPO_PATH = re.compile(rf"{_PART}(?:/{_PART}){{0,7}}")


class PlatformReleaseError(ValueError):
    """Raised when a release input, a run or a report breaks its contract."""


class PlatformReleaseUnavailableError(PlatformReleaseError):
    """Raised when this host lacks a tool that a command needs, before it runs."""


class PlatformReleaseVerificationError(PlatformReleaseError):
    """Raised when a report was read but does not reproduce or failed its audit."""


def require(condition: object, message: str) -> None:
    if not condition:
        raise PlatformReleaseError(message)


def fields(value: object, expected: set[str], label: str) -> Mapping:
    """Return ``value`` when it is an object with exactly the expected keys."""

    try:
        return _fields(value, expected, label)
    except KernelLaunchError as error:
        raise PlatformReleaseError(str(error)) from error


def text(value: object, name: str, limit: int) -> str:
    """Return printable ASCII text with no outer spaces, of 1 to ``limit`` chars."""

    require(
        type(value) is str
        and 0 < len(value) <= limit
        and value == value.strip()
        and value.isascii()
        and value.isprintable(),
        f"{name} must be printable ASCII text of at most {limit} characters",
    )
    return value


def slug(value: object, name: str) -> str:
    require(
        type(value) is str and _SLUG.fullmatch(value) is not None,
        f"{name} must be a lowercase slug",
    )
    return value


def repo_path(value: object, name: str) -> str:
    """Return a repository-relative POSIX path with no '..' part."""

    require(
        type(value) is str
        and _REPO_PATH.fullmatch(value) is not None
        and not {".", ".."} & set(value.split("/")),
        f"{name} must be a relative POSIX path inside the repository",
    )
    return value


def schema_version(value: object) -> None:
    require(
        type(value) is int and value == SCHEMA_VERSION,
        "unsupported config schema_version",
    )


def read_json(path: Path, label: str) -> tuple[bytes, object]:
    """Read one bounded, duplicate-free JSON file; return its bytes and value."""

    try:
        payload = read_bounded(path, limit=MAX_CONFIG_BYTES, label=label)
        return payload, loads_strict(payload, label=label)
    except KernelLaunchError as error:
        raise PlatformReleaseError(str(error)) from error


def flat(value: str) -> str:
    """Join the words of a text with one space, so line breaks do not count."""

    return " ".join(value.split())
