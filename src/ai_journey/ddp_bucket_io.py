"""Load and publish only verified, canonical Day 84 reports.

Reads reuse the bounded reader of ``memory_access_report_io``: regular
non-symlink files only, a byte bound, and strict UTF-8 JSON with unique keys
and an object root. A loaded report must pass the CPU verifier and be
byte for byte canonical JSON followed by one newline. Writes verify first,
then publish through ``memory_access_report_io.write_report``: a fsynced
temporary file in the target folder, moved into place with ``os.replace``,
and never over a protected input such as the config.

Unreadable or malformed files raise ``DdpBucketError``; a report that was
read but fails verification raises ``DdpBucketVerificationError``. Nothing
here imports torch.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from .ddp_bucket_config import DdpBucketConfig
from .ddp_bucket_sim import DdpBucketError
from .ddp_bucket_verify import DdpBucketVerificationError, verify_report
from .memory_access_plan import canonical_json_bytes
from .memory_access_report_io import (
    MAX_REPORT_BYTES,
    parse_json_object,
    read_bounded_bytes,
    write_report,
)


def load_report(
    path: Path, *, config: DdpBucketConfig | None = None
) -> tuple[dict[str, object], dict[str, object]]:
    """Read, verify and canonical-check one report; return it and its summary.

    Verification runs before the canonical-bytes check, so a tampered report
    is named as such even when it was also reformatted.
    """

    try:
        payload = read_bounded_bytes(path, max_bytes=MAX_REPORT_BYTES, label="report")
        report = parse_json_object(payload, label="report")
    except ValueError as error:
        raise DdpBucketError(str(error)) from error
    summary = verify_report(report, config=config)
    if payload != canonical_json_bytes(report) + b"\n":
        raise DdpBucketVerificationError("report file is not canonical JSON")
    return report, summary


def save_report(
    path: Path,
    report: dict[str, object],
    *,
    config: DdpBucketConfig | None = None,
    protected: Iterable[Path] = (),
) -> dict[str, object]:
    """Verify a sealed report, then publish it atomically; return its summary.

    Self-verification means that no file this lab writes can fail its own
    verifier, and protected paths keep a run from writing over its inputs.
    """

    summary = verify_report(report, config=config)
    try:
        write_report(path, report, protected=tuple(protected))
    except ValueError as error:
        raise DdpBucketError(str(error)) from error
    return summary
