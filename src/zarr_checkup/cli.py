"""Check a Zarr store from its metadata and object listing (names and sizes), without reading the data."""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from dataclasses import asdict

from .core import WORKERS, checkup
from .report import CheckupError, to_text


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="zarr-checkup",
        description=__doc__,
        epilog="Exit code: 0 nothing to look at, 1 something to look at, 2 could not check, "
        "3 error in zarr-checkup itself.",
    )
    p.add_argument("store", help="folder, s3://, gs:// or https:// address")
    p.add_argument("--array", action="append", help="check only this array (repeatable)")
    p.add_argument(
        "--small", type=float, default=0.5, help="flag chunks below this share of the usual size (0.5)"
    )
    p.add_argument(
        "--sample",
        type=int,
        default=0,
        metavar="N",
        help="read up to N chunks of each finding about sizes and say what they hold",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=WORKERS,
        metavar="N",
        help=f"send at most N requests at the same time ({WORKERS})",
    )
    p.add_argument("--json", action="store_true", help="write JSON")
    p.add_argument("-v", "--verbose", action="store_true", help="list the arrays without findings too")
    p.add_argument("--anon", action="store_true", help="no credentials for s3:// and gs://")
    p.add_argument("--endpoint", help="S3 endpoint for s3://")
    p.add_argument("--region", help="S3 region")
    a = p.parse_args(argv)
    try:
        report = checkup(
            a.store,
            arrays=a.array,
            small=a.small,
            sample=a.sample,
            workers=a.workers,
            anon=a.anon,
            endpoint=a.endpoint,
            region=a.region,
        )
    except CheckupError as e:
        print(f"zarr-checkup: {e}", file=sys.stderr)
        return 2
    except Exception:  # noqa: BLE001 - Python would end with 1, which means "something to look at"
        traceback.print_exc()
        print(
            "zarr-checkup: unexpected error, probably a bug in zarr-checkup. The store was not checked.",
            file=sys.stderr,
        )
        return 3
    print(json.dumps(asdict(report), indent=2) if a.json else to_text(report, a.verbose))
    return int(report.needs_look)
