"""The checkup of a whole store."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import obstore

from .metadata import META, parse_meta
from .report import ArrayReport, CheckupError, Finding, Report
from .rules import check_array
from .sample import read_samples
from .store import coordinates, find_arrays, open_store

WORKERS = 6  # requests at the same time; with 64 listings at once a public server became very slow


def first_line(e: Exception) -> str:
    return (str(e).strip() or type(e).__name__).splitlines()[0][:300]


def checkup(
    target: str,
    *,
    arrays: list[str] | None = None,
    small: float = 0.5,
    workers: int = WORKERS,
    sample: int = 0,
    **store_args,
) -> Report:
    """Check the store at `target` (folder, s3://, gs:// or https:// address of an S3/GCS bucket).

    With `sample`, up to that many chunks of each finding about sizes are read to see what they hold.
    At most `workers` requests are sent at the same time.
    """
    if not 0 < small <= 1:
        raise CheckupError(f"small must be above 0 and at most 1, not {small}")
    if sample < 0:
        raise CheckupError(f"sample must not be negative, but is {sample}")
    if workers < 1:
        raise CheckupError(f"workers must be at least 1, not {workers}")
    begin = time.monotonic()
    try:
        store = open_store(target, **store_args)
    except (obstore.exceptions.BaseError, ValueError) as e:
        raise CheckupError(f"can't open {target}: {first_line(e)}") from e
    with ThreadPoolExecutor(workers) as pool:
        try:
            found, root_files, damaged, gone, unlisted = find_arrays(
                store, pool, set(arrays) if arrays else None
            )
        except (obstore.exceptions.BaseError, OSError) as e:
            raise CheckupError(f"can't list {target}: {first_line(e)}") from e
    if arrays and (unknown := set(arrays) - set(found) - set(damaged) - gone):
        raise CheckupError(f"no such array: {', '.join(sorted(unknown))}")
    if not found and not damaged and not root_files & META:
        raise CheckupError(f"no Zarr metadata at {target}")
    report = Report(target, sum(len(f) for _, _, f in found.values()), 0.0, [])
    for name, reason in sorted(damaged.items()):
        report.findings.append(Finding("check", "damaged", f"can't read the metadata of {name} ({reason})"))
    if gone:
        report.findings.append(
            Finding(
                "check",
                "gone",
                f"in the consolidated metadata, but not in the store: {', '.join(sorted(gone))}",
            )
        )
    if not found:
        report.findings.append(Finding("check", "no-arrays", "the store has no arrays"))
    elif ".zgroup" in root_files and ".zmetadata" not in root_files:
        report.findings.append(
            Finding(
                "check",
                "not-consolidated",
                "no .zmetadata: over https the store may open as an empty dataset",
            )
        )
    coord_of = coordinates(store)
    for name, (doc, attrs, files) in sorted(found.items()):
        group = name.rpartition("/")[0]
        try:
            if name in unlisted:
                raise CheckupError(f"can't list its chunks ({first_line(unlisted[name])})")
            meta = parse_meta(doc, attrs)
        except CheckupError as e:
            shape = doc.get("shape")
            rep = ArrayReport(name or "/", shape if isinstance(shape, list) else [], [], 0, 0)
            rep.add("check", "skipped", f"not checked: {e}")
        else:
            rep = check_array(name, meta, files, small, lambda dim, g=group: coord_of(g, dim), attrs)
        report.arrays.append(rep)
    if sample:
        with ThreadPoolExecutor(min(4, workers)) as pool:
            read_samples(store, found, report.arrays, sample, pool)
    report.seconds = round(time.monotonic() - begin, 1)
    return report
