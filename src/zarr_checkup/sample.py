"""Read a few chunks of a finding and say what they hold."""

from __future__ import annotations

import base64
import binascii
import math
import struct

import numpy as np

from .metadata import main_axis, parse_meta
from .report import ArrayReport

MAX_READ = 256e6  # bytes; of larger (sharded) pieces only one inner chunk is read


def fill_values(doc: dict, attrs: dict) -> list[float]:
    """The numbers that mean "no data"."""
    out = []
    for v in (attrs.get("_FillValue"), attrs.get("missing_value"), doc.get("fill_value")):
        if isinstance(v, str):  # Xarray writes floats to Zarr v3 attributes as base64 of 8 bytes
            try:
                v = struct.unpack("<d", base64.b64decode(v, validate=True))[0]
            except (binascii.Error, struct.error, ValueError):
                continue
        if isinstance(v, (int, float)):
            out.append(v)
    return out


def classify(x: np.ndarray, fills: list) -> str:
    """What one chunk holds: "all NaN", "all zero", "one value (3.0)", ... or "varied values"."""
    x = np.asarray(x).ravel()
    empty = np.zeros(len(x), dtype=bool)
    names = []
    if x.dtype.kind in "fc" and (nan := np.isnan(x)).any():
        empty |= nan
        names.append("NaN")
    for f in fills:
        if f != 0 and not math.isnan(f) and (hit := x == f).any():
            empty |= hit
            names.append(f"fill value {f:g}")
    rest = x[~empty]
    if len(rest) and (rest != rest[0]).any():
        return "varied values"
    if len(rest):
        names.append("zero" if rest[0] == 0 else f"one value ({rest[0]})")
    names = list(dict.fromkeys(names))
    return f"all {names[0]}" if len(names) == 1 else f"only {' and '.join(names)}"


def lost_steps(x: np.ndarray, axis: int, fills: list) -> tuple[int, int]:
    """How many of the steps along `axis` hold only NaN or the fill value, and how many steps there are."""
    kinds = [classify(part, fills) for part in np.moveaxis(x, axis, 0)]
    lost = sum(k == "all NaN" or k.startswith(("all fill value", "only NaN and fill")) for k in kinds)
    return lost, len(kinds)


def read_samples(store, found, reports: list[ArrayReport], number: int, pool) -> None:
    """Read up to `number` chunks of each finding about sizes, and write into the finding what they hold."""
    import zarr
    from zarr.storage import ObjectStore

    source = ObjectStore(store, read_only=True)

    def one(job):
        rep, finding = job
        doc, attrs, _ = found[rep.name if rep.name != "/" else ""]
        meta = parse_meta(doc, attrs)
        fills = fill_values(doc, attrs)
        n = len(finding.examples)
        inside = finding.kind in {"dip", "month-edge"}  # the chunk is fine as a whole, so look at its steps
        grid = [math.ceil(s / c) for s, c in zip(meta.shape, meta.chunks)]
        axis = main_axis(meta.dims if meta.dims and len(meta.dims) == len(grid) else [], grid)
        pick = np.unique(np.linspace(0, n - 1, min(n, number)).astype(int))
        size = meta.chunks
        part = ""
        if math.prod(size) * (meta.itemsize or 1) > MAX_READ:
            if not meta.inner or math.prod(meta.inner) * (meta.itemsize or 1) > MAX_READ:
                finding.sample = "not read, the chunks are too large"
                return
            size, part = meta.inner, " (one inner chunk of each)"
        seen = {}
        try:
            array = zarr.open_array(source, path=rep.name.strip("/"), mode="r")
            for i in pick:
                # The inner chunk in the middle of the shard (of its part inside the array); for size == meta.chunks this is the whole chunk.
                first = [
                    p * c + (min(c, s - p * c) // z // 2) * z
                    for p, c, z, s in zip(finding.examples[i], meta.chunks, size, meta.shape)
                ]
                data = np.asarray(array[tuple(slice(a, a + z) for a, z in zip(first, size))])
                text = classify(data, fills)
                if inside and text == "varied values":
                    lost, steps = lost_steps(data, axis, fills)
                    text = f"{lost} of {steps} time steps without data" if lost else "no empty time step"
                    if lost:
                        finding.level = "check"
                seen[text] = seen.get(text, 0) + 1
        except Exception as e:  # noqa: BLE001 - a chunk that can't be read is a result too
            finding.sample = (
                f"reading failed: {type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''}"
            )
            finding.level = "check"
            return
        what = "shards" if rep.sharded else "chunks"
        finding.sample = f"read {len(pick)} of these {what}{part}: " + (
            next(iter(seen)) if len(seen) == 1 else ", ".join(f"{k} in {v}" for k, v in seen.items())
        )
        if set(seen) == {"varied values"}:
            finding.level = "note"

    kinds = {"constant", "small", "long-gap", "seasonal", "sparse", "smaller", "dip", "month-edge"}
    list(pool.map(one, [(r, f) for r in reports for f in r.findings if f.kind in kinds and f.examples]))
