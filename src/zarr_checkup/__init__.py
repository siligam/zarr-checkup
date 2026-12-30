"""Check a Zarr store from its metadata and object listing (names and sizes), without reading the data."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import obstore
from obstore.store import GCSStore, LocalStore, S3Store, from_url

META = {".zarray", ".zgroup", ".zattrs", ".zmetadata", "zarr.json"}
MIN_COMPARE = 10  # chunks needed at one position before sizes are compared
MIN_RAW = 10_000  # bytes; the size of smaller chunks says nothing
CONSTANT = 0.01  # stored/raw size below this: the chunk is probably one repeated value
SEASON = 15 / 365.25  # years; chunks this close in the calendar are "the same season"
PART = 5000  # chunks; larger arrays are listed in several parts at the same time
MAX_PARTS = 64
DIP = 0.05  # a single step must be this much smaller than its neighbours to be mentioned
MONTH_DIP = 0.001  # the same for all month starts together, where chance evens out
MIN_MONTHS = 6
MAX_EXAMPLES = 100  # positions kept per finding
SPACE = {"x", "y", "z", "lat", "lon", "latitude", "longitude", "rlat", "rlon", "level", "lev", "plev", "cell", "nlat", "nlon"}
MAX_READ = 256e6  # bytes; of larger (sharded) pieces only one inner chunk is read


class CheckupError(Exception):
    """The store can't be checked."""


@dataclass
class Finding:
    level: str  # "check": a person should look; "note": usually fine
    kind: str
    message: str
    examples: list[list[int]] = field(default_factory=list)  # chunk positions, spread over the finding
    sample: str | None = None  # what reading the examples showed


@dataclass
class ArrayReport:
    name: str
    shape: list[int]
    chunks: list[int]
    expected: int
    present: int
    sharded: bool = False
    findings: list[Finding] = field(default_factory=list)

    def add(self, level, kind, message, idx=()):
        pick = np.unique(np.linspace(0, len(idx) - 1, min(len(idx), MAX_EXAMPLES)).astype(int)) if len(idx) else []
        self.findings.append(Finding(level, kind, message, [idx[i].tolist() for i in pick]))


@dataclass
class Report:
    store: str
    objects: int
    seconds: float
    arrays: list[ArrayReport]
    findings: list[Finding] = field(default_factory=list)

    @property
    def needs_look(self) -> bool:
        every = self.findings + [f for a in self.arrays for f in a.findings]
        return any(f.level == "check" for f in every)


def open_store(target: str, anon: bool = False, endpoint: str | None = None, region: str | None = None):
    """Return an obstore store rooted at `target`. https:// addresses are read without credentials."""
    u = urlsplit(target.rstrip("/"))
    if not u.scheme:
        path = Path(target).expanduser().resolve()
        if not path.is_dir():
            raise CheckupError(f"no such folder: {path}")
        return LocalStore(path)
    path = u.path.strip("/")
    extra = {"region": region} if region else {}
    if u.scheme == "https":
        if u.netloc.endswith("amazonaws.com"):
            return from_url(target.rstrip("/"), skip_signature=True, **extra)
        bucket, _, prefix = path.partition("/")
        if u.netloc == "storage.googleapis.com":
            return GCSStore(bucket, prefix=prefix or None, skip_signature=True)
        return S3Store(bucket, prefix=prefix or None, endpoint=f"https://{u.netloc}", skip_signature=True,
                       virtual_hosted_style_request=False, **extra)  # fmt: skip
    if anon:
        extra["skip_signature"] = True
    if u.scheme == "gs":
        return GCSStore(u.netloc, prefix=path or None, **extra)
    if u.scheme == "s3":
        if endpoint:
            extra |= {"endpoint": endpoint, "virtual_hosted_style_request": False}
        return S3Store(u.netloc, prefix=path or None, **extra)
    raise CheckupError(f"unsupported address: {target}")


@dataclass
class Meta:
    shape: list[int]
    chunks: list[int]
    itemsize: int | None
    compressed: bool
    sharded: bool
    sep: str
    lead: str  # "c" for the default Zarr v3 keys, else ""
    dims: list[str] | None
    inner: list[int] | None = None  # chunk shape inside a shard


def parse_meta(doc: dict, attrs: dict) -> Meta:
    if doc["zarr_format"] == 2:
        dtype = doc["dtype"]
        item = np.dtype(dtype).itemsize if isinstance(dtype, str) and dtype != "|O" else None
        packed = doc.get("compressor") is not None or bool(doc.get("filters"))
        return Meta(doc["shape"], doc["chunks"], item, packed, False, doc.get("dimension_separator", "."), "",
                    attrs.get("_ARRAY_DIMENSIONS"))  # fmt: skip
    if doc["chunk_grid"]["name"] != "regular":
        raise CheckupError(f"chunk grid '{doc['chunk_grid']['name']}' is not supported")
    try:
        item = np.dtype(doc["data_type"]).itemsize or None
    except TypeError:
        item = None
    enc = doc["chunk_key_encoding"]
    default = enc["name"] == "default"
    codecs = [c["name"] for c in doc["codecs"]]
    dims = doc.get("dimension_names")
    return Meta(doc["shape"], doc["chunk_grid"]["configuration"]["chunk_shape"], item, len(codecs) > 1 or
                "sharding_indexed" in codecs, "sharding_indexed" in codecs,
                enc.get("configuration", {}).get("separator", "/" if default else "."), "c" if default else "",
                dims if dims and all(dims) else None,
                next((c["configuration"]["chunk_shape"] for c in doc["codecs"] if c["name"] == "sharding_indexed"),
                     None))  # fmt: skip


def parse_keys(sizes: dict[str, int], meta: Meta) -> tuple[np.ndarray, np.ndarray, int]:
    """Chunk positions, their sizes, and the number of objects that are not chunks of this array."""
    ndim, idx, size, other = len(meta.shape), [], [], 0
    for key, n in sizes.items():
        if key in META:
            continue
        parts = key.split(meta.sep)
        if meta.lead:
            parts = parts[1:] if parts[0] == meta.lead else ["?"]
        elif ndim == 0:
            parts = [] if key == "0" else ["?"]
        if len(parts) == ndim and all(p.isdecimal() for p in parts):
            idx.append([int(p) for p in parts])
            size.append(n)
        else:
            other += 1
    return np.array(idx, dtype=np.int64).reshape(len(idx), ndim), np.array(size, dtype=np.int64), other


def ranges(numbers) -> list[tuple[int, int]]:
    """[1, 2, 3, 7] -> [(1, 3), (7, 7)]"""
    n = np.unique(np.asarray(numbers, dtype=np.int64))
    if not len(n):
        return []
    cut = np.flatnonzero(np.diff(n) > 1)
    return list(zip(n[np.r_[0, cut + 1]].tolist(), n[np.r_[cut, len(n) - 1]].tolist()))


def describe(numbers, chunk: int, length: int, dim: str, coord, limit: int = 5) -> str:
    """Chunk numbers along one dimension as index ranges, with dates when the coordinate is known."""
    out, found = [], ranges(numbers)
    for a, b in found[:limit]:
        lo, hi = a * chunk, min((b + 1) * chunk, length) - 1
        text = f"{lo}" if lo == hi else f"{lo}..{hi}"
        if coord is not None and hi < len(coord):
            text += f" ({coord[lo]})" if lo == hi else f" ({coord[lo]} to {coord[hi]})"
        out.append(text)
    more = f", and {len(found) - limit} more ranges" if len(found) > limit else ""
    return f"{dim} {', '.join(out)}{more}"


def years(coord) -> np.ndarray | None:
    """Dates as text -> decimal years (good to a day or two, in any calendar)."""
    try:
        return np.array([int(c[:4]) + ((int(c[5:7]) - 1) * 30.44 + int(c[8:10])) / 365.25 for c in coord])
    except (TypeError, ValueError):
        return None


def seasonal(low, group, step, year, chunk: int, places: int, steps: int) -> np.ndarray:
    """Which of the low chunks are also low at the same place and season in at least a third of the other years."""
    out = np.zeros(len(low), dtype=bool)
    first = np.arange(steps) * chunk
    last = np.minimum(first + chunk, len(year)) - 1
    if last[-1] < first[-1] or (year[last] - year[first]).max() > 0.5:
        return out  # a chunk covers more than one season
    mid = (year[first] + year[last]) / 2
    have, small = np.zeros((places, steps), dtype=bool), np.zeros((places, steps), dtype=bool)
    have[group, step], small[group[low], step[low]] = True, True
    span = max(SEASON, chunk * (year[-1] - year[0]) / max(len(year) - 1, 1) / 2)
    where_low = np.flatnonzero(low)
    where_low = where_low[np.argsort(step[where_low], kind="stable")]
    for same in np.split(where_low, np.flatnonzero(np.diff(step[where_low])) + 1):
        if not len(same):
            continue
        apart = mid - mid[step[same[0]]]
        whole = np.rint(apart)
        peers = np.flatnonzero((whole != 0) & (np.abs(apart - whole) <= span))
        # Every other year counts once, however many chunks it has in this season.
        number = np.unique(whole[peers], return_inverse=True)[1]
        if not len(peers) or number.max() < 1:
            continue
        begin = np.r_[0, np.flatnonzero(np.diff(number)) + 1]
        h = np.add.reduceat(have[np.ix_(group[same], peers)], begin, axis=1, dtype=np.int64)
        s = np.add.reduceat(small[np.ix_(group[same], peers)], begin, axis=1, dtype=np.int64)
        out[same] = ((h > 0).sum(axis=1) >= 2) & (3 * ((s > 0) & (2 * s >= h)).sum(axis=1) >= (h > 0).sum(axis=1))
    return out


def main_axis(dims: list[str], grid: list[int]) -> int:
    """The axis along which gaps are described: time if there is one, else the one with the most chunks."""
    return dims.index("time") if "time" in dims else int(np.argmax(grid))


def _middle(x: np.ndarray, least: int = 1) -> np.ndarray:
    """Median of each column without NaN; NaN where fewer than `least` values are left."""
    x = np.sort(x, axis=0)  # NaN goes last
    n, col = (~np.isnan(x)).sum(axis=0), np.arange(x.shape[1])
    out = (x[np.maximum(n - 1, 0) // 2, col] + x[np.minimum(n // 2, len(x) - 1), col]) / 2
    return np.where(n >= least, out, np.nan)


def beside(size, group, step, places: int, steps: int) -> np.ndarray:
    """log(size / expected size) of each step, all places together. Expected: median of the two steps before and after.

    `group` must be sorted."""
    top, bottom = np.zeros(steps), np.zeros(steps)
    batch = max(1, 1_000_000 // steps)  # places at a time, to keep the memory small
    for low in range(0, places, batch):
        part = slice(*np.searchsorted(group, [low, low + batch]))
        table = np.full((min(batch, places - low), steps + 4), np.nan)
        table[group[part] - low, step[part] + 2] = size[part]
        near = np.stack([table[:, 2 + lag : 2 + lag + steps].ravel() for lag in (-2, -1, 1, 2)])
        expected, have = _middle(near, 2).reshape(-1, steps), table[:, 2:-2]
        known = ~np.isnan(have) & ~np.isnan(expected)
        top += np.where(known, have, 0).sum(axis=0)
        bottom += np.where(known, expected, 0).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(bottom > 0, np.log(top / bottom), np.nan)


def month_edges(dates, chunk: int, steps: int) -> list[tuple[str, np.ndarray]]:
    """Which steps hold the first, and which the last, time stamp of a month. Empty if the chunks are too long."""
    month = np.array([d[:7] for d in dates])
    new = np.flatnonzero(month[1:] != month[:-1]) + 1
    out = []
    start = [0] if dates[0][8:10] == "01" else []
    for word, at in (("first", np.r_[start, new].astype(int)), ("last", new - 1)):
        mask = np.zeros(steps, dtype=bool)
        mask[at // chunk] = True
        if mask.sum() >= MIN_MONTHS and mask.mean() < 0.5 and not (out and (mask == out[0][1]).all()):
            out.append((word, mask))
    return out


def dip_at(change, mask, clock) -> tuple[float, np.ndarray, int] | None:
    """Are the steps in `mask` smaller as a group? Returns (typical log change, the smaller steps, how many).

    Every step is compared with the other steps at the same time of day, so a daily cycle does not count."""
    x, rest = change.copy(), ~mask & ~np.isnan(change)
    for c in np.unique(clock):
        same = clock == c
        x[same] -= np.median(change[same & rest]) if (same & rest).sum() >= 5 else np.nan
    inside, others = x[mask & ~np.isnan(x)], x[rest & ~np.isnan(x)]
    if len(inside) < MIN_MONTHS or len(others) < 20:
        return None
    typical = np.median(inside)
    noise = 1.2533 * 1.4826 * np.median(np.abs(others)) / math.sqrt(len(inside))  # of a median of that many steps
    if typical > math.log(1 - MONTH_DIP) or typical > -8 * noise or (inside < 0).mean() < 0.8:
        return None
    return float(typical), np.flatnonzero(mask & (x < 0)), len(inside)


def yearly_dips(change, dip, year, chunk: int) -> np.ndarray:
    """Which of the dips also show, at least a third as deep, in a third of the other years (snow in summer)."""
    first = np.arange(len(change)) * chunk
    mid = (year[first] + year[np.minimum(first + chunk, len(year)) - 1]) / 2
    span = max(SEASON, chunk * (year[-1] - year[0]) / max(len(year) - 1, 1) / 2)
    out = np.zeros(len(dip), dtype=bool)
    for n, i in enumerate(dip):
        apart = mid - mid[i]
        whole = np.rint(apart)
        peers = (whole != 0) & (np.abs(apart - whole) <= span) & ~np.isnan(change)
        others = np.unique(whole[peers])
        also = np.unique(whole[peers & (change < change[i] / 3)])
        out[n] = len(others) >= 2 and 3 * len(also) >= len(others)
    return out


def check_array(name: str, meta: Meta, sizes: dict[str, int], small: float = 0.5, coord_of=None) -> ArrayReport:
    grid = [math.ceil(s / c) if c else 0 for s, c in zip(meta.shape, meta.chunks)]
    expected = math.prod(grid)
    idx, size, _ = parse_keys(sizes, meta)
    inside = (idx < np.array(grid, dtype=np.int64)).all(axis=1)
    outside = int((~inside).sum())
    idx, size = idx[inside], size[inside]
    rep = ArrayReport(name or "/", list(meta.shape), list(meta.chunks), expected, len(idx), meta.sharded)
    what = "shards" if meta.sharded else "chunks"
    if outside:
        rep.add("check", "outside", f"{outside} {what} lie outside the shape (left over from a resize?)")
    if not expected:
        return rep
    if not len(idx):
        # Scalars such as spatial_ref often carry only attributes.
        rep.add("check" if grid else "note", "empty", f"none of the {expected} {what} exist; "
                "everything reads as the fill value")  # fmt: skip
        return rep

    dims = meta.dims if meta.dims and len(meta.dims) == len(grid) else [f"dim{i}" for i in range(len(grid))]
    coord_cache = {}

    def where(numbers, axis):
        if axis not in coord_cache:
            coord_cache[axis] = coord_of(dims[axis]) if coord_of else None
        return describe(numbers, meta.chunks[axis], meta.shape[axis], dims[axis], coord_cache[axis])

    if (n := int((size == 0).sum())) > 0:
        rep.add("check", "zero-bytes", f"{n} {what} have a size of 0 bytes")
    if not grid:
        return rep

    main = main_axis(dims, grid)
    # Without a time axis the sizes compare places with each other; a quiet place is no reason to worry.
    in_space = dims[main].lower() in SPACE or dims[main].startswith("projection_")
    step = idx[:, main]
    other_grid = [g for i, g in enumerate(grid) if i != main]
    if other_grid:
        place = np.ravel_multi_index(tuple(np.delete(idx, main, axis=1).T), other_grid)
    else:
        place = np.zeros(len(idx), dtype=np.int64)
    used, group = np.unique(place, return_inverse=True)

    # Missing chunks. Positions that were never written (land in an ocean field) are kept apart from gaps.
    never = math.prod(other_grid) - len(used)
    if never:
        rep.add("note", "never-written", f"{never} of {math.prod(other_grid)} positions have no {what} at any "
                f"{dims[main]} (often on purpose, e.g. land)")  # fmt: skip
    absent = len(used) - np.bincount(step, minlength=grid[main])
    if (missing := int(absent.sum())) > 0:
        total = len(used) * grid[main]
        whole, part = np.flatnonzero(absent == len(used)), np.flatnonzero((absent > 0) & (absent < len(used)))
        # Some stores reserve space for days to come.
        when = coord_of(dims[main]) if coord_of else None
        start = int(np.flatnonzero(absent)[0]) * meta.chunks[main]
        today = datetime.now(UTC).strftime("%Y-%m-%d")
        ahead = when is not None and start < len(when) and when[start][:10] > today
        bits = [where(whole, main)] if len(whole) else []
        if len(part):
            bits.append("partly: " + where(part, main))
        rep.add("note" if ahead else "check", "missing", ("all in the future: " if ahead else "") + f"{missing} of {total} {what} missing ({100 * missing / total:.1f} %), "
                f"they read as the fill value: {'; '.join(bits)}")  # fmt: skip

    # Sizes. Coordinates compress very well, and short chunks at the edge hold less data in some layouts.
    if not meta.compressed or not meta.itemsize or (len(dims) == 1 and dims[0] == name.rsplit("/", 1)[-1]):
        return rep
    raw = math.prod(meta.chunks) * meta.itemsize
    if raw < MIN_RAW:
        return rep
    full = ((idx + 1) * np.array(meta.chunks) <= np.array(meta.shape)).all(axis=1) & (size > 0)
    if not full.any():
        return rep
    g, s, t, at = group[full], size[full], step[full], idx[full]
    if (s < CONSTANT * raw).mean() > 0.95:
        # Chunks of one repeated value all have the same size; a sparse field (freezing rain) varies.
        same = np.unique(s, return_counts=True)[1].max() / len(s)
        tiny = f"{what} are tiny (median {np.median(s):.0f} bytes for {raw} bytes of data)"
        if same > 0.95:
            rep.add("check", "constant", f"the {tiny} and {100 * same:.0f} % have the same size: "
                    "probably one repeated value such as NaN or 0", at)  # fmt: skip
        else:
            rep.add("note", "sparse", f"the {tiny} but differ in size: probably a mostly constant field", at)
        return rep
    order = np.lexsort((s, g))
    count = np.bincount(g, minlength=len(used))
    start = np.r_[0, np.cumsum(count)[:-1]]
    median = np.zeros(len(used))
    ok = count >= MIN_COMPARE
    median[ok] = s[order][start[ok] + count[ok] // 2]
    # A place that is usually constant (land, dry season) has no useful normal size.
    ok &= median >= CONSTANT * raw
    low = ok[g] & (s < small * median[g])
    flat = s < CONSTANT * raw
    # If more than half is empty, the median is the empty size. One long empty stretch is still suspicious, a place
    # that switches between empty and full again and again (dry season, ice) is not.
    by_time = np.lexsort((t, g))
    turn = (np.diff(flat[by_time]) != 0) & (np.diff(g[by_time]) == 0)
    turns = np.bincount(g[by_time][1:][turn], minlength=len(used))
    # The two groups must be clearly apart, not one field that hovers around the limit (light rain).
    largest_flat = np.zeros(len(used))
    np.maximum.at(largest_flat, g[flat], s[flat])
    usual_full = np.bincount(g[~flat], s[~flat], len(used)) / np.maximum(np.bincount(g[~flat], minlength=len(used)), 1)
    long_gap = (count >= MIN_COMPARE) & (median < CONSTANT * raw) & (turns >= 1) & (turns <= 2)
    long_gap &= largest_flat < small * usual_full
    if not in_space and (hit := long_gap[g] & flat).any():
        rep.add("check", "long-gap", f"{int(hit.sum())} {what} in one long stretch are nearly empty, the others at their "
                f"position are not: {where(t[hit], main)}", at[hit])  # fmt: skip
    every_year = np.zeros(len(s), dtype=bool)
    year = years(coord_of(dims[main])) if (low & flat).any() and coord_of else None
    if year is not None and len(year) == meta.shape[main]:
        every_year = flat & seasonal(low, g, t, year, meta.chunks[main], len(used), grid[main])
    if (hit := low & flat & ~every_year).any():
        rep.add("note" if in_space else "check", "small", f"{int(hit.sum())} {what} are nearly empty compared with others at their "
                f"position, probably one repeated value: {where(t[hit], main)}", at[hit])  # fmt: skip
    if every_year.any():
        rep.add("note", "seasonal", f"{int(every_year.sum())} {what} are nearly empty, but so are those of the same "
                "season in other years (snow, sea ice, dry season)", at[every_year])  # fmt: skip
    if (hit := low & ~flat).any():
        rep.add("note", "smaller", f"{int(hit.sum())} {what} are smaller than {100 * small:.0f} % of the usual "
                f"size at their position (season, or partly empty): {where(t[hit], main)}", at[hit])  # fmt: skip

    # Small drops are only visible next to the steps before and after.
    use = by_time[(ok[g] & ~flat)[by_time]]
    if in_space or not len(use) or grid[main] < 5 * MIN_COMPARE:
        return rep
    change = beside(s[use], g[use], t[use], len(used), grid[main])
    dates = coord_of(dims[main]) if coord_of else None
    if dates is not None and len(dates) == meta.shape[main]:
        size_of = meta.chunks[main]
        clock = np.array([d[11:16] for d in dates[::size_of]])
        for word, mask in month_edges(dates, size_of, grid[main]):
            if got := dip_at(change, mask, clock):
                typical, below, number = got
                rep.add("check", "month-edge", f"the {what} with the {word} time step of the month are smaller than those "
                        f"before and after: {len(below)} of {number}, typically by {100 * -math.expm1(typical):.1f} % "
                        f"({where(below, main)})", at[np.isin(t, below)])  # fmt: skip
                change[mask] = np.nan  # already reported
    # Sizes go up and down by chance equally far, so a real dip goes clearly deeper than any step rises.
    highest = np.nanmax(change, initial=0)
    known_low = np.zeros(grid[main], dtype=bool)
    known_low[t[low]] = True
    dip = np.flatnonzero((change < min(math.log(1 - DIP), -1.5 * highest)) & ~known_low)
    if len(dip) and year is None and dates is not None:
        year = years(dates)
    if len(dip) and year is not None and len(year) == meta.shape[main]:
        dip = dip[~yearly_dips(change, dip, year, meta.chunks[main])]
    if len(dip):
        rep.add("note", "dip", f"{len(dip)} steps are smaller than the steps before and after, by up to "
                f"{100 * -math.expm1(change[dip].min()):.0f} % (partly empty, or packed differently): {where(dip, main)}",
                at[np.isin(t, dip)])  # fmt: skip
    return rep


def _join(*parts: str) -> str:
    return "/".join(p for p in parts if p)


def _cuts(meta: Meta, parts: int) -> list[str]:
    """Chunk keys that split the sorted listing of an array into about equal parts."""
    grid = [math.ceil(s / c) if c else 0 for s, c in zip(meta.shape, meta.chunks)]
    total = math.prod(grid)
    if parts < 2 or total < 2:
        return []
    pick = np.unique(np.linspace(0, total - 1, min(total, 100 * parts)).astype(np.int64))
    keys = sorted(meta.sep.join(([meta.lead] if meta.lead else []) + [str(i) for i in pos])
                  for pos in zip(*(x.tolist() for x in np.unravel_index(pick, grid))))  # fmt: skip
    return sorted({keys[i * len(keys) // parts] for i in range(1, parts)})


def _list_part(store, name: str, after: str | None, until: str | None) -> dict[str, int]:
    """{key: size} of an array's objects with after < key <= until. S3 and GCS list in sorted order."""
    cut, out = len(name) + 1 if name else 0, {}
    for page in obstore.list(store, name or None, offset=_join(name, after) if after else None, chunk_size=1000):
        for o in page:
            key = o["path"][cut:]
            if until is not None and key > until:
                return out
            out[key] = o["size"]
    return out


def _known_arrays(store, root_files) -> set[str]:
    """Names of the arrays in the consolidated metadata, so that their folders need not be looked through."""
    try:
        if ".zmetadata" in root_files:
            doc = json.loads(bytes(obstore.get(store, ".zmetadata").bytes()))["metadata"]
            return {k[: -len("/.zarray")] for k in doc if k.endswith("/.zarray")}
        if "zarr.json" in root_files:
            doc = json.loads(bytes(obstore.get(store, "zarr.json").bytes())).get("consolidated_metadata") or {}
            return {k for k, m in doc.get("metadata", {}).items() if m["node_type"] == "array"}
    except (KeyError, ValueError, AttributeError, TypeError):
        pass  # damaged consolidated metadata: look through the folders
    return set()


def _walk(store, pool, only: set[str] | None):
    """Find the arrays. Returns {name: (metadata document, attributes, {key: size})} and the root's file names."""
    documents, root_files, known = {}, set(), set()

    def get(path):
        try:
            return json.loads(bytes(obstore.get(store, path).bytes()))
        except (obstore.exceptions.NotFoundError, FileNotFoundError):
            return None

    def load(name, doc):
        d = get(_join(name, doc))
        if d is None or (doc == "zarr.json" and d["node_type"] == "group"):
            return None
        attrs = (get(_join(name, ".zattrs")) if doc == ".zarray" else d.get("attributes")) or {}
        return d, attrs

    level = [("", 0)]
    while level:
        # Arrays named in the consolidated metadata are read directly; what is not there after all is looked through.
        direct = [x for x in level if x[0] in known]
        kinds = [".zarray" if ".zmetadata" in root_files else "zarr.json"] * len(direct)
        look = [x for x in level if x[0] not in known]
        for x, got in zip(direct, pool.map(load, [x[0] for x in direct], kinds)):
            if got:
                documents[x[0]] = got
            else:
                look.append(x)
        listings = list(pool.map(lambda x: obstore.list_with_delimiter(store, x[0] or None), look))
        following, found = [], []
        for (name, loose), res in zip(look, listings):
            cut = len(name) + 1 if name else 0
            files = {o["path"][cut:] for o in res["objects"]}
            if not name:
                root_files = files
                known = _known_arrays(store, files)
            doc = ".zarray" if ".zarray" in files else "zarr.json" if "zarr.json" in files else None
            if doc:
                found.append((name, doc))
            # Folders without Zarr metadata are followed one level only, so a wrong address ends quickly.
            loose = 0 if files & META else loose + 1
            if doc != ".zarray" and loose < 2:
                following += [(p, loose) for p in res["common_prefixes"]]
        for (name, _), got in zip(found, pool.map(lambda x: load(*x), found)):
            if got:
                documents[name] = got
        level = [(p, n) for p, n in following
                 if not any(s == "" or p == s or p.startswith(s + "/") for s in documents)]  # fmt: skip

    if only:
        documents = {n: d for n, d in documents.items() if n in only}
    jobs = []
    for name, (doc, attrs) in documents.items():
        cuts = []
        if not isinstance(store, LocalStore):  # a local folder is not listed in sorted order
            try:
                meta = parse_meta(doc, attrs)
                count = math.prod(math.ceil(s / c) if c else 0 for s, c in zip(meta.shape, meta.chunks))
                cuts = _cuts(meta, min(count // PART, MAX_PARTS))
            except (CheckupError, KeyError):
                pass
        jobs += [(name, a, b) for a, b in zip([None, *cuts], [*cuts, None])]
    arrays = {name: (doc, attrs, {}) for name, (doc, attrs) in documents.items()}
    for (name, _, _), part in zip(jobs, pool.map(lambda j: _list_part(store, *j), jobs)):
        arrays[name][2].update(part)
    return arrays, root_files


def _coordinates(store):
    """A function that returns a dimension's coordinate as text (reads that one small array), or None."""
    import cftime
    import zarr
    from zarr.storage import ObjectStore

    @cache
    def coord_of(group: str, dim: str):
        try:
            array = zarr.open_array(ObjectStore(store, read_only=True), path=_join(group, dim), mode="r")
            if array.ndim != 1:
                return None
            values, attrs = array[:], array.attrs
            if " since " in attrs.get("units", ""):
                dates = cftime.num2date(values, attrs["units"], attrs.get("calendar", "standard"))
                return [d.strftime("%Y-%m-%d %H:%M") for d in dates]
            if values.dtype.kind == "M":
                return [str(v)[:16].replace("T", " ") for v in values]
        except Exception:  # noqa: BLE001 - dates only make the message nicer, so index numbers are good enough
            return None
        return None

    return coord_of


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
    return sum(k == "all NaN" or k.startswith(("all fill value", "only NaN and fill")) for k in kinds), len(kinds)


def read_samples(store, found, reports: list[ArrayReport], number: int, pool) -> None:
    """Read up to `number` chunks of each finding about sizes, and write into the finding what they hold."""
    import zarr
    from zarr.storage import ObjectStore

    source = ObjectStore(store, read_only=True)

    def one(job):
        rep, finding = job
        doc, attrs, _ = found[rep.name if rep.name != "/" else ""]
        meta = parse_meta(doc, attrs)
        fills = [v for v in (attrs.get("_FillValue"), attrs.get("missing_value"), doc.get("fill_value"))
                 if isinstance(v, (int, float))]  # fmt: skip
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
                # The inner chunk in the middle of the shard; for size == meta.chunks this is the whole chunk.
                first = [p * c + (c // z // 2) * z for p, c, z in zip(finding.examples[i], meta.chunks, size)]
                data = array[tuple(slice(a, a + z) for a, z in zip(first, size))]
                text = classify(data, fills)
                if inside and text == "varied values":
                    lost, steps = lost_steps(data, axis, fills)
                    text = f"{lost} of {steps} time steps without data" if lost else "no empty time step"
                    if lost:
                        finding.level = "check"
                seen[text] = seen.get(text, 0) + 1
        except Exception as e:  # noqa: BLE001 - a chunk that can't be read is a result too
            finding.sample = f"reading failed: {type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''}"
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


def checkup(target: str, *, arrays: list[str] | None = None, small: float = 0.5, workers: int = 16,
            sample: int = 0, **store_args) -> Report:  # fmt: skip
    """Check the store at `target` (folder, s3://, gs:// or https:// address of an S3/GCS bucket).

    With `sample`, up to that many chunks of each finding about sizes are read to see what they hold.
    """
    begin = time.monotonic()
    store = open_store(target, **store_args)
    with ThreadPoolExecutor(workers) as pool:
        try:
            found, root_files = _walk(store, pool, set(arrays) if arrays else None)
        except (obstore.exceptions.BaseError, OSError) as e:
            raise CheckupError(f"can't list {target}: {str(e).splitlines()[0][:300]}") from e
    if arrays and (unknown := set(arrays) - set(found)):
        raise CheckupError(f"no such array: {', '.join(sorted(unknown))}")
    if not found and not root_files & META:
        raise CheckupError(f"no Zarr metadata at {target}")
    report = Report(target, sum(len(f) for _, _, f in found.values()), 0.0, [])
    if not found:
        report.findings.append(Finding("check", "no-arrays", "the store has no arrays"))
    elif ".zgroup" in root_files and ".zmetadata" not in root_files:
        report.findings.append(Finding("check", "not-consolidated", "no .zmetadata: over https the store may "
                               "open as an empty dataset"))  # fmt: skip
    coord_of = _coordinates(store)
    for name, (doc, attrs, files) in sorted(found.items()):
        group = name.rpartition("/")[0]
        try:
            meta = parse_meta(doc, attrs)
            rep = check_array(name, meta, files, small, lambda dim, g=group: coord_of(g, dim))
        except (CheckupError, KeyError) as e:
            rep = ArrayReport(name or "/", doc.get("shape", []), [], 0, 0)
            rep.add("note", "skipped", f"not checked: {e}")
        report.arrays.append(rep)
    if sample:
        with ThreadPoolExecutor(4) as pool:
            read_samples(store, found, report.arrays, sample, pool)
    report.seconds = round(time.monotonic() - begin, 1)
    return report


def to_text(report: Report, verbose: bool = False) -> str:
    lines = [report.store, f"{len(report.arrays)} arrays, {report.objects} objects, {report.seconds} s", ""]
    lines += [f"  {f.level.upper():5} {f.message}" for f in report.findings]
    clean, same = 0, {}
    for a in report.arrays:
        if a.findings or verbose:
            head = f"{a.present}/{a.expected} {'shards' if a.sharded else 'chunks'}"
            body = tuple(f"  {f.level.upper():5} {f.message}" + (f"\n        -> {f.sample}" if f.sample else "")
                         for f in a.findings)  # fmt: skip
            same.setdefault((head, body), []).append(a.name)
        else:
            clean += 1
    for (head, body), names in same.items():
        lines += [f"{', '.join(names)}  {head}", *body]
    if clean:
        lines.append(f"{clean} arrays: nothing unusual")
    if any(a.sharded for a in report.arrays):
        lines.append("Sharded arrays: only whole shards were checked, not the chunks inside them.")
    lines += ["", "Worth a look (CHECK), a person has to decide." if report.needs_look else "Nothing to look at."]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="zarr-checkup", description=__doc__,
                                epilog="Exit code: 0 nothing to look at, 1 something to look at, 2 could not check.")  # fmt: skip
    p.add_argument("store", help="folder, s3://, gs:// or https:// address")
    p.add_argument("--array", action="append", help="check only this array (repeatable)")
    p.add_argument("--small", type=float, default=0.5, help="flag chunks below this share of the usual size (0.5)")
    p.add_argument("--sample", type=int, default=0, metavar="N",
                   help="read up to N chunks of each finding about sizes and say what they hold")  # fmt: skip
    p.add_argument("--json", action="store_true", help="write JSON")
    p.add_argument("-v", "--verbose", action="store_true", help="list the arrays without findings too")
    p.add_argument("--anon", action="store_true", help="no credentials for s3:// and gs://")
    p.add_argument("--endpoint", help="S3 endpoint for s3://")
    p.add_argument("--region", help="S3 region")
    a = p.parse_args(argv)
    try:
        report = checkup(a.store, arrays=a.array, small=a.small, sample=a.sample, anon=a.anon, endpoint=a.endpoint, region=a.region)
    except CheckupError as e:
        print(f"zarr-checkup: {e}", file=sys.stderr)
        return 2
    print(json.dumps(asdict(report), indent=2) if a.json else to_text(report, a.verbose))
    return int(report.needs_look)
