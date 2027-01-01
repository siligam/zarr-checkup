"""The rules: what the names and sizes of an array's chunks say about it."""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import cached_property

import numpy as np

from .metadata import Meta, is_coordinate, main_axis, parse_keys
from .report import ArrayReport, count
from .timeaxis import beside, dip_at, month_edges, seasonal, yearly_dips, years

MIN_COMPARE = 10  # chunks needed at one position before sizes are compared
MIN_RAW = 10_000  # bytes; the size of smaller chunks says nothing
CONSTANT = 0.01  # stored/raw size below this: the chunk is probably one repeated value
PADDING = 0.005  # what the filled-up part outside the array takes at most, if it is stored (lz4 shrinks it 200 times)
DIP = 0.05  # a single step must be this much smaller than its neighbours to be mentioned
INSIDE = 0.25  # with less than this part of a chunk inside the array, its size says more about the padding
SPACE = {"x", "y", "lat", "lon", "latitude", "longitude", "rlat", "rlon", "nlat", "nlon", "cell"}
SPACE |= {"z", "level", "lev", "plev"}
# Dimensions that count separate fields. Land can't explain that a whole one is missing.
LAYER = re.compile(
    r"^(o?lev|plev|depth|height|pressure|isobar|soil|layer|ens|realiz|init|scenario|model$|number$|step$)"
    r"|member|lead|prediction_timedelta|_level$|_layer$",
    re.IGNORECASE,
)


def ranges(numbers) -> list[tuple[int, int]]:
    """[1, 2, 3, 7] -> [(1, 3), (7, 7)]"""
    n = np.unique(np.asarray(numbers, dtype=np.int64))
    if not len(n):
        return []
    cut = np.flatnonzero(np.diff(n) > 1)
    return list(zip(n[np.r_[0, cut + 1]].tolist(), n[np.r_[cut, len(n) - 1]].tolist()))


def gaps(idx: np.ndarray, grid: list[int]) -> list[list[int]]:
    """The chunks that are not in `idx`, as ranges of chunk numbers. Needs memory for the present chunks only."""
    there = np.sort(np.ravel_multi_index(tuple(idx.T), grid)) if grid else np.zeros(len(idx), dtype=np.int64)
    edge = np.r_[-1, there, math.prod(grid)]
    hole = np.flatnonzero(np.diff(edge) > 1)
    return np.stack([edge[hole] + 1, edge[hole + 1] - 1], axis=1).tolist()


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


@dataclass
class Layout:
    """How the chunks of an array are arranged along the axis on which gaps are described."""

    dims: list[str]
    grid: list[int]
    main: int  # number of that axis
    chunks: list[int]
    shape: list[int]
    what: str  # "chunks" or "shards"
    coord_of: Callable | None = None

    @property
    def dim(self) -> str:
        return self.dims[self.main]

    @property
    def chunk(self) -> int:
        return self.chunks[self.main]

    @property
    def length(self) -> int:
        return self.shape[self.main]

    @property
    def steps(self) -> int:
        return self.grid[self.main]

    @property
    def in_space(self) -> bool:
        """Without a time axis the sizes compare places with each other; a quiet place is no reason to worry."""
        return self.dim.lower() in SPACE or self.dim.startswith("projection_")

    @cached_property
    def coord(self) -> list[str] | None:
        return self.coord_of(self.dim) if self.coord_of else None

    @property
    def dates(self) -> list[str] | None:
        """The coordinate, if it covers the whole axis."""
        return self.coord if self.coord is not None and len(self.coord) == self.length else None

    @cached_property
    def year(self) -> np.ndarray | None:
        return years(self.dates)

    def where(self, numbers) -> str:
        return describe(numbers, self.chunk, self.length, self.dim, self.coord)


@dataclass
class Sizes:
    """The chunks whose sizes can be compared, one entry per chunk."""

    size: np.ndarray
    group: np.ndarray  # number of the place (position on the other axes)
    step: np.ndarray  # position on the main axis
    at: np.ndarray  # position on all axes
    places: int
    raw: np.ndarray  # bytes of data in the chunk without compression, the same for all chunks at one place
    empty: np.ndarray  # bytes; a smaller chunk is nearly empty
    itemsize: int


@dataclass
class Compared:
    """Each chunk compared with the usual size at its place."""

    known: np.ndarray  # per place: is there a useful usual size?
    low: np.ndarray  # per chunk: much smaller than usual
    flat: np.ndarray  # per chunk: nearly empty
    long_gap: np.ndarray  # per place: more than half is empty, in one stretch
    by_time: np.ndarray  # order of the chunks: by place, then step


def check_array(
    name: str, meta: Meta, sizes: dict[str, int], small: float = 0.5, coord_of=None, attrs: dict | None = None
) -> ArrayReport:
    grid = [math.ceil(s / c) if c else 0 for s, c in zip(meta.shape, meta.chunks)]
    expected = math.prod(grid)
    idx, size = parse_keys(sizes, meta)
    inside = (idx < np.array(grid, dtype=np.int64)).all(axis=1)
    outside = int((~inside).sum())
    idx, size = idx[inside], size[inside]
    rep = ArrayReport(name or "/", list(meta.shape), list(meta.chunks), expected, len(idx), meta.sharded)
    what = "shards" if meta.sharded else "chunks"
    if outside:
        rep.add(
            "check", "outside", f"{count(outside, what, 'lie')} outside the shape (left over from a resize?)"
        )
    if not expected:
        return rep
    rep.missing = gaps(idx, grid)
    if not len(idx):
        # Scalars such as spatial_ref often carry only attributes.
        rep.add(
            "check" if grid else "note",
            "empty",
            f"none of the {expected} {what} exist; everything reads as the fill value",
        )
        return rep
    if (zero := size == 0).any():
        rep.add("check", "zero-bytes", f"{count(int(zero.sum()), what, 'have')} a size of 0 bytes", idx[zero])
    if meta.stored and (wrong := (size > 0) & (size != meta.stored)).any():
        rep.add(
            "check",
            "wrong-size",
            f"{count(int(wrong.sum()), what, 'have')} the wrong size: without compression "
            f"each needs exactly {meta.stored} bytes",
            idx[wrong],
        )
    if not grid:
        return rep

    dims = meta.dims if meta.dims and len(meta.dims) == len(grid) else [f"dim{i}" for i in range(len(grid))]
    main = main_axis(dims, grid)
    layout = Layout(dims, grid, main, meta.chunks, meta.shape, what, coord_of)
    step = idx[:, main]
    other_grid = [g for i, g in enumerate(grid) if i != main]
    if other_grid:
        place = np.ravel_multi_index(tuple(np.delete(idx, main, axis=1).T), other_grid)
    else:
        place = np.zeros(len(idx), dtype=np.int64)
    used, group = np.unique(place, return_inverse=True)
    places = check_layers(rep, layout, idx)
    check_missing(rep, layout, step, len(used), places)

    # Coordinates compress very well: the cells of a grid share their latitudes.
    if is_coordinate(name, dims, attrs or {}):
        if dims is not meta.dims:  # a latitude or longitude that may well change in time
            rep.sizes_not_checked = "latitude or longitude, the dimensions have no names"
        return rep
    if not meta.compressed or not meta.itemsize:
        rep.sizes_not_checked = "no known compression"
        return rep
    # Cut off in space, a chunk can still be compared with the others at its place. Cut off in time, it can't.
    raw, stored = contents(meta, idx)
    whole = (idx[:, main] + 1) * layout.chunk <= layout.length
    enough = (raw >= MIN_RAW) & (raw >= INSIDE * stored)
    use = whole & enough & (size > 0)
    if little := len(np.unique(group[whole & ~enough])):
        if little < len(used):
            rep.sizes_not_checked = f"{little} of {len(used)} positions hold too little data"
        elif (raw[whole] < MIN_RAW).all():
            rep.sizes_not_checked = f"chunks below {MIN_RAW:,} bytes"
        else:
            rep.sizes_not_checked = "chunks mostly outside the array"
    elif not use.any():
        rep.sizes_not_checked = f"no complete chunk along {layout.dim}"
    if not use.any():
        return rep
    empty = CONSTANT * raw + PADDING * (stored - raw)
    chunks = Sizes(size[use], group[use], step[use], idx[use], len(used), raw[use], empty[use], meta.itemsize)
    if check_all_tiny(rep, layout, chunks):
        return rep
    compared = compare(chunks, small)
    check_nearly_empty(rep, layout, chunks, compared, small)
    check_neighbours(rep, layout, chunks, compared)
    return rep


def contents(meta: Meta, idx) -> tuple[np.ndarray, np.ndarray]:
    """Uncompressed bytes of each chunk: the part inside the array, and all that may be stored with the padding.

    A shard need not store inner chunks that lie completely outside, so only the cut inner chunks are padded."""
    shape = np.array(meta.shape, dtype=np.int64)
    chunks = np.minimum(np.array(meta.chunks, dtype=object), shape).astype(np.int64)  # may be absurdly large
    inside = np.minimum(chunks, shape - idx * chunks).astype(float)
    whole = np.array(meta.chunks, dtype=float)
    inner = np.array(meta.inner or meta.chunks, dtype=float)
    stored = np.minimum(np.ceil(inside / inner) * inner, whole)
    return inside.prod(axis=1) * meta.itemsize, stored.prod(axis=1) * meta.itemsize


def check_layers(rep: ArrayReport, layout: Layout, idx) -> int:
    """Members, levels or forecast steps without a single chunk. Returns the number of places in the others."""
    places = 1
    for axis, (dim, n) in enumerate(zip(layout.dims, layout.grid)):
        if axis == layout.main:
            continue
        lost = np.setdiff1d(np.arange(n), idx[:, axis]) if LAYER.search(dim) else []
        if len(lost):
            text = describe(lost, layout.chunks[axis], layout.shape[axis], dim, None)
            rep.add("check", "layer", f"there are no {layout.what} at all for {text}")
        places *= n - len(lost)
    return places


def check_missing(rep: ArrayReport, layout: Layout, step, used: int, places: int) -> None:
    """Missing chunks. Positions that were never written (land in an ocean field) are kept apart from gaps."""
    what = layout.what
    if never := places - used:
        rep.add(
            "note",
            "never-written",
            f"{never} of {places} positions have no {what} at any {layout.dim} (often on purpose, e.g. land)",
        )
    absent = used - np.bincount(step, minlength=layout.steps)
    if not (missing := int(absent.sum())):
        return
    total = used * layout.steps
    whole, part = np.flatnonzero(absent == used), np.flatnonzero((absent > 0) & (absent < used))
    # Some stores reserve space for days to come: then nothing is there after the first missing step.
    when = layout.coord
    first = int(np.flatnonzero(absent)[0])
    start = first * layout.chunk
    today = datetime.now(UTC).strftime("%Y-%m-%d")
    ahead = (
        when is not None
        and start < len(when)
        and when[start][:10] > today
        and (absent[first + 1 :] == used).all()
    )
    bits = [layout.where(whole)] if len(whole) else []
    if len(part):
        bits.append("partly: " + layout.where(part))
    rep.add(
        "note" if ahead else "check",
        "missing",
        ("all in the future: " if ahead else "")
        + f"{missing} of {total} {what} missing ({100 * missing / total:.1f} %), "
        f"they read as the fill value: {'; '.join(bits)}",
    )


def check_all_tiny(rep: ArrayReport, layout: Layout, c: Sizes) -> bool:
    """Is the whole array nearly empty? Then there is no usual size to compare with."""
    if (c.size < c.empty).mean() <= 0.95:
        return False
    # Chunks of one repeated value all have the same size if they hold equally much; a sparse field (freezing rain)
    # varies. A chunk that is cut off and the only one with its extent has nothing to be compared with.
    alike = total = 0
    extents = np.unique(c.raw)
    for raw in extents:
        sizes = c.size[c.raw == raw]
        if len(sizes) > 1 or raw == math.prod(layout.chunks) * c.itemsize:
            alike += np.unique(sizes, return_counts=True)[1].max()
            total += len(sizes)
    same = alike / total if total else 0
    tiny = f"{layout.what} are tiny (median {np.median(c.size):.0f} bytes for {np.median(c.raw):.0f} bytes of data)"
    if same > 0.95:
        rep.add(
            "check",
            "constant",
            f"the {tiny} and {100 * same:.0f} % have the same size"
            f"{' as others with equally much data' if len(extents) > 1 else ''}: "
            "probably one repeated value such as NaN or 0",
            c.at,
        )
    else:
        rep.add("note", "sparse", f"the {tiny} but differ in size: probably a mostly constant field", c.at)
    return True


def compare(c: Sizes, small: float) -> Compared:
    """Compare each chunk with the median size at its place."""
    g, s, places = c.group, c.size, c.places
    order = np.lexsort((s, g))
    count = np.bincount(g, minlength=places)
    start = np.r_[0, np.cumsum(count)[:-1]]
    median = np.zeros(places)
    ok = count >= MIN_COMPARE
    median[ok] = s[order][start[ok] + count[ok] // 2]
    # A place that is usually constant (land, dry season) has no useful normal size.
    empty = np.zeros(places)
    empty[g] = c.empty
    ok &= median >= empty
    low = ok[g] & (s < small * median[g])
    flat = s < c.empty
    # If more than half is empty, the median is the empty size. One long empty stretch is still suspicious, a place
    # that switches between empty and full again and again (dry season, ice) is not.
    by_time = np.lexsort((c.step, g))
    turn = (np.diff(flat[by_time]) != 0) & (np.diff(g[by_time]) == 0)
    turns = np.bincount(g[by_time][1:][turn], minlength=places)
    # The two groups must be clearly apart, not one field that hovers around the limit (light rain).
    largest_flat = np.zeros(places)
    np.maximum.at(largest_flat, g[flat], s[flat])
    usual_full = np.bincount(g[~flat], s[~flat], places) / np.maximum(
        np.bincount(g[~flat], minlength=places), 1
    )
    long_gap = (count >= MIN_COMPARE) & (median < empty) & (turns >= 1) & (turns <= 2)
    long_gap &= largest_flat < small * usual_full
    return Compared(ok, low, flat, long_gap, by_time)


def check_nearly_empty(rep: ArrayReport, layout: Layout, c: Sizes, compared: Compared, small: float) -> None:
    """Chunks much smaller than the usual size at their place."""
    what, low, flat = layout.what, compared.low, compared.flat
    if not layout.in_space and (hit := compared.long_gap[c.group] & flat).any():
        rep.add(
            "check",
            "long-gap",
            f"{count(int(hit.sum()), what)} in one long stretch {'is' if hit.sum() == 1 else 'are'} nearly empty, the others at "
            f"their position are not: {layout.where(c.step[hit])}",
            c.at[hit],
        )
    every_year = np.zeros(len(c.size), dtype=bool)
    if (low & flat).any() and layout.year is not None:
        every_year = flat & seasonal(low, c.group, c.step, layout.year, layout.chunk, c.places, layout.steps)
    if (hit := low & flat & ~every_year).any():
        rep.add(
            "note" if layout.in_space else "check",
            "small",
            f"{count(int(hit.sum()), what, 'are')} nearly empty compared "
            f"with others at their position, probably one repeated value: {layout.where(c.step[hit])}",
            c.at[hit],
        )
    if every_year.any():
        rep.add(
            "note",
            "seasonal",
            f"{count(int(every_year.sum()), what, 'are')} nearly empty, but so are those of the same "
            "season in other years (snow, sea ice, dry season)",
            c.at[every_year],
        )
    if (hit := low & ~flat).any():
        rep.add(
            "note",
            "smaller",
            f"{count(int(hit.sum()), what, 'are')} smaller than {100 * small:.0f} % of the usual size at "
            f"their position (season, or partly empty): {layout.where(c.step[hit])}",
            c.at[hit],
        )


def check_neighbours(rep: ArrayReport, layout: Layout, c: Sizes, compared: Compared) -> None:
    """Small drops, which are only visible next to the steps before and after."""
    use = compared.by_time[(compared.known[c.group] & ~compared.flat)[compared.by_time]]
    if layout.in_space or not len(use) or layout.steps < 5 * MIN_COMPARE:
        return
    change = beside(c.size[use], c.group[use], c.step[use], c.places, layout.steps)
    dates = layout.dates
    if dates is not None:
        clock = np.array([d[11:16] for d in dates[:: layout.chunk]])
        for word, mask in month_edges(dates, layout.chunk, layout.steps):
            if got := dip_at(change, mask, clock):
                typical, below, number = got
                rep.add(
                    "check",
                    "month-edge",
                    f"the {layout.what} with the {word} time step of the month are smaller "
                    f"than those before and after: {len(below)} of {number}, typically by "
                    f"{100 * -math.expm1(typical):.1f} % ({layout.where(below)})",
                    c.at[np.isin(c.step, below)],
                )
                change[mask] = np.nan  # already reported
    # Sizes go up and down by chance equally far, so a real dip goes clearly deeper than any step rises.
    highest = np.nanmax(change, initial=0)
    known_low = np.zeros(layout.steps, dtype=bool)
    known_low[c.step[compared.low]] = True
    dip = np.flatnonzero((change < min(math.log(1 - DIP), -1.5 * highest)) & ~known_low)
    if len(dip) and layout.year is not None:
        dip = dip[~yearly_dips(change, dip, layout.year, layout.chunk)]
    if len(dip):
        rep.add(
            "note",
            "dip",
            f"{count(len(dip), 'steps', 'are')} smaller than the steps before and after, by up to "
            f"{100 * -math.expm1(change[dip].min()):.0f} % (partly empty, or packed differently): "
            f"{layout.where(dip)}",
            c.at[np.isin(c.step, dip)],
        )
