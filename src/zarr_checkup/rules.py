"""The rules: what the names and sizes of an array's chunks say about it."""

from __future__ import annotations

import math
from datetime import UTC, datetime

import numpy as np

from .metadata import Meta, main_axis, parse_keys
from .report import ArrayReport
from .timeaxis import beside, dip_at, month_edges, seasonal, yearly_dips, years

MIN_COMPARE = 10  # chunks needed at one position before sizes are compared
MIN_RAW = 10_000  # bytes; the size of smaller chunks says nothing
CONSTANT = 0.01  # stored/raw size below this: the chunk is probably one repeated value
DIP = 0.05  # a single step must be this much smaller than its neighbours to be mentioned
SPACE = {"x", "y", "z", "lat", "lon", "latitude", "longitude", "rlat", "rlon", "level", "lev", "plev", "cell", "nlat", "nlon"}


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
