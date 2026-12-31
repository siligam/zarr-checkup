"""Chunk sizes along time: seasons, month edges and single dips."""

from __future__ import annotations

import math

import numpy as np

SEASON = 15 / 365.25  # years; chunks this close in the calendar are "the same season"
MONTH_DIP = 0.001  # the same for all month starts together, where chance evens out
MIN_MONTHS = 6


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
        out[same] = ((h > 0).sum(axis=1) >= 2) & (
            3 * ((s > 0) & (2 * s >= h)).sum(axis=1) >= (h > 0).sum(axis=1)
        )
    return out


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
    noise = (
        1.2533 * 1.4826 * np.median(np.abs(others)) / math.sqrt(len(inside))
    )  # of a median of that many steps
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
