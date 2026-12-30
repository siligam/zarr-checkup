"""Check a Zarr store from its metadata and object listing (names and sizes), without reading the data."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import obstore
from obstore.store import GCSStore, LocalStore, S3Store, from_url

META = {".zarray", ".zgroup", ".zattrs", ".zmetadata", "zarr.json"}
MIN_COMPARE = 10  # chunks needed at one position before sizes are compared
MIN_RAW = 10_000  # bytes; the size of smaller chunks says nothing
CONSTANT = 0.01  # stored/raw size below this: the chunk is probably one repeated value


class CheckupError(Exception):
    """The store can't be checked."""


@dataclass
class Finding:
    level: str  # "check": a person should look; "note": usually fine
    kind: str
    message: str


@dataclass
class ArrayReport:
    name: str
    shape: list[int]
    chunks: list[int]
    expected: int
    present: int
    sharded: bool = False
    findings: list[Finding] = field(default_factory=list)

    def add(self, level, kind, message):
        self.findings.append(Finding(level, kind, message))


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
                dims if dims and all(dims) else None)  # fmt: skip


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

    # The axis along which gaps are described: time if there is one, else the one with the most chunks.
    main = dims.index("time") if "time" in dims else int(np.argmax(grid))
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
        bits = [where(whole, main)] if len(whole) else []
        if len(part):
            bits.append("partly: " + where(part, main))
        rep.add("check", "missing", f"{missing} of {total} {what} missing ({100 * missing / total:.1f} %), "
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
    g, s, t = group[full], size[full], step[full]
    if (s < CONSTANT * raw).mean() > 0.95:
        # Chunks of one repeated value all have the same size; a sparse field (freezing rain) varies.
        same = np.unique(s, return_counts=True)[1].max() / len(s)
        tiny = f"{what} are tiny (median {np.median(s):.0f} bytes for {raw} bytes of data)"
        if same > 0.95:
            rep.add("check", "constant", f"the {tiny} and {100 * same:.0f} % have the same size: "
                    "probably one repeated value such as NaN or 0")  # fmt: skip
        else:
            rep.add("note", "sparse", f"the {tiny} but differ in size: probably a mostly constant field")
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
    if (low & flat).any():
        rep.add("check", "small", f"{int((low & flat).sum())} {what} are nearly empty compared with others at their "
                f"position, probably one repeated value: {where(t[low & flat], main)}")  # fmt: skip
    if (low & ~flat).any():
        rep.add("note", "smaller", f"{int((low & ~flat).sum())} {what} are smaller than {100 * small:.0f} % of the usual "
                f"size at their position (season, or partly empty): {where(t[low & ~flat], main)}")  # fmt: skip
    return rep


def _join(*parts: str) -> str:
    return "/".join(p for p in parts if p)


def _walk(store, pool, only: set[str] | None):
    """Find the arrays. Returns {name: (metadata document, attributes, {key: size})} and the root's file names."""
    arrays, root_files = {}, set()
    level = [("", 0)]
    while level:
        listings = list(pool.map(lambda x: obstore.list_with_delimiter(store, x[0] or None), level))
        following, found = [], []
        for (name, loose), res in zip(level, listings):
            cut = len(name) + 1 if name else 0
            files = {o["path"][cut:]: o["size"] for o in res["objects"]}
            if not name:
                root_files = set(files)
            doc = None
            if ".zarray" in files:
                doc = ".zarray"
            elif "zarr.json" in files:
                doc = "zarr.json"
            if doc:
                found.append((name, doc, files, bool(res["common_prefixes"])))
            # Folders without Zarr metadata are followed one level only, so a wrong address ends quickly.
            loose = 0 if files.keys() & META else loose + 1
            if doc != ".zarray" and loose < 2:
                following += [(p, loose) for p in res["common_prefixes"]]

        def load(item):
            name, doc, files, nested = item
            d = json.loads(bytes(obstore.get(store, _join(name, doc)).bytes()))
            if doc == "zarr.json" and d["node_type"] == "group":
                return None
            if only and name not in only:
                return name, None
            attrs = d.get("attributes") or {}
            if ".zattrs" in files:
                attrs = json.loads(bytes(obstore.get(store, _join(name, ".zattrs")).bytes()))
            if nested:
                cut = len(name) + 1 if name else 0
                prefix = name or None
                files = {o["path"][cut:]: o["size"] for page in obstore.list(store, prefix) for o in page}
            return name, (d, attrs, files)

        stop = []
        for item in filter(None, pool.map(load, found)):
            stop.append(item[0])
            if item[1]:
                arrays[item[0]] = item[1]
        level = [(p, n) for p, n in following if not any(s == "" or p == s or p.startswith(s + "/") for s in stop)]
    return arrays, root_files


def _coordinates(store, arrays):
    """A function that returns a dimension's coordinate as text (reads that one small array), or None."""
    import cftime
    import zarr
    from zarr.storage import ObjectStore

    def coord_of(group: str, dim: str):
        name = _join(group, dim)
        if name not in arrays or len(arrays[name][0]["shape"]) != 1:
            return None
        attrs = arrays[name][1]
        try:
            values = zarr.open_array(ObjectStore(store, read_only=True), path=name, mode="r")[:]
            if " since " in attrs.get("units", ""):
                dates = cftime.num2date(values, attrs["units"], attrs.get("calendar", "standard"))
                return [d.strftime("%Y-%m-%d %H:%M") for d in dates]
            if values.dtype.kind == "M":
                return [str(v)[:16].replace("T", " ") for v in values]
        except Exception:  # noqa: BLE001 - dates only make the message nicer, so index numbers are good enough
            return None
        return None

    return coord_of


def checkup(target: str, *, arrays: list[str] | None = None, small: float = 0.5, workers: int = 16, **store_args) -> Report:
    """Check the store at `target` (folder, s3://, gs:// or https:// address of an S3/GCS bucket)."""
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
    coord_of = _coordinates(store, found)
    for name, (doc, attrs, files) in sorted(found.items()):
        group = name.rpartition("/")[0]
        try:
            meta = parse_meta(doc, attrs)
            rep = check_array(name, meta, files, small, lambda dim, g=group: coord_of(g, dim))
        except (CheckupError, KeyError) as e:
            rep = ArrayReport(name or "/", doc.get("shape", []), [], 0, 0)
            rep.add("note", "skipped", f"not checked: {e}")
        report.arrays.append(rep)
    report.seconds = round(time.monotonic() - begin, 1)
    return report


def to_text(report: Report, verbose: bool = False) -> str:
    lines = [report.store, f"{len(report.arrays)} arrays, {report.objects} objects, {report.seconds} s", ""]
    lines += [f"  {f.level.upper():5} {f.message}" for f in report.findings]
    clean, same = 0, {}
    for a in report.arrays:
        if a.findings or verbose:
            head = f"{a.present}/{a.expected} {'shards' if a.sharded else 'chunks'}"
            body = tuple(f"  {f.level.upper():5} {f.message}" for f in a.findings)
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
    p.add_argument("--json", action="store_true", help="write JSON")
    p.add_argument("-v", "--verbose", action="store_true", help="list the arrays without findings too")
    p.add_argument("--anon", action="store_true", help="no credentials for s3:// and gs://")
    p.add_argument("--endpoint", help="S3 endpoint for s3://")
    p.add_argument("--region", help="S3 region")
    a = p.parse_args(argv)
    try:
        report = checkup(a.store, arrays=a.array, small=a.small, anon=a.anon, endpoint=a.endpoint, region=a.region)
    except CheckupError as e:
        print(f"zarr-checkup: {e}", file=sys.stderr)
        return 2
    print(json.dumps(asdict(report), indent=2) if a.json else to_text(report, a.verbose))
    return int(report.needs_look)
