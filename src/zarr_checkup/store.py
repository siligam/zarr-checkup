"""Open a store, find its arrays, list their chunks and read the coordinates."""

from __future__ import annotations

import json
import math
import time
from functools import cache
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np
import obstore
from obstore.store import GCSStore, LocalStore, S3Store, from_url

from .metadata import META, Meta, parse_meta
from .report import CheckupError

PART = 5000  # chunks; larger arrays are listed in several parts at the same time
MAX_PARTS = 64
PAUSES = (2, 10)  # seconds to wait before a broken listing is continued; after the last one it is given up


def open_store(target: str, anon: bool = False, endpoint: str | None = None, region: str | None = None):
    """Return an obstore store rooted at `target`. https:// addresses are read without credentials."""
    u = urlsplit(target.rstrip("/"))
    if not u.scheme:
        path = Path(target).expanduser().resolve()
        if not path.is_dir():
            raise CheckupError(f"no such folder: {path}")
        return LocalStore(path)
    path = u.path.strip("/")
    extra: dict[str, Any] = {"region": region} if region else {}
    if u.scheme == "https":
        if u.netloc.endswith(".amazonaws.com"):
            return from_url(target.rstrip("/"), skip_signature=True, **extra)
        bucket, _, prefix = path.partition("/")
        if u.netloc == "storage.googleapis.com":
            return GCSStore(bucket, prefix=prefix or None, skip_signature=True)
        return S3Store(
            bucket,
            prefix=prefix or None,
            endpoint=f"https://{u.netloc}",
            skip_signature=True,
            virtual_hosted_style_request=False,
            **extra,
        )
    if anon:
        extra["skip_signature"] = True
    if u.scheme == "gs":
        return GCSStore(u.netloc, prefix=path or None, **extra)
    if u.scheme == "s3":
        if endpoint:
            extra |= {"endpoint": endpoint, "virtual_hosted_style_request": False}
        return S3Store(u.netloc, prefix=path or None, **extra)
    raise CheckupError(f"unsupported address: {target}")


def _join(*parts: str) -> str:
    return "/".join(p for p in parts if p)


def _cuts(meta: Meta, parts: int) -> list[str]:
    """Chunk keys that split the sorted listing of an array into about equal parts."""
    grid = [math.ceil(s / c) if c else 0 for s, c in zip(meta.shape, meta.chunks)]
    total = math.prod(grid)
    if parts < 2 or total < 2:
        return []
    pick = np.unique(np.linspace(0, total - 1, min(total, 100 * parts)).astype(np.int64))
    keys = sorted(
        meta.sep.join(([meta.lead] if meta.lead else []) + [str(i) for i in pos])
        for pos in zip(*(x.tolist() for x in np.unravel_index(pick, grid)))
    )
    return sorted({keys[i * len(keys) // parts] for i in range(1, parts)})


def _list_part(store, name: str, after: str | None, until: str | None) -> dict[str, int]:
    """{key: size} of an array's objects with after < key <= until. S3 and GCS list in sorted order."""
    cut, out = len(name) + 1 if name else 0, {}
    # A local folder is not listed in sorted order, so its listing can't be continued.
    pauses = iter(() if isinstance(store, LocalStore) else PAUSES)
    while True:
        try:
            for page in obstore.list(
                store, name or None, offset=_join(name, after) if after else None, chunk_size=1000
            ):
                for o in page:
                    key = o["path"][cut:]
                    if until is not None and key > until:
                        return out
                    out[key] = o["size"]
                    after = key
            return out
        except (obstore.exceptions.BaseError, OSError):
            pause = next(pauses, None)
            if pause is None:
                raise
            time.sleep(pause)


def _known_arrays(store, root_files, damaged: dict[str, str]) -> set[str]:
    """Names of the arrays in the consolidated metadata, so that their folders need not be looked through."""
    try:
        if ".zmetadata" in root_files:
            doc = json.loads(bytes(obstore.get(store, ".zmetadata").bytes()))["metadata"]
            return {k[: -len("/.zarray")] for k in doc if k.endswith("/.zarray")}
        if "zarr.json" in root_files:
            doc = (
                json.loads(bytes(obstore.get(store, "zarr.json").bytes())).get("consolidated_metadata") or {}
            )
            return {k for k, m in doc.get("metadata", {}).items() if m["node_type"] == "array"}
    except (KeyError, ValueError, AttributeError, TypeError) as e:
        # Look through the folders instead. Damage in a zarr.json is found again when it is read as a node.
        if ".zmetadata" in root_files:
            damaged[".zmetadata"] = f"{type(e).__name__}: {e}"
    return set()


def find_arrays(store, pool, only: set[str] | None):
    """Find the arrays. Returns {name: (metadata document, attributes, {key: size})}, the root's file names,
    {name: reason} for metadata that can't be read, the arrays that are only in the consolidated metadata, and
    {name: error} for arrays whose chunks can't be listed."""
    documents, root_files, known, damaged = {}, set(), set(), {}

    def get(path):
        try:
            return json.loads(bytes(obstore.get(store, path).bytes()))
        except (obstore.exceptions.NotFoundError, FileNotFoundError):  # ty: ignore[deprecated] - older obstore raises it
            return None

    def load(name, doc):
        try:
            d = get(_join(name, doc))
            if d is None or (doc == "zarr.json" and d["node_type"] == "group"):
                return None
            attrs = (get(_join(name, ".zattrs")) if doc == ".zarray" else d.get("attributes")) or {}
            if not isinstance(d, dict) or not isinstance(attrs, dict):
                raise TypeError("not a JSON object")
            return d, attrs
        except (KeyError, ValueError, AttributeError, TypeError) as e:
            damaged[name or "/"] = f"{type(e).__name__}: {e}"
            return None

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
                known = _known_arrays(store, files, damaged)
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
        level = [
            (p, n)
            for p, n in following
            if not any(s == "" or p == s or p.startswith(s + "/") for s in [*documents, *damaged])
        ]

    # Consolidated arrays below folders without metadata were not reached. What can't be read now is gone.
    rest = sorted(known - set(documents) - set(damaged))
    for name, got in zip(
        rest, pool.map(load, rest, [".zarray" if ".zmetadata" in root_files else "zarr.json"] * len(rest))
    ):
        if got:
            documents[name] = got
    gone = known - set(documents) - set(damaged)
    if only:
        gone &= only
        documents = {n: d for n, d in documents.items() if n in only}
        damaged = {n: d for n, d in damaged.items() if n in only}
    jobs = []
    for name, (doc, attrs) in documents.items():
        cuts = []
        if not isinstance(store, LocalStore):  # a local folder is not listed in sorted order
            try:
                meta = parse_meta(doc, attrs)
                count = math.prod(math.ceil(s / c) if c else 0 for s, c in zip(meta.shape, meta.chunks))
                cuts = _cuts(meta, min(count // PART, MAX_PARTS))
            except CheckupError:
                pass  # reported later
        jobs += [(name, a, b) for a, b in zip([None, *cuts], [*cuts, None])]
    arrays = {name: (doc, attrs, {}) for name, (doc, attrs) in documents.items()}
    unlisted: dict[str, Exception] = {}

    def list_part(job):
        if job[0] in unlisted:  # another part failed already, so don't burden the server with this one
            return {}
        try:
            return _list_part(store, *job)
        except (obstore.exceptions.BaseError, OSError) as e:
            unlisted[job[0]] = e
            return {}

    for (name, _, _), part in zip(jobs, pool.map(list_part, jobs)):
        arrays[name][2].update(part)
    if arrays and len(unlisted) == len(arrays):
        raise next(iter(unlisted.values()))
    for name in unlisted:
        arrays[name][2].clear()  # an incomplete listing would look like missing chunks
    return arrays, root_files, damaged, gone, unlisted


def coordinates(store):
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
            values = np.asarray(array[:])
            units = str(array.attrs.get("units", ""))
            if " since " in units:
                dates = cftime.num2date(values, units, str(array.attrs.get("calendar", "standard")))
                return [d.strftime("%Y-%m-%d %H:%M") for d in dates]
            if values.dtype.kind == "M":
                return [str(v)[:16].replace("T", " ") for v in values]
        except Exception:  # noqa: BLE001 - dates only make the message nicer, so index numbers are good enough
            return None
        return None

    return coord_of
