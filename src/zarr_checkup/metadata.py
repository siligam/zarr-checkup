"""Array metadata of Zarr v2 and v3, and what the chunk keys say."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .report import CheckupError

META = {".zarray", ".zgroup", ".zattrs", ".zmetadata", "zarr.json"}
LARGEST = 2**63 - 1  # stands for every larger chunk number, all of them are outside the shape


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
    stored: int | None = None  # bytes of every stored chunk, if the metadata alone says so


def item_size(dtype) -> int | None:
    """Bytes per value; None if unknown or not fixed."""
    if isinstance(dtype, dict) and dtype.get("name") in {"numpy.datetime64", "numpy.timedelta64"}:
        return 8
    if not isinstance(dtype, str) or dtype == "|O":
        return None
    try:
        return np.dtype(dtype).itemsize or None
    except (TypeError, ValueError):
        return None


def parse_meta(doc: dict, attrs: dict) -> Meta:
    try:
        meta = _parse_meta(doc, attrs)
    except (KeyError, TypeError, AttributeError) as e:
        raise CheckupError(f"metadata incomplete or damaged ({type(e).__name__}: {e})") from e
    if not _fits(meta.shape, meta.chunks):
        raise CheckupError(
            f"metadata damaged (shape {meta.shape} and chunks {meta.chunks} don't fit together)"
        )
    return meta


def _fits(shape, chunks) -> bool:
    """One chunk length per dimension, all whole numbers and none negative. 0 is fine only for a dimension without data."""
    if not isinstance(shape, list) or not isinstance(chunks, list) or len(shape) != len(chunks):
        return False
    return all(type(s) is int and type(c) is int and s >= 0 and c >= (s > 0) for s, c in zip(shape, chunks))


def _names(dims) -> list[str] | None:
    """The dimension names; None if there are none, or if one is not a proper name."""
    return dims if isinstance(dims, list) and dims and all(isinstance(d, str) and d for d in dims) else None


def _parse_meta(doc: dict, attrs: dict) -> Meta:
    if doc["zarr_format"] == 2:
        item = item_size(doc["dtype"])
        packed = doc.get("compressor") is not None or bool(doc.get("filters"))
        return Meta(
            doc["shape"],
            doc["chunks"],
            item,
            packed,
            False,
            doc.get("dimension_separator", "."),
            "",
            _names(attrs.get("_ARRAY_DIMENSIONS")),
            stored=None if packed or not item else math.prod(doc["chunks"]) * item,
        )
    if doc["chunk_grid"]["name"] != "regular":
        raise CheckupError(f"chunk grid '{doc['chunk_grid']['name']}' is not supported")
    item = item_size(doc["data_type"])
    enc = doc["chunk_key_encoding"]
    default = enc["name"] == "default"
    codecs = [c["name"] for c in doc["codecs"]]
    shape = doc["chunk_grid"]["configuration"]["chunk_shape"]
    # These codecs keep the size, only the checksum adds 4 bytes.
    plain = set(codecs) <= {"transpose", "bytes", "crc32c"}
    stored = math.prod(shape) * item + 4 * codecs.count("crc32c") if plain and item else None
    return Meta(
        doc["shape"],
        shape,
        item,
        not plain,
        "sharding_indexed" in codecs,
        enc.get("configuration", {}).get("separator", "/" if default else "."),
        "c" if default else "",
        _names(doc.get("dimension_names")),
        next(
            (c["configuration"]["chunk_shape"] for c in doc["codecs"] if c["name"] == "sharding_indexed"),
            None,
        ),
        stored,
    )


def parse_keys(sizes: dict[str, int], meta: Meta) -> tuple[np.ndarray, np.ndarray]:
    """Chunk positions and their sizes. Objects that are not chunks of this array are left out."""
    ndim, idx, size = len(meta.shape), [], []
    for key, n in sizes.items():
        if key in META:
            continue
        parts = key.split(meta.sep)
        if meta.lead:
            parts = parts[1:] if parts[0] == meta.lead else ["?"]
        elif ndim == 0:
            parts = [] if key == "0" else ["?"]
        if len(parts) == ndim and all(p.isascii() and p.isdecimal() for p in parts):
            idx.append([min(int(p), LARGEST) for p in parts])
            size.append(n)
    return np.array(idx, dtype=np.int64).reshape(len(idx), ndim), np.array(size, dtype=np.int64)


def is_time(dim: str) -> bool:
    """time, valid_time, time_counter, init_time; but not the forecast step (lead_time, prediction_timedelta)."""
    return "time" in dim.lower() and "lead" not in dim.lower() and "delta" not in dim.lower()


def is_coordinate(name: str, dims: list[str], attrs: dict) -> bool:
    """Is this the coordinate of a dimension, or a fixed latitude or longitude (of grid cells, stations)?"""
    name = name.rsplit("/", 1)[-1]
    if dims == [name]:
        return True
    on_map = (
        name.lower() in {"lat", "lon", "latitude", "longitude"}
        or str(attrs.get("standard_name")) in {"latitude", "longitude", "grid_latitude", "grid_longitude"}
        or str(attrs.get("units")) in {"degrees_north", "degrees_east", "degree_north", "degree_east"}
    )
    return on_map and not any(is_time(d) for d in dims)


def main_axis(dims: list[str], grid: list[int]) -> int:
    """The axis along which gaps are described: time if there is one, else the one with the most chunks."""
    if "time" in dims:
        return dims.index("time")
    named = [i for i, d in enumerate(dims) if is_time(d)]
    return max(named or range(len(grid)), key=lambda i: grid[i])
