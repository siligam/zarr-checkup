"""Array metadata of Zarr v2 and v3, and what the chunk keys say."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .report import CheckupError

META = {".zarray", ".zgroup", ".zattrs", ".zmetadata", "zarr.json"}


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


def main_axis(dims: list[str], grid: list[int]) -> int:
    """The axis along which gaps are described: time if there is one, else the one with the most chunks."""
    return dims.index("time") if "time" in dims else int(np.argmax(grid))
