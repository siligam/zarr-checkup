# zarr-checkup

Is this Zarr store complete, and does any part of it look empty? `zarr-checkup` answers from the metadata and the
object listing (names and sizes). It does not read the data, except a time coordinate, to show dates.

    zarr-checkup path/to/store.zarr
    zarr-checkup https://storage.googleapis.com/bucket/store.zarr
    zarr-checkup --anon --region us-west-2 s3://bucket/store.zarr --array tas --json

**CHECK** means a person should look; **NOTE** is usually fine. A finding is a hint, not proof: missing and tiny
chunks can be intended (Zarr may skip chunks that hold only the fill value).

| Finding | Level | Meaning |
|---|---|---|
| missing, empty | CHECK | chunks don't exist and read as the fill value, without an error |
| constant | CHECK | all chunks are tiny and equally large: probably only NaN or 0 |
| small | CHECK | some chunks are nearly empty, others at the same position are not |
| zero-bytes, outside | CHECK | broken objects; objects left over from a resize |
| no-arrays, not-consolidated | CHECK | nothing in the store; no `.zmetadata` in a Zarr v2 store |
| never-written, sparse, smaller | NOTE | land, rare events, season, or a partly empty chunk |

Exit code: 0 nothing to look at, 1 something to look at, 2 could not check.

Limits: in sharded arrays only whole shards are checked. One bad time step inside a larger chunk is not visible in the
size. Wrong but varied values are never visible. https:// works for S3 and Google Cloud buckets that allow listing.

Development: `uv run pytest`, `uvx ruff check`.
