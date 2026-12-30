# zarr-checkup

Is this Zarr store complete, and does any part of it look empty? `zarr-checkup` answers from the metadata and the
object listing (names and sizes). It does not read the data, except coordinates, to show dates. With `--sample N` it
also reads up to N chunks of each finding about sizes and says what they hold: only NaN, only zero, or real values.

    zarr-checkup path/to/store.zarr
    zarr-checkup https://storage.googleapis.com/bucket/store.zarr
    zarr-checkup --anon --region us-west-2 s3://bucket/store.zarr --array tas --json
    zarr-checkup path/to/store.zarr --sample 3

**CHECK** means a person should look; **NOTE** is usually fine. A finding is a hint, not proof: missing and tiny
chunks can be intended (Zarr may skip chunks that hold only the fill value).

| Finding | Level | Meaning |
|---|---|---|
| missing, empty | CHECK | chunks don't exist and read as the fill value, without an error |
| constant | CHECK | all chunks are tiny and equally large: probably only NaN or 0 |
| small | CHECK | some chunks are nearly empty, others at the same position are not (NOTE without a time axis) |
| long-gap | CHECK | more than half of the chunks at a position are nearly empty, in one stretch |
| month-edge | CHECK | the chunks with the first (or last) time step of each month are a little smaller than their neighbours |
| layer | CHECK | a whole member, level or forecast step has no chunks at all (recognized by the name of the dimension) |
| gone | CHECK | arrays that are in the consolidated metadata, but not in the store |
| damaged, skipped | CHECK | metadata that can't be read; an array that was not checked, for example because of uneven chunks |
| zero-bytes, outside | CHECK | broken objects; objects left over from a resize |
| no-arrays, not-consolidated | CHECK | nothing in the store; no `.zmetadata` in a Zarr v2 store |
| seasonal | NOTE | nearly empty, like the same season in at least a third of the other years (summer snow) |
| dip | NOTE | one step is smaller than the steps before and after: partly empty, or only packed differently. With `--sample` it becomes a CHECK when whole time steps in the chunk have no data |
| never-written, sparse, smaller | NOTE | land, rare events, season, or a partly empty chunk |

Missing chunks that all lie in the future are a NOTE. A size finding becomes a NOTE when every sampled chunk has real values.

Exit code: 0 nothing to look at, 1 something to look at, 2 could not check.

Limits: a gap that comes back every year looks like a season. The edge of sea ice can still raise a false alarm.
Listing costs about 350 bytes per object, so a store with a million chunks means some 350 MB. In sharded arrays only whole shards are checked. One bad time step inside a larger chunk is only
visible if the chunk gets clearly smaller than its neighbours (5 % or more; less if it happens every month). Three or more
bad steps in a row hide each other from this comparison. Wrong but varied values are never visible. https:// works for S3 and Google Cloud buckets that allow listing.

Development: `uv run pytest`, `uv run ruff check`, `uv run ty check src`.

License: MIT.
