# zarr-checkup

Is this Zarr store complete, and does any part of it look empty?

A missing chunk in a Zarr store is not an error: it silently reads as the fill value. A variable that was written with
only NaN looks normal too, until someone plots it. `zarr-checkup` finds such places without downloading the data. It
looks at the metadata and at the names and sizes of the chunks, and reads only the coordinates, to show dates.

**Try it in the browser:** [siligam.github.io/zarr-checkup](https://siligam.github.io/zarr-checkup/)
checks public stores on S3 and Google Cloud, without installing anything.

## Example

A small made-up store with four variables, three of them with a planted fault
([docs/example_store.py](https://github.com/siligam/zarr-checkup/blob/main/docs/example_store.py) writes it):

```console
$ zarr-checkup example.zarr --sample 2
example.zarr
5 arrays, 876 objects, 0.1 s

huss  219/219 chunks
  CHECK the chunks are tiny (median 24 bytes for 92160 bytes of data) and 100 % have the same size: probably one repeated value such as NaN or 0
        -> read 2 of these chunks: all NaN
pr  213/219 chunks
  CHECK 6 of 219 chunks missing (2.7 %), they read as the fill value: time 730..759 (2003-01-01 00:00 to 2003-01-30 00:00)
psl  219/219 chunks
  CHECK 1 step is smaller than the steps before and after, by up to 20 % (partly empty, or packed differently): time 500..504 (2002-05-16 00:00 to 2002-05-20 00:00)
        -> read 1 of these chunks: 1 of 5 time steps without data
2 arrays: nothing unusual

Worth a look (CHECK), a person has to decide.
```

- **huss:** every chunk exists, but all are tiny and equally large. The two that were read hold only NaN.
- **pr:** six chunks were never written, so 1 to 30 January 2003 read as the fill value.
- **psl:** one chunk is smaller than its neighbours. Reading it showed that one of its five days is empty.
- **tas** and the time coordinate: nothing unusual.

## Install

Python 3.12 or newer.

    uv tool install zarr-checkup

or `pip install zarr-checkup`, which also lets you use it from Python.

## Use

    zarr-checkup path/to/store.zarr
    zarr-checkup path/to/store.zarr --sample 3
    zarr-checkup --anon --region us-west-2 s3://bucket/store.zarr --array tas --json

The store can be a folder or an `s3://`, `gs://` or `https://` address. `https://` works for S3 and Google Cloud buckets
that allow listing. `zarr-checkup --help` shows all options.

- `--sample N` also reads up to N chunks of each finding about sizes and says what they hold: only NaN, only zero,
  or real values.
- `--array NAME` checks only this array; it can be repeated.
- `--workers N` sends at most N requests at the same time (6). More can be faster, but can also slow the server down for
  everyone.
- `--json` writes the report as JSON.

Exit code: 0 nothing to look at, 1 something to look at, 2 could not check, 3 error in `zarr-checkup` itself.

From Python:

```python
from zarr_checkup import checkup

report = checkup("path/to/store.zarr", sample=3)
for array in report.arrays:
    for finding in array.findings:
        print(array.name, finding.level, finding.kind, finding.message)
```

## What it finds

**CHECK** means a person should look. **NOTE** is usually fine.

- Chunks, or whole members, levels and forecast steps, that don't exist
- Variables that probably hold one repeated value, such as NaN or 0
- Chunks that are nearly empty while others at the same position are not
- Chunks at the start or end of each month that are a little smaller than their neighbours
- Broken objects, chunks left over from a resize, damaged or missing metadata

[All rules](https://github.com/siligam/zarr-checkup/blob/main/docs/rules.md) explains each finding;
[Reading a report](https://github.com/siligam/zarr-checkup/blob/main/docs/reading-a-report.md) says what to do about it.

## What it can't tell you

- **A finding is a hint, not proof.** Missing and tiny chunks can be intended: Zarr may skip chunks that hold only the
  fill value.
- **No finding is no proof either.** Wrong but varied values are never visible. One bad time step inside a larger chunk
  shows only if the chunk gets clearly smaller. A gap that comes back every year looks like a season.
- **Damaged chunks:** one that still has a normal size is not noticed.
- **Arrays without compression:** the size says nothing about the values, so a variable of only NaN is not noticed.
- **Sharded arrays:** only whole shards are checked, not the chunks inside them.
- **Very large stores:** listing costs about 350 bytes per object, so a million chunks mean some 350 MB.

## Related

[zarr-lint](https://github.com/d33bs/zarr-lint) checks the structure and metadata of a store. `zarr-checkup` looks at
the chunks. They complement each other.

## Development

    uv run pytest
    uv run ruff check
    uv run ruff format
    uv run ty check src

License: MIT
