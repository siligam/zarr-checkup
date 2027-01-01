# Reading a report

A finding says where to look, not what is wrong. This page shows how to get from a finding to an answer.

    psl  219/219 chunks
      CHECK 1 step is smaller than the steps before and after, by up to 20 % (...): time 500..504 (2002-05-16 00:00 to 2002-05-20 00:00)
            -> read 1 of these chunks: 1 of 5 time steps without data

- **First line:** the array, and how many of its chunks exist. Arrays with the same findings share one entry.
- **CHECK or NOTE:** a person should look, or usually fine.
- **time 500..504:** the index range along that dimension. It covers whole chunks, so the fault can be smaller than the
  range: here one day out of five. Dates are shown if the store has a time coordinate.
- **`->`:** what the chunks hold that were read. Only with `--sample`.

The [web page](https://siligam.github.io/zarr-checkup/) says the same in plainer words, with the exact message below
each finding. It can't read chunks (`--sample`); it shows the command for that store instead, to continue in a terminal.

## Step by step

1. Look at the CHECKs first.
2. Run it again with `--sample 3`, if you haven't yet. Add `--array NAME` to check only that array.
3. Open the store at the place that the finding names, and look at the data:

   ```python
   import xarray as xr

   ds = xr.open_zarr("example.zarr")
   ds.psl.isel(time=slice(500, 505)).isnull().mean(["lat", "lon"]).values
   ```

   The range in the report includes its last index, a Python slice does not: 500..504 is `slice(500, 505)`.
4. Ask whether it is meant to be so. The documentation of the dataset may name the gap.

## What a finding can mean

Causes marked with * were met in real data. The others are possible, but are not a complete list.

| The report says | Often harmless | Often a fault |
|---|---|---|
| chunks are missing | the writer skipped chunks that hold only the fill value (Zarr-Python does so by default) | only a part of the data was written or copied |
| there are no chunks at all for a member or level | it holds only the fill value, or is still to come | it was never written |
| tiny, all the same size | a field that really is 0 everywhere, such as sea ice in summer* | the variable holds only NaN* |
| nearly empty compared with others | the edge of sea ice*, summer snow* | the variable has no data for a part of the period* |
| the first or last step of the month is smaller | | one time step at each start or end of a month is bad* |
| smaller than the steps before and after | the same kind of values, packed a little better* | one time step is empty* |
| lie outside the shape | leftovers of a larger array; they are never read | the shape in the metadata is too small |
| size of 0 bytes | | writing was interrupted; reading such a chunk usually fails with an error |

Missing chunks and chunks of only the fill value look the same to a reader: both give the fill value, without an error.

## When there is nothing to look at

The report ends with "Nothing to look at." Then no rule found anything. It does not mean that the values are right: see
the [known limits](rules.md#known-limits).

## In a script

The exit code is 1 as soon as there is a CHECK, and 2 if the store could not be checked. NOTEs alone give 0.
If only some arrays can't be listed, they are reported as `skipped` (CHECK) and the others are checked.
3 means an unexpected error in `zarr-checkup` itself: the store was not checked.

    zarr-checkup example.zarr --json > report.json

The JSON report has the version of `zarr-checkup` and the time of the check (UTC). For each array, `missing` lists every
chunk (or shard) that doesn't exist, as ranges of numbers, both ends included. The numbers count through the chunk grid with
the last dimension fastest. To get the positions back:

```python
import json
import math

import numpy as np

with open("report.json") as f:
    report = json.load(f)
for array in report["arrays"]:
    grid = [math.ceil(s / c) for s, c in zip(array["shape"], array["chunks"])]
    for first, last in array["missing"]:
        print(array["name"], np.transpose(np.unravel_index(range(first, last + 1), grid)).tolist())
```

`sizes_not_checked` says why the sizes of an array's chunks were not checked, or not at all positions. It is empty if they
were, and for coordinates (except a latitude or longitude whose dimensions have no names), scalars and arrays without chunks.

`examples` in a finding holds at most 100 positions.
