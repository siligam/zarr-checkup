# All rules

`zarr-checkup` compares the chunks that should exist with the chunks that are there, and the size of each chunk with the
others. This page lists every finding, what triggers it, and where it can be wrong. What to do about a finding is in
[Reading a report](reading-a-report.md).

**CHECK** means a person should look. **NOTE** is usually fine. The names are the values of `kind` in the JSON report;
the text report shows only the message.

"Position" means the place of a chunk on all axes except time, for example one tile of the map. Without a time axis, the
axis with the most chunks takes the role of time.

## The store and its metadata

| Finding | Level | Trigger |
|---|---|---|
| `no-arrays` | CHECK | there is a store, but no array in it |
| `not-consolidated` | CHECK | a Zarr v2 group without `.zmetadata`; over https it may open as an empty dataset |
| `gone` | CHECK | an array is in the consolidated metadata, but not in the store |
| `damaged` | CHECK | metadata that can't be read |
| `skipped` | CHECK | an array that was not checked, because its metadata is incomplete, its chunks are uneven, its shape and chunks don't fit together, or its chunks can't be listed even after two more tries |

## Missing and broken chunks

| Finding | Level | Trigger |
|---|---|---|
| `missing` | CHECK | chunks don't exist, although others at the same position do. NOTE if they all lie in the future |
| `empty` | CHECK | an array without a single chunk. NOTE for scalars, which often carry only attributes |
| `layer` | CHECK | a whole member, level or forecast step has no chunks. Recognized by the name of the dimension |
| `never-written` | NOTE | a position has no chunks at any time, often on purpose (land in an ocean field) |
| `zero-bytes` | CHECK | chunks with a size of 0 bytes |
| `wrong-size` | CHECK | a chunk without compression that is shorter or longer than its shape and data type require |
| `outside` | CHECK | chunks outside the shape of the array, perhaps left over from a resize |

## Suspicious sizes

A chunk that holds one repeated value compresses to almost nothing. "Nearly empty" means below 1 % of the uncompressed
size.

| Finding | Level | Trigger |
|---|---|---|
| `constant` | CHECK | more than 95 % of the chunks are nearly empty, and more than 95 % have the same size: probably only NaN or 0 |
| `sparse` | NOTE | more than 95 % of the chunks are nearly empty, but their sizes differ: probably rare events |
| `small` | CHECK | chunks are nearly empty, the usual chunk at their position is not. NOTE along a map axis (see below) |
| `long-gap` | CHECK | more than half of the chunks at a position are nearly empty, in one stretch |
| `seasonal` | NOTE | nearly empty, but so is the same season in at least a third of the other years (snow in summer) |
| `smaller` | NOTE | less than half the usual size at the position, but not nearly empty. `--small` changes the half |

These rules leave out coordinates (see below), arrays without compression, arrays whose uncompressed chunks are below
10,000 bytes, and the last chunk in time if the end of the array cuts it off. The report names arrays whose sizes were not checked.
For a chunk that is cut off in space, only its part inside the array counts, plus 0.5 % for the rest, which may be stored
as fill values. If less than a quarter is inside, the position is left out too. All except `constant` and `sparse` need at least 10 chunks at a position. `seasonal` also needs
dates.

A coordinate is an array named like its only dimension, or a latitude or longitude without a time axis. Those are
recognized by the name (`lat`, `lon`, `latitude`, `longitude`), the `standard_name`, or the units (`degrees_north`,
`degree_east` and so on). On many grids they repeat and compress to almost nothing. If the dimensions
have no names, a latitude or longitude may still change in time, as for a ship: the report then says that its sizes were
not checked.

Without a time axis, the sizes may compare places on a map, where a quiet place is no reason to worry. So if the axis that
takes the role of time has a name such as `lat`, `x`, `cell` or `level`, `small` is only a NOTE, and `long-gap` and the small
drops below are left out. Any other name, or none, is treated like time.

## Small drops

These two rules compare each step of chunks with the two before and the two after it. They need at least 50 chunks along
time, or along the axis that takes its role. `month-edge` also needs dates.

| Finding | Level | Trigger |
|---|---|---|
| `month-edge` | CHECK | experimental: the chunks with the first (or last) time step of each month are smaller than their neighbours, as a group. Needs at least 6 months |
| `dip` | NOTE | one step is at least 5 % smaller than its neighbours. With `--sample` it becomes a CHECK if time steps in the chunk have no data |

## What `--sample` changes

`--sample N` reads up to N chunks of each finding about sizes.

- All chunks that were read hold varied values: the finding becomes a NOTE.
- For `dip` and `month-edge` it counts the time steps without data instead. If there are any, the finding is a CHECK. If
  there are none, nothing changes: `dip` stays a NOTE and `month-edge` a CHECK.
- A chunk can't be read: the finding becomes a CHECK.
- Chunks above 256 MB are not read. In sharded arrays, one inner chunk is read instead.

## Known limits

**False alarms**
- The edge of sea ice moves, so chunks there can be nearly empty in one year and not in the others (`small`).
- The same values can compress a little better in one step than in the next, so a single `dip` is often harmless.

**Faults that stay hidden**
- Wrong but varied values.
- A damaged chunk that still has a normal size. `--sample` does not find it either: it reads only chunks that already
  have a finding. A chunk that was cut short is at first only a NOTE (`smaller` or `dip`), or nothing if little is
  missing; with `--sample` the NOTE becomes a CHECK, because reading fails.
- In arrays without compression, everything about values: chunks of only NaN are as large as all others. Only a wrong
  size is found (`wrong-size`).
- One bad time step in a larger chunk, if the chunk gets less than 5 % smaller. A fault at every start or end of a
  month shows earlier, but not in every variable: rain and snow vary too much.
- Three or more bad steps in a row, if they are only a little smaller: they hide each other from the comparison with
  the neighbours.
- A gap that comes back every year: it looks like a season.
- A member, level or forecast step that is missing completely, if the name of its dimension is not recognized. It is
  then only a NOTE (`never-written`).
- A coordinate that holds only NaN or 0. Its missing chunks are found.
- Missing chunks inside a shard: only whole shards are checked.
- An unknown compression or data type in the metadata: the chunks are checked, but Zarr may not be able to open the array.

## How well tested

- The limits (1 %, 5 %, a third of the years) were tuned on hourly ERA5 data and tried on public climate and weather
  stores. Real gaps, documented by the producers of the data, were found with `small`, `long-gap` and `constant`.
- **`layer`** has not met a real missing member or level yet, only planted ones. It counts chunks and compares no sizes,
  so the open question is the name of the dimension. In 26 public stores it picked the right ones: `ensemble_member`,
  `member_id`, `level`, `levgrnd`, `lead_time` and `prediction_timedelta`, and no others.
- **`month-edge`** is experimental. In an hourly reanalysis it found variables without data in the last hour of every
  month: evaporation in the regional and the global store, solar radiation only in the global one. In the regional store
  day and night change the sizes of the radiation too much. Drops planted in the chunk sizes of 12 real ERA5 variables
  were found from 0.5 % (most variables) to 5 % (rain) with one hour per chunk. With a day per chunk the hour has to lose
  5 % to all of its size, and in snowfall it was never found. Without planted drops, these variables and 12 public stores
  gave no false `month-edge`.
