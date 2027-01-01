"""Stores with planted faults: each test breaks one thing and expects exactly that finding."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from importlib.metadata import version

import numpy as np
import obstore
import pytest
import zarr
from numcodecs import Blosc, Zstd
from obstore.store import MemoryStore

from zarr_checkup import checkup
from zarr_checkup.cli import main
from zarr_checkup.core import WORKERS
from zarr_checkup.metadata import item_size, main_axis, parse_meta
from zarr_checkup.report import CheckupError, count
from zarr_checkup.rules import LAYER, MIN_RAW, gaps, ranges
from zarr_checkup.sample import classify, fill_values
from zarr_checkup.store import PAUSES, _cuts, _list_part, open_store
from zarr_checkup.timeaxis import beside

NT, CT = 200, 10  # 20 chunks in time


def write(path, fmt=2, nt=NT, data=None, name="tas", fill=np.nan, **kw):
    root = zarr.open_group(path, mode="w", zarr_format=fmt)
    rng = np.random.default_rng(0)
    data = rng.normal(280, 10, (nt, 40, 40)).astype("f4") if data is None else data
    dims = ("time", "lat", "lon")
    extra = {"dimension_names": dims} if fmt == 3 else {}
    a = root.create_array(
        name,
        shape=data.shape,
        chunks=kw.pop("chunks", (CT, 40, 40)),
        dtype="f4",
        fill_value=fill,
        config={"write_empty_chunks": True},
        **extra,
        **kw,
    )
    a[:] = data
    textra = {"dimension_names": ("time",)} if fmt == 3 else {}
    t = root.create_array("time", shape=(nt,), chunks=(nt,), dtype="i8", **textra)
    t[:] = np.arange(nt)
    t.attrs.update(units="days since 2000-01-01", calendar="standard")
    if fmt == 2:
        a.attrs["_ARRAY_DIMENSIONS"] = list(dims)
        t.attrs["_ARRAY_DIMENSIONS"] = ["time"]
        zarr.consolidate_metadata(path)
    return path


def chunk(path, fmt, i, name="tas"):
    return path / name / (f"{i}.0.0" if fmt == 2 else f"c/{i}/0/0")


def found(report, name="tas"):
    arr = next(a for a in report.arrays if a.name == name)
    return {f.kind: f for f in arr.findings}


both = pytest.mark.parametrize("fmt", [2, 3])


@both
def test_healthy_store_is_clean(tmp_path, fmt):
    r = checkup(str(write(tmp_path / "s", fmt)))
    assert not r.needs_look
    assert {a.name: (a.present, a.expected) for a in r.arrays} == {"tas": (20, 20), "time": (1, 1)}


@both
def test_gap_is_located_with_dates(tmp_path, fmt):
    p = write(tmp_path / "s", fmt)
    for i in (3, 4, 12):
        chunk(p, fmt, i).unlink()
    f = found(checkup(str(p)))
    assert set(f) == {"missing"}
    assert "3 of 20" in f["missing"].message
    assert "30..49 (2000-01-31 00:00 to 2000-02-19 00:00)" in f["missing"].message
    assert "120..129" in f["missing"].message


@both
def test_one_constant_chunk(tmp_path, fmt):
    data = np.random.default_rng(0).normal(280, 10, (NT, 40, 40)).astype("f4")
    data[50:60] = np.nan
    f = found(checkup(str(write(tmp_path / "s", fmt, data=data))))
    assert set(f) == {"small"}
    assert "time 50..59" in f["small"].message


@both
def test_variable_of_only_nan(tmp_path, fmt):
    f = found(checkup(str(write(tmp_path / "s", fmt, data=np.full((NT, 40, 40), np.nan, "f4")))))
    assert set(f) == {"constant"}


@both
def test_no_chunks_at_all(tmp_path, fmt):
    p = write(tmp_path / "s", fmt)
    for i in range(20):
        chunk(p, fmt, i).unlink()
    assert set(found(checkup(str(p)))) == {"empty"}


def test_short_last_chunk_is_fine(tmp_path):
    # Sharded v3 and some codecs store a short edge chunk smaller; it must not be flagged.
    p = write(tmp_path / "s", nt=NT + 1)
    last = chunk(p, 2, 20)
    last.write_bytes(last.read_bytes()[:500])
    assert not checkup(str(p)).needs_look


def test_positions_never_written_are_a_note(tmp_path):
    p = write(tmp_path / "s", chunks=(CT, 20, 20))
    for i in range(20):
        (p / "tas" / f"{i}.0.1").unlink()
    r = checkup(str(p))
    assert set(found(r)) == {"never-written"}
    assert not r.needs_look


def test_partly_missing_step(tmp_path):
    p = write(tmp_path / "s", chunks=(CT, 20, 20))
    (p / "tas" / "7.0.1").unlink()
    f = found(checkup(str(p)))
    assert "1 of 80" in f["missing"].message
    assert "partly: time 70..79" in f["missing"].message


def test_quiet_position_is_compared_with_itself(tmp_path):
    # Half of the map is smooth and compresses well: smaller than the rest, but always so.
    data = np.random.default_rng(0).normal(280, 10, (NT, 40, 40)).astype("f4")
    data[:, :, 20:] = np.round(data[:, :, 20:] / 10)
    assert not checkup(str(write(tmp_path / "s", data=data, chunks=(CT, 40, 20)))).needs_look


def test_zero_bytes_and_leftover(tmp_path):
    p = write(tmp_path / "s")
    chunk(p, 2, 5).write_bytes(b"")
    chunk(p, 2, 99).write_bytes(b"x")
    f = found(checkup(str(p)))
    assert set(f) == {"zero-bytes", "outside"} and f["zero-bytes"].examples == [[5, 0, 0]]


def test_missing_shard(tmp_path):
    p = write(tmp_path / "s", 3, chunks=(5, 40, 40), shards=(CT, 40, 40))
    chunk(p, 3, 2).unlink()
    r = checkup(str(p))
    assert "1 of 20 shards" in found(r)["missing"].message


def test_nested_group_and_array_filter(tmp_path):
    write(tmp_path / "s" / "PT1H", 3)
    zarr.open_group(tmp_path / "s", mode="a", zarr_format=3)
    r = checkup(str(tmp_path / "s"), arrays=["PT1H/tas"])
    assert [a.name for a in r.arrays] == ["PT1H/tas"]


def test_no_consolidated_metadata(tmp_path):
    p = write(tmp_path / "s")
    (p / ".zmetadata").unlink()
    assert [f.kind for f in checkup(str(p)).findings] == ["not-consolidated"]


def test_exit_codes_and_json(tmp_path, capsys):
    p = write(tmp_path / "s")
    assert main([str(p)]) == 0
    chunk(p, 2, 3).unlink()
    capsys.readouterr()
    assert main([str(p), "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["arrays"][0]["present"] == 19
    (tmp_path / "plain").mkdir()
    assert main([str(tmp_path / "plain")]) == 2
    assert main([str(tmp_path / "nowhere")]) == 2


def test_sparse_field_is_a_note(tmp_path):
    rng = np.random.default_rng(0)
    data = np.zeros((NT, 40, 40), "f4")
    for t in range(NT):
        data[t, 0, : rng.integers(0, 3)] = 1
    f = found(checkup(str(write(tmp_path / "s", data=data))))
    assert {k: v.level for k, v in f.items()} == {"sparse": "note"}


def test_half_empty_chunk_is_a_note(tmp_path):
    data = np.random.default_rng(0).normal(280, 10, (NT, 40, 40)).astype("f4")
    data[50:57] = 0
    r = checkup(str(write(tmp_path / "s", data=data)))
    assert set(found(r)) == {"smaller"}
    assert not r.needs_look


def test_scalar_without_chunk_is_a_note(tmp_path):
    p = write(tmp_path / "s", 3)
    zarr.open_group(p, mode="a").create_array("spatial_ref", shape=(), dtype="i8")
    assert not checkup(str(p)).needs_look


def test_ranges():
    assert ranges([7, 1, 2, 3]) == [(1, 3), (7, 7)]
    assert ranges([]) == []


@both
@pytest.mark.parametrize("value, text", [(np.nan, "all NaN"), (0, "all zero"), (5, "all one value (5.0)")])
def test_sample_says_what_constant_chunks_hold(tmp_path, fmt, value, text):
    p = write(tmp_path / "s", fmt, data=np.full((NT, 40, 40), value, "f4"))
    f = found(checkup(str(p), sample=3))["constant"]
    assert f.sample == f"read 3 of these chunks: {text}"
    assert f.level == "check"


def test_sample_reads_the_flagged_chunk(tmp_path):
    data = np.random.default_rng(0).normal(280, 10, (NT, 40, 40)).astype("f4")
    data[50:60] = np.nan
    f = found(checkup(str(write(tmp_path / "s", data=data)), sample=5))["small"]
    assert f.examples == [[5, 0, 0]]
    assert f.sample == "read 1 of these chunks: all NaN"


def test_sample_with_real_values_becomes_a_note(tmp_path):
    # A smooth ramp compresses to almost nothing, but the values are real.
    data = np.random.default_rng(0).normal(280, 10, (NT, 40, 40)).astype("f4")
    data[50:60] = np.arange(10, dtype="f4").repeat(1600).reshape(10, 40, 40)
    p = write(tmp_path / "s", data=data)
    assert found(checkup(str(p)))["small"].level == "check"
    f = found(checkup(str(p), sample=5))["small"]
    assert (f.level, f.sample) == ("note", "read 1 of these chunks: varied values")


def test_sample_of_an_unreadable_chunk(tmp_path):
    p = write(tmp_path / "s", data=np.full((NT, 40, 40), np.nan, "f4"))
    for i in range(20):
        c = chunk(p, 2, i)
        c.write_bytes(b"x" * c.stat().st_size)
    f = found(checkup(str(p), sample=2))["constant"]
    assert f.level == "check"
    assert f.sample.startswith("reading failed")


def test_sample_of_shards(tmp_path):
    data = np.random.default_rng(0).normal(280, 10, (NT, 40, 40)).astype("f4")
    data[50:60] = np.nan
    p = write(tmp_path / "s", 3, data=data, chunks=(5, 40, 40), shards=(CT, 40, 40))
    assert found(checkup(str(p), sample=1))["small"].sample == "read 1 of these shards: all NaN"


def test_sample_of_large_shards_reads_an_inner_chunk(tmp_path, monkeypatch):
    monkeypatch.setattr("zarr_checkup.sample.MAX_READ", 5 * 1600 * 4)
    data = np.random.default_rng(0).normal(280, 10, (NT, 40, 40)).astype("f4")
    data[50:60] = np.nan
    p = write(tmp_path / "s", 3, data=data, chunks=(5, 40, 40), shards=(CT, 40, 40))
    assert "(one inner chunk of each): all NaN" in found(checkup(str(p), sample=1))["small"].sample


def test_classify():
    assert classify(np.array([1e20, 1e20]), [1e20]) == "all fill value 1e+20"
    assert classify(np.array([np.nan, 0, 0]), []) == "only NaN and zero"
    assert classify(np.array([1, 2]), [-9999]) == "varied values"
    assert classify(np.zeros(3, "i2"), [0]) == "all zero"


YEARS = 8 * 365


def snow():
    """Eight years of daily data that are zero every summer."""
    data = np.random.default_rng(0).normal(280, 10, (YEARS, 40, 40)).astype("f4")
    data[(np.arange(YEARS) % 365 > 150) & (np.arange(YEARS) % 365 < 260)] = 0
    return data


def test_empty_every_summer_is_a_note(tmp_path):
    r = checkup(str(write(tmp_path / "s", nt=YEARS, data=snow())))
    assert found(r)["seasonal"].level == "note"
    assert not r.needs_look


def test_gap_in_winter_is_still_found(tmp_path):
    data = snow()
    data[1100:1140] = 0  # January of the fourth year
    f = found(checkup(str(write(tmp_path / "s", nt=YEARS, data=data))))
    assert "time 1100..1139" in f["small"].message
    assert len(f["small"].examples) == 4


def test_long_gap_over_all_seasons_is_still_found(tmp_path):
    data = np.random.default_rng(0).normal(280, 10, (YEARS, 40, 40)).astype("f4")
    data[400:1000] = np.nan
    f = found(checkup(str(write(tmp_path / "s", nt=YEARS, data=data))))
    assert set(f) == {"small"}
    assert "time 400..999" in f["small"].message


@both
def test_listing_in_parts_is_complete(tmp_path, fmt, monkeypatch):
    # The memory store lists in sorted order, like S3 and GCS.
    import obstore
    from obstore.store import MemoryStore

    p = write(tmp_path / "s", fmt, chunks=(1, 20, 20))
    store = MemoryStore()
    for f in p.rglob("*"):
        if f.is_file():
            obstore.put(store, str(f.relative_to(p)), f.read_bytes())
    whole = _list_part(store, "tas", None, None)
    assert len([k for k in whole if "zar" not in k and k != ".zattrs"]) == 800
    doc = json.loads((p / "tas" / (".zarray" if fmt == 2 else "zarr.json")).read_text())
    cuts = _cuts(parse_meta(doc, {}), 7)
    assert len(cuts) == 6
    parts = [_list_part(store, "tas", a, b) for a, b in zip([None, *cuts], [*cuts, None])]
    assert sum(map(len, parts)) == len(whole)
    assert {k: v for x in parts for k, v in x.items()} == whole
    assert max(map(len, parts)) < 200

    monkeypatch.setattr("zarr_checkup.store.PART", 100)
    monkeypatch.setattr("zarr_checkup.core.open_store", lambda *a, **k: store)
    r = checkup("memory")
    assert {a.name: (a.present, a.expected) for a in r.arrays} == {"tas": (800, 800), "time": (1, 1)}


@both
def test_array_missing_from_consolidated_metadata_is_still_found(tmp_path, fmt):
    p = write(tmp_path / "s", fmt)
    if fmt == 3:
        zarr.consolidate_metadata(p)
    late = zarr.open_group(p, mode="a", use_consolidated=False).create_array(
        "late", shape=(4,), chunks=(2,), dtype="f4"
    )
    late[:] = 1
    assert {a.name for a in checkup(str(p)).arrays} == {"tas", "time", "late"}


@both
@pytest.mark.parametrize("arrays", [None, ["tas"]])
def test_array_gone_but_still_in_consolidated_metadata(tmp_path, fmt, arrays):
    import shutil

    p = write(tmp_path / "s", fmt)
    zarr.consolidate_metadata(p)
    shutil.rmtree(p / "tas")
    r = checkup(str(p), arrays=arrays)
    assert "tas" not in {a.name for a in r.arrays}
    assert next(f for f in r.findings if f.kind == "gone").message.endswith(": tas")


def test_quiet_places_without_time_are_a_note(tmp_path):
    p = tmp_path / "s"
    data = np.random.default_rng(0).normal(280, 10, (800, 800)).astype("f4")
    data[:200, :200] = 0
    a = zarr.open_group(p, mode="w", zarr_format=3).create_array(
        "rain", shape=data.shape, chunks=(100, 40), dtype="f4", dimension_names=("y", "x"), fill_value=np.nan
    )
    a[:] = data
    r = checkup(str(p))
    assert found(r, "rain")["small"].level == "note"
    assert not r.needs_look


@both
def test_array_filter_keeps_dates_and_seasons(tmp_path, fmt):
    r = checkup(str(write(tmp_path / "s", fmt, nt=YEARS, data=snow())), arrays=["tas"])
    assert "seasonal" in found(r)
    assert not r.needs_look
    p = write(tmp_path / "gap", fmt)
    chunk(p, fmt, 3).unlink()
    assert "2000-01-31" in found(checkup(str(p), arrays=["tas"]))["missing"].message


@pytest.mark.parametrize("start, level", [(3, "note"), (-60, "check")])
def test_missing_days_in_the_future_are_a_note(tmp_path, start, level):
    # The last 10 of 20 chunks are missing; they begin `start` days from today.
    from datetime import UTC, datetime, timedelta

    p = write(tmp_path / "s")
    first = datetime.now(UTC).date() + timedelta(days=start - 100)
    zarr.open_group(p, mode="a", use_consolidated=False)["time"].attrs["units"] = f"days since {first}"
    zarr.consolidate_metadata(p)
    for i in range(10, 20):
        chunk(p, 2, i).unlink()
    assert found(checkup(str(p)))["missing"].level == level


@both
@pytest.mark.parametrize("empty", [slice(0, 130), slice(60, 190), slice(70, 200)])
def test_gap_of_more_than_half(tmp_path, fmt, empty):
    data = np.random.default_rng(0).normal(280, 10, (NT, 40, 40)).astype("f4")
    data[empty] = np.nan
    f = found(checkup(str(write(tmp_path / "s", fmt, data=data)), sample=2))
    assert set(f) == {"long-gap"}
    assert f"time {empty.start}..{empty.stop - 1}" in f["long-gap"].message
    assert f["long-gap"].sample.endswith("all NaN")


def test_place_that_is_mostly_dry_is_fine(tmp_path):
    data = np.zeros((NT, 40, 40), "f4")
    data[(np.arange(NT) % 40) < 10] = np.random.default_rng(0).normal(280, 10, (50, 40, 40))
    assert not checkup(str(write(tmp_path / "s", data=data))).needs_look


def test_sparse_field_around_the_limit_is_not_a_long_gap(tmp_path):
    # About 0.3 % to 1.2 % of the raw size: only the last few chunks are above the limit of 1 %.
    data = np.zeros((NT, 40, 40), "f4")
    rng = np.random.default_rng(0)
    for i in range(20):
        n = 10 + 7 * i
        data[i * CT, : (n + 39) // 40, :].flat[:n] = rng.normal(5, 1, n)
    p = write(tmp_path / "s", data=data)
    share = [chunk(p, 2, i).stat().st_size / 64000 for i in range(20)]
    assert min(share) < 0.01 < max(share) < 0.02
    assert sum(x < 0.01 for x in share) > 10
    assert not checkup(str(p)).needs_look


EVERY = 6  # hours between steps


def steps(path, spoil=None, chunk=1, nt=400 * 24 // EVERY, wave=0.0):
    """Noise every six hours; `spoil(data, day of month, hour)` plants a fault. Dates start on 2000-01-01."""
    rng = np.random.default_rng(1)
    data = rng.normal(280, 10, (nt, 60, 60)).astype("f4")
    when = np.datetime64("2000-01-01T00") + (EVERY * np.arange(nt)).astype("timedelta64[h]")
    day = (when.astype("datetime64[D]") - when.astype("datetime64[M]")).astype(int) + 1
    hour = EVERY * np.arange(nt) % 24
    if wave:  # a daily cycle: the hours differ in size
        for h in range(0, 24, EVERY):
            data[hour == h, : int(wave * h)] = 0
    if spoil:
        spoil(data, day, hour)
    write(path, 3, nt=nt, data=data, chunks=(chunk, 60, 60))
    t = zarr.open_array(path / "time", mode="a")
    t[:] = EVERY * np.arange(nt)
    t.attrs["units"] = "hours since 2000-01-01"
    zarr.consolidate_metadata(path)
    r = checkup(str(path), arrays=["tas"])
    assert np.prod(r.arrays[0].chunks) * 4 >= MIN_RAW  # else nothing would be compared
    return r


def first_hours(data, day, hour):
    data[(day == 1) & (hour == 0), 0, :50] = np.nan  # 1.4 % of the field


def test_small_drop_at_every_month_start(tmp_path):
    f = found(steps(tmp_path / "s", first_hours))
    assert set(f) == {"month-edge"}
    assert f["month-edge"].level == "check"
    assert "first time step of the month" in f["month-edge"].message
    assert "14 of 14" in f["month-edge"].message
    assert "124 (2000-02-01 00:00)" in f["month-edge"].message


def test_small_drop_at_every_month_end(tmp_path):
    def last_hours(data, day, hour):
        data[np.flatnonzero((day == 1) & (hour == 0))[1:] - 1, 0, :50] = np.nan

    f = found(steps(tmp_path / "s", last_hours))
    assert set(f) == {"month-edge"}
    assert "last time step of the month" in f["month-edge"].message


def test_month_start_inside_longer_chunks(tmp_path):
    def spoil(data, day, hour):
        data[(day == 1) & (hour == 0)] = np.nan

    f = found(steps(tmp_path / "s", spoil, chunk=2))
    assert set(f) == {"month-edge"}


def test_midnight_that_is_always_smaller_is_fine(tmp_path):
    def midnight(data, day, hour):
        data[hour == 0, 0, :50] = np.nan

    assert not found(steps(tmp_path / "s", midnight))


def test_daily_cycle_is_fine(tmp_path):
    assert not found(steps(tmp_path / "s", wave=0.5))


def test_month_start_on_top_of_a_daily_cycle(tmp_path):
    f = found(steps(tmp_path / "s", first_hours, wave=0.5))
    assert set(f) == {"month-edge"}
    assert "2000-02-01 00:00" in f["month-edge"].message
    assert len(f["month-edge"].examples) == 14


def test_single_dip_is_a_note(tmp_path):
    def spoil(data, day, hour):
        data[833, :12] = np.nan  # 20 % of one hour

    r = steps(tmp_path / "s", spoil)
    assert set(found(r)) == {"dip"}
    assert "833 (2000-07-27 06:00)" in found(r)["dip"].message
    assert not r.needs_look


def test_beside_in_batches_and_with_gaps():
    rng = np.random.default_rng(0)
    size = rng.normal(1000, 5, (50, 60_000))
    size[:, 777] *= 0.9
    keep = rng.random(size.shape) > 0.1
    group, step = np.nonzero(keep)
    change = beside(size[keep], group, step, 50, 60_000)
    assert np.isclose(change[777], np.log(0.9), atol=0.005)
    assert np.nanmax(np.abs(np.delete(change, 777))) < 0.06


@pytest.mark.parametrize("value, level", [(np.nan, "check"), (0, "note")])
def test_sample_finds_the_lost_step_in_a_dip(tmp_path, value, level):
    def spoil(data, day, hour):
        data[832] = value  # one step of a chunk of four

    path = tmp_path / "s"
    assert found(steps(path, spoil, chunk=4))["dip"].level == "note"
    f = found(checkup(str(path), arrays=["tas"], sample=2))
    assert f["dip"].level == level
    assert ("1 of 4 time steps without data" in f["dip"].sample) == (level == "check")


def test_sample_keeps_the_month_start_finding(tmp_path):
    steps(tmp_path / "s", first_hours)
    f = found(checkup(str(tmp_path / "s"), arrays=["tas"], sample=2))
    assert f["month-edge"].level == "check"
    assert "no empty time step" in f["month-edge"].sample


def test_dip_in_the_same_season_every_year_is_fine(tmp_path):
    def data(extra=None):
        d = np.random.default_rng(0).normal(280, 10, (YEARS, 60, 60)).astype("f4")
        d[np.arange(YEARS) % 365 // 10 == 20, :12] = 0
        if extra:
            d[extra : extra + 10, :12] = 0
        return d

    assert not found(checkup(str(write(tmp_path / "a", nt=YEARS, data=data(), chunks=(10, 60, 60)))))
    f = found(checkup(str(write(tmp_path / "b", nt=YEARS, data=data(1100), chunks=(10, 60, 60)))))
    assert "time 1100..1109" in f["dip"].message


@pytest.mark.parametrize("dim", ["time", "valid_time", "time_counter"])
def test_gap_in_time_with_more_chunks_in_space(tmp_path, dim):
    p = tmp_path / "s"
    a = zarr.open_group(p, mode="w", zarr_format=3).create_array(
        "tas", shape=(12, 320, 20), chunks=(1, 20, 20), dtype="f4", dimension_names=(dim, "y", "x")
    )
    a[:] = np.random.default_rng(0).normal(size=a.shape)
    for f in (p / "tas" / "c" / "7").rglob("0"):
        if f.is_file():
            f.unlink()
    f = found(checkup(str(p)))
    assert list(f) == ["missing"] and f["missing"].level == "check" and f"{dim} 7" in f["missing"].message


def test_main_axis():
    assert main_axis(["y", "time"], [99, 2]) == 1
    assert main_axis(["init_time", "lead_time", "x"], [2, 50, 99]) == 0
    assert main_axis(["y", "x"], [3, 9]) == 1


def test_gap_inside_a_projection_of_the_future(tmp_path):
    p = write(tmp_path / "s")
    zarr.open_array(p / "time", mode="r+").attrs["units"] = "days since 2090-01-01"
    zarr.consolidate_metadata(p)
    chunk(p, 2, 10).unlink()
    f = found(checkup(str(p)))["missing"]
    assert f.level == "check" and "future" not in f.message and "2090-04-11" in f.message


def test_fill_values():
    # "AAAAAICHw8A=" is what Xarray writes for -9999.0
    assert fill_values({"fill_value": 0.0}, {"_FillValue": "AAAAAICHw8A="}) == [-9999.0, 0.0]
    assert fill_values({"fill_value": "NaN"}, {"missing_value": 7}) == [7]


def test_lost_step_with_the_fill_value_of_xarray(tmp_path):
    data = np.random.default_rng(0).normal(280, 10, (800, 40, 40)).astype("f4")
    data[403] = -9999
    p = write(tmp_path / "s", 3, nt=800, data=data, fill=0.0)
    zarr.open_array(p / "tas", mode="r+").attrs["_FillValue"] = "AAAAAICHw8A="
    f = found(checkup(str(p), sample=2))["dip"]
    assert f.level == "check" and "1 of 10 time steps without data" in f.sample


@both
@pytest.mark.parametrize("text", ["", '{"zarr_format": 3, "sha', "[]", '{"zarr_format": 3}'])
def test_damaged_metadata_is_reported(tmp_path, fmt, text):
    p = write(tmp_path / "s", fmt)
    (p / "tas" / (".zarray" if fmt == 2 else "zarr.json")).write_text(text)
    r = checkup(str(p))
    assert r.needs_look and "time" in {a.name for a in r.arrays}
    kinds = {f.kind for f in r.findings} | {f.kind for a in r.arrays for f in a.findings}
    assert kinds & {"damaged", "skipped"}


@both
@pytest.mark.parametrize(
    "shape, chunks",
    [
        ([200, 40, 40], [10]),
        ([200, 40, 40], [0, 40, 40]),
        ([200, 40, 40], [-10, 40, 40]),
        ([200, 40, 40], ["10", 40, 40]),
        ([-200, 40, 40], [10, 40, 40]),
        ("abc", [10, 40, 40]),
        (None, [10, 40, 40]),
    ],
)
def test_shape_and_chunks_that_do_not_fit(tmp_path, fmt, shape, chunks):
    """Only this array is skipped, the others are still checked."""
    p = write(tmp_path / "s", fmt)
    f = p / "tas" / (".zarray" if fmt == 2 else "zarr.json")
    doc = json.loads(f.read_text())
    doc["shape"] = shape
    if fmt == 2:
        doc["chunks"] = chunks
    else:
        doc["chunk_grid"]["configuration"]["chunk_shape"] = chunks
    f.write_text(json.dumps(doc))
    r = checkup(str(p), sample=2)
    assert set(found(r)) == {"skipped"} and found(r)["skipped"].level == "check"
    assert not found(r, "time") and isinstance(next(a for a in r.arrays if a.name == "tas").shape, list)


@both
@pytest.mark.parametrize("chunk", [0, 1])
def test_dimension_without_data_is_not_damaged(fmt, chunk):
    doc = (
        {"zarr_format": 2, "shape": [0], "chunks": [chunk], "dtype": "<f4"}
        if fmt == 2
        else {
            "zarr_format": 3,
            "shape": [0],
            "data_type": "float32",
            "codecs": [{"name": "bytes"}],
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [chunk]}},
            "chunk_key_encoding": {"name": "default"},
        }
    )
    assert parse_meta(doc, {}).shape == [0]


@both
@pytest.mark.parametrize("dims", [["time", None, "lon"], [1, 2, 3], "abc", 5])
def test_unusable_dimension_names_are_left_out(tmp_path, fmt, dims):
    p = write(tmp_path / "s", fmt)
    f = p / "tas" / (".zattrs" if fmt == 2 else "zarr.json")
    doc = json.loads(f.read_text())
    doc["_ARRAY_DIMENSIONS" if fmt == 2 else "dimension_names"] = dims
    f.write_text(json.dumps(doc))
    chunk(p, fmt, 7).unlink()
    assert "dim0 70..79" in found(checkup(str(p)))["missing"].message


@pytest.mark.parametrize(
    "codecs, compressed",
    [
        (["bytes"], False),
        (["bytes", "crc32c"], False),
        (["transpose", "bytes"], False),
        (["bytes", "zstd"], True),
        (["numcodecs.pcodec"], True),
        (["sharding_indexed"], True),
    ],
)
def test_which_codecs_compress(codecs, compressed):
    doc = {
        "zarr_format": 3,
        "shape": [10],
        "data_type": "float32",
        "chunk_key_encoding": {"name": "default"},
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [5]}},
        "codecs": [{"name": c, "configuration": {"chunk_shape": [5]}} for c in codecs],
    }
    assert parse_meta(doc, {}).compressed is compressed


def test_workers_must_be_positive(tmp_path):
    with pytest.raises(CheckupError, match="workers must be at least 1"):
        checkup(str(write(tmp_path / "s")), workers=0)


def test_damaged_consolidated_metadata(tmp_path):
    p = write(tmp_path / "s")
    (p / ".zmetadata").write_text("{")
    r = checkup(str(p))
    assert [f.kind for f in r.findings] == ["damaged"] and {a.name for a in r.arrays} == {"tas", "time"}


def test_uneven_chunks_are_not_called_fine(tmp_path):
    p = write(tmp_path / "s", 3)
    f = p / "tas" / "zarr.json"
    f.write_text(f.read_text().replace('"regular"', '"rectilinear"'))
    assert found(checkup(str(p)))["skipped"].level == "check"


def test_item_size():
    assert [item_size(x) for x in ("<f4", "float64", "|O", "<x9", "string", [["a", "<f4"]])] == [4, 8] + [
        None
    ] * 4
    assert item_size({"name": "numpy.datetime64", "configuration": {"unit": "s", "scale_factor": 1}}) == 8


def test_consolidated_array_below_folders_without_metadata(tmp_path):
    p = tmp_path / "s"
    write(p / "a" / "b" / "c")
    doc = json.loads((p / "a" / "b" / "c" / ".zmetadata").read_text())
    doc["metadata"] = {f"a/b/c/{k}": v for k, v in doc["metadata"].items() if "/" in k} | {
        ".zgroup": {"zarr_format": 2}
    }
    (p / ".zmetadata").write_text(json.dumps(doc))
    (p / ".zgroup").write_text('{"zarr_format": 2}')
    for f in (".zmetadata", ".zgroup", ".zattrs"):
        (p / "a" / "b" / "c" / f).unlink(missing_ok=True)
    r = checkup(str(p))
    assert {a.name for a in r.arrays} == {"a/b/c/tas", "a/b/c/time"} and not r.findings


@pytest.mark.parametrize("args", [["--sample", "-1"], ["--small", "5"], ["--small", "0"]])
def test_bad_arguments(tmp_path, capsys, args):
    assert main([str(write(tmp_path / "s")), *args]) == 2
    assert "must" in capsys.readouterr().err


@pytest.mark.parametrize("args", [["gs://bucket/x", "--region", "eu"], ["https://foo.amazonaws.com/x"]])
def test_address_that_cannot_be_opened(capsys, args):
    assert main(args) == 2
    assert "can't open" in capsys.readouterr().err


PUBLIC = {"skip_signature": "true"}  # read without credentials
OWN = {"endpoint": "https://s3.example.org", "virtual_hosted_style_request": "false"}  # S3 outside Amazon


@pytest.mark.parametrize(
    "target, options, kind, prefix, config",
    [
        ("s3://b/x/y.zarr/", {}, "S3Store", "x/y.zarr", {}),
        ("s3://b", {}, "S3Store", None, {}),
        ("s3://b/x", {"anon": True, "region": "eu-1"}, "S3Store", "x", PUBLIC | {"region": "eu-1"}),
        ("s3://b/x", {"endpoint": "https://s3.example.org"}, "S3Store", "x", OWN),
        ("gs://b/x/y.zarr", {}, "GCSStore", "x/y.zarr", {}),
        ("gs://b/x", {"anon": True}, "GCSStore", "x", PUBLIC),
        ("https://storage.googleapis.com/b/x/y.zarr", {}, "GCSStore", "x/y.zarr", PUBLIC),
        ("https://s3.example.org/b/x/y.zarr/", {}, "S3Store", "x/y.zarr", PUBLIC | OWN),
        ("https://s3.example.org/b", {}, "S3Store", None, PUBLIC | OWN),
        (
            "https://b.s3.eu-west-1.amazonaws.com/x/y.zarr",
            {},
            "S3Store",
            "x/y.zarr",
            PUBLIC | {"region": "eu-west-1"},
        ),
        (
            "https://s3.eu-west-1.amazonaws.com/b/x/y.zarr",
            {},
            "S3Store",
            "x/y.zarr",
            PUBLIC | {"region": "eu-west-1"},
        ),
        ("https://b.s3.amazonaws.com/x/y.zarr", {}, "S3Store", "x/y.zarr", PUBLIC),  # needs obstore 0.9
        (
            "https://notamazonaws.com/b/x",
            {},
            "S3Store",
            "x",
            PUBLIC | {"endpoint": "https://notamazonaws.com"},
        ),
    ],
)
def test_address_opens_the_right_store(monkeypatch, target, options, kind, prefix, config):
    """Only opens the store, nothing is read over the network."""
    for name in [n for n in os.environ if n.startswith(("AWS_", "GOOGLE_"))]:
        monkeypatch.delenv(name)  # obstore reads its settings from there too
    store = open_store(target, **options)
    assert (type(store).__name__, store.prefix, store.config["bucket"]) == (kind, prefix, "b")
    assert {k: store.config.get(k) for k in config} == config
    assert ("skip_signature" in store.config) == ("skip_signature" in config)


@pytest.mark.parametrize("dim, kind", [("member", "layer"), ("plev", "layer"), ("lat", "never-written")])
def test_a_whole_member_or_level_is_missing(tmp_path, dim, kind):
    p = tmp_path / "s"
    a = zarr.open_group(p, mode="w", zarr_format=3).create_array(
        "tas", shape=(20, 6, 40), chunks=(1, 1, 20), dtype="f4", dimension_names=("time", dim, "lon")
    )
    a[:, :4] = np.random.default_rng(0).normal(size=(20, 4, 40))
    r = checkup(str(p))
    assert list(found(r)) == [kind] and r.needs_look == (kind == "layer")
    if kind == "layer":
        assert found(r)[kind].message.endswith(f"{dim} 4..5")


def test_land_next_to_a_missing_level(tmp_path):
    p = tmp_path / "s"
    a = zarr.open_group(p, mode="w", zarr_format=3).create_array(
        "so", shape=(20, 5, 40), chunks=(1, 1, 20), dtype="f4", dimension_names=("time", "depth", "x")
    )
    a[:, :4] = np.random.default_rng(0).normal(size=(20, 4, 40))
    a[:, 0, :20] = 0
    f = found(checkup(str(p)), "so")
    assert set(f) == {"layer", "never-written"} and f["never-written"].message.startswith("1 of 8 positions")


def test_layer_names():
    for dim in (
        "ensemble_member",
        "member_id",
        "number",
        "realization",
        "lead_time",
        "prediction_timedelta",
        "level",
        "lev",
        "plev",
        "olevel",
        "deptht",
        "isobaricInhPa",
        "pressure_level",
        "soil_layer",
    ):
        assert LAYER.search(dim), dim
    for dim in (
        "time",
        "lat",
        "longitude",
        "x",
        "y",
        "ncells",
        "nlat",
        "i",
        "j",
        "station",
        "density",
        "dim0",
    ):
        assert not LAYER.search(dim), dim


def test_one_thing_is_not_plural():
    assert count(1, "arrays") == "1 array"
    assert count(0, "arrays") == "0 arrays"
    assert count(1, "shards", "are") == "1 shard is"
    assert count(2, "chunks", "lie") == "2 chunks lie"


@both
@pytest.mark.parametrize("longer", [False, True])
def test_uncompressed_chunk_of_the_wrong_size(tmp_path, fmt, longer):
    p = write(tmp_path / "s", fmt, nt=NT - 3, compressors=None)  # the last chunk is stored in full too
    assert not checkup(str(p)).needs_look
    raw = chunk(p, fmt, 5).read_bytes()
    chunk(p, fmt, 5).write_bytes(raw + b"x" if longer else raw[:-1])
    r = checkup(str(p))
    f = found(r)
    assert list(f) == ["wrong-size"] and r.needs_look
    assert f["wrong-size"].examples == [[5, 0, 0]] and "exactly 64000 bytes" in f["wrong-size"].message


def test_stored_size():
    p3 = {
        "zarr_format": 3,
        "shape": [8],
        "data_type": "float32",
        "chunk_key_encoding": {"name": "default"},
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4]}},
    }
    sizes = {
        ("bytes",): 16,
        ("transpose", "bytes"): 16,
        ("bytes", "crc32c"): 20,
        ("bytes", "zstd"): None,
        ("bytes", "numcodecs.shuffle"): None,
    }
    for codecs, size in sizes.items():
        assert parse_meta(p3 | {"codecs": [{"name": c} for c in codecs]}, {}).stored == size
    assert parse_meta(p3 | {"data_type": "string", "codecs": [{"name": "vlen-utf8"}]}, {}).stored is None
    p2 = {"zarr_format": 2, "shape": [8], "chunks": [4], "dtype": "<f4", "compressor": None, "filters": None}
    assert parse_meta(p2, {}).stored == 16
    assert parse_meta(p2 | {"filters": [{"id": "delta"}]}, {}).stored is None
    assert parse_meta(p2 | {"dtype": "|O"}, {}).stored is None


@both
def test_json_lists_every_missing_chunk(tmp_path, capsys, fmt):
    p = write(tmp_path / "s", fmt, chunks=(1, 20, 40))  # 200 x 2 x 1 chunks
    lost = [(t, 1, 0) for t in range(30, 180)] + [(5, 0, 0), (5, 1, 0), (6, 0, 0)]
    for pos in lost:
        (p / "tas" / (".".join(map(str, pos)) if fmt == 2 else "c/" + "/".join(map(str, pos)))).unlink()
    assert main([str(p), "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    tas, time = report["arrays"]
    numbers = [n for a, b in tas["missing"] for n in range(a, b + 1)]
    assert sorted(lost) == [tuple(map(int, x)) for x in np.transpose(np.unravel_index(numbers, (200, 2, 1)))]
    assert tas["missing"][0] == [10, 12] and time["missing"] == []
    assert report["version"] == version("zarr-checkup")
    assert datetime.now(UTC) - datetime.fromisoformat(report["checked"]) < timedelta(minutes=5)


def test_gaps():
    assert gaps(np.array([[1, 0], [0, 1]]), [2, 3]) == [[0, 0], [2, 2], [4, 5]]
    assert gaps(np.zeros((0, 2), dtype=int), [2, 3]) == [[0, 5]]
    assert gaps(np.zeros((0, 0), dtype=int), []) == [[0, 0]] and gaps(np.zeros((1, 0), dtype=int), []) == []


def test_a_crash_has_its_own_exit_code(tmp_path, capsys, monkeypatch):
    def crash(*args, **kw):
        raise ZeroDivisionError("planted")

    monkeypatch.setattr("zarr_checkup.cli.checkup", crash)
    assert main([str(tmp_path)]) == 3
    out = capsys.readouterr()
    assert not out.out and "planted" in out.err and "unexpected error" in out.err


def test_known_limits_of_damaged_and_uncompressed_chunks(tmp_path):
    """Not wanted, but documented in docs/rules.md: change both together."""
    p = write(tmp_path / "damaged", 3)
    raw = bytearray(chunk(p, 3, 5).read_bytes())
    raw[500:600] = b"x" * 100
    chunk(p, 3, 5).write_bytes(raw)
    q = write(tmp_path / "raw", 3, data=np.full((NT, 40, 40), np.nan, "f4"), compressors=None)
    assert not any(a.findings for s in (p, q) for a in checkup(str(s), sample=3).arrays)


@both
def test_chunk_number_beyond_64_bits_is_outside(tmp_path, fmt):
    p = write(tmp_path / "s", fmt)
    for number in (2**63 - 1, 2**63, 10**30):
        extra = chunk(p, fmt, number)
        extra.parent.mkdir(parents=True, exist_ok=True)
        extra.write_bytes(b"x")
    f = found(checkup(str(p)))
    assert set(f) == {"outside"} and "3 chunks" in f["outside"].message


@pytest.mark.parametrize("digit", ["\u0663", "\uff13", "\u00b3"])  # Arabic, full width and superscript 3
@both
def test_only_ascii_digits_are_chunk_numbers(tmp_path, fmt, digit):
    p = write(tmp_path / "s", fmt)
    other = chunk(p, fmt, digit)
    if fmt == 2:
        chunk(p, fmt, 3).rename(other)
    else:
        (p / "tas/c/3").rename(p / "tas/c" / digit)
    assert "1 of 20" in found(checkup(str(p)))["missing"].message


def test_damaged_array_without_metadata_at_the_root(tmp_path, capsys):
    (tmp_path / "s" / "tas").mkdir(parents=True)
    (tmp_path / "s" / "tas" / "zarr.json").write_text("{")
    r = checkup(str(tmp_path / "s"))
    assert [f.kind for f in r.findings if f.kind != "no-arrays"] == ["damaged"] and "tas" in r.findings[
        0
    ].message
    assert main([str(tmp_path / "s")]) == 1 and "metadata of tas" in capsys.readouterr().out
    # A folder that has nothing to do with Zarr is still refused.
    (tmp_path / "other").mkdir()
    with pytest.raises(CheckupError, match="no Zarr metadata"):
        checkup(str(tmp_path / "other"))


class Flaky:
    """Replaces obstore.list: the listing of one array breaks off after `good` names, `times` times."""

    def __init__(self, name, times, good=3):
        self.name, self.times, self.good, self.offsets, self.list = name, times, good, [], obstore.list

    def __call__(self, store, prefix=None, *, offset=None, chunk_size=50):
        pages = self.list(store, prefix, offset=offset, chunk_size=chunk_size)
        if prefix != self.name:
            yield from pages
            return
        self.offsets.append(offset)
        if len(self.offsets) > self.times:
            yield from pages
            return
        yield [o for page in pages for o in page][: self.good]
        raise obstore.exceptions.GenericError("response body error")


@pytest.fixture
def remote(tmp_path, monkeypatch):
    """A healthy store in memory, which is listed like a bucket. Waiting takes no time; the pauses are returned."""
    p, store, pauses = write(tmp_path / "s"), MemoryStore(), []
    for f in p.rglob("*"):
        if f.is_file():
            obstore.put(store, f.relative_to(p).as_posix(), f.read_bytes())
    monkeypatch.setattr("zarr_checkup.core.open_store", lambda *a, **k: store)
    monkeypatch.setattr("zarr_checkup.store.time.sleep", pauses.append)
    return pauses


def test_a_broken_listing_is_continued(remote, monkeypatch):
    flaky = Flaky("tas", times=2)
    monkeypatch.setattr("zarr_checkup.store.obstore.list", flaky)
    r = checkup("memory")
    assert not r.needs_look
    assert {a.name: (a.present, a.expected) for a in r.arrays} == {"tas": (20, 20), "time": (1, 1)}
    assert remote == list(PAUSES)
    assert flaky.offsets[0] is None and None not in flaky.offsets[1:]  # not from the start again
    assert len(set(flaky.offsets)) == 3


def test_an_array_that_cannot_be_listed_is_skipped(remote, monkeypatch):
    """It has no `missing` finding, and the others are still checked."""
    monkeypatch.setattr("zarr_checkup.store.obstore.list", Flaky("tas", times=99))
    r = checkup("memory")
    assert set(found(r)) == {"skipped"} and found(r)["skipped"].level == "check"
    assert "response body error" in found(r)["skipped"].message
    assert found(r, "time") == {} and next(a for a in r.arrays if a.name == "time").present == 1


def test_a_store_where_nothing_can_be_listed_is_not_checked(remote, monkeypatch, capsys):
    monkeypatch.setattr("zarr_checkup.store.obstore.list", Flaky("tas", times=99))
    assert main(["memory", "--array", "tas"]) == 2
    assert "can't list" in capsys.readouterr().err


def test_after_a_failed_part_the_rest_of_the_array_is_left_alone(remote, monkeypatch):
    flaky = Flaky("tas", times=99, good=0)
    monkeypatch.setattr("zarr_checkup.store.obstore.list", flaky)
    monkeypatch.setattr("zarr_checkup.store.PART", 2)  # 10 parts
    assert set(found(checkup("memory", workers=1))) == {"skipped"}
    assert len(flaky.offsets) == 1 + len(PAUSES)


def test_workers_option_limits_the_requests(tmp_path, monkeypatch):
    seen = []

    class Pool(ThreadPoolExecutor):
        def __init__(self, n):
            seen.append(n)
            super().__init__(n)

    monkeypatch.setattr("zarr_checkup.core.ThreadPoolExecutor", Pool)
    p = str(write(tmp_path / "s"))
    assert main([p, "--workers", "2", "--sample", "1"]) == 0
    assert main([p]) == 0
    assert seen == [2, 2, WORKERS]


def wide(path, fmt, lost=(), nt=NT):
    """60 x 60 cells in chunks of 40 x 40, so most places are cut off by the edge of the array."""
    data = np.random.default_rng(0).normal(280, 10, (nt, 60, 60)).astype("f4")
    data[list(lost), 40:, 40:] = np.nan
    return str(write(path, fmt, nt=nt, data=data, chunks=(CT, 40, 40)))


@both
def test_chunks_cut_off_in_space_are_compared(tmp_path, fmt):
    assert not checkup(wide(tmp_path / "healthy", fmt)).needs_look
    f = found(checkup(wide(tmp_path / "s", fmt, lost=range(50, 60)), sample=1))
    assert set(f) == {"small"}
    assert f["small"].examples == [[5, 1, 1]] and "all NaN" in f["small"].sample


@both
def test_chunks_larger_than_the_map_are_compared(tmp_path, fmt):
    """Every chunk reaches past the edge of the array."""
    data = np.random.default_rng(0).normal(280, 10, (NT, 40, 40)).astype("f4")
    assert not checkup(str(write(tmp_path / "healthy", fmt, data=data, chunks=(CT, 64, 64)))).needs_look
    data[50:60] = np.nan
    r = checkup(str(write(tmp_path / "s", fmt, data=data, chunks=(CT, 64, 64))))
    assert set(found(r)) == {"small"}


@both
def test_constant_array_with_cut_off_chunks(tmp_path, fmt):
    data = np.full((NT, 60, 60), np.nan, "f4")
    r = checkup(str(write(tmp_path / "s", fmt, data=data, chunks=(CT, 40, 40))))
    assert set(found(r)) == {"constant"}


def test_sample_reads_the_part_of_a_shard_inside_the_array(tmp_path, monkeypatch):
    monkeypatch.setattr("zarr_checkup.sample.MAX_READ", 5 * 1600 * 4)
    data = np.random.default_rng(0).normal(280, 10, (NT, 40, 40)).astype("f4")
    data[50:60] = np.nan
    p = write(tmp_path / "s", 3, data=data, chunks=(5, 40, 40), shards=(CT, 160, 160))
    f = found(checkup(str(p), sample=1))
    assert set(f) == {"small"} and "all NaN" in f["small"].sample


def test_report_says_when_sizes_were_not_checked(tmp_path, capsys):
    data = np.random.default_rng(0).normal(280, 10, (NT, 4, 4)).astype("f4")
    p = str(write(tmp_path / "small", data=data, chunks=(CT, 4, 4)))
    assert main([p]) == 0
    assert "Sizes of chunks not checked (chunks below 10,000 bytes): tas" in capsys.readouterr().out
    p = str(write(tmp_path / "raw", compressors=None))
    assert main([p]) == 0
    assert "Sizes of chunks not checked (no known compression): tas" in capsys.readouterr().out
    assert main([str(write(tmp_path / "s"))]) == 0
    assert "not checked" not in capsys.readouterr().out


def healthy(*shape):
    return np.random.default_rng(0).normal(280, 10, shape).astype("f4")


@pytest.mark.parametrize("compressors", [Blosc(cname="lz4"), Zstd(level=3)])
def test_chunks_that_are_mostly_padding_are_not_judged(tmp_path, compressors):
    """The size depends on how well the padding compresses, so a healthy chunk and an empty one look alike."""
    options = {"chunks": (CT, 400, 400), "compressors": compressors}
    r = checkup(str(write(tmp_path / "all", data=healthy(NT, 40, 40), **options)))
    assert found(r) == {} and r.arrays[0].sizes_not_checked == "chunks mostly outside the array"
    options["chunks"] = (CT, 90, 90)  # 100 x 100 cells: only the first position is well inside
    r = checkup(str(write(tmp_path / "some", data=healthy(NT, 100, 100), **options)))
    assert found(r) == {} and r.arrays[0].sizes_not_checked == "3 of 4 positions hold too little data"


@pytest.mark.parametrize("compressors", [Blosc(cname="lz4"), Zstd(level=3)])
def test_an_empty_chunk_with_a_quarter_inside_is_found(tmp_path, compressors):
    data = healthy(NT, 60, 60)
    data[50:60, 40:, 40:] = np.nan
    r = checkup(str(write(tmp_path / "s", data=data, chunks=(CT, 40, 40), compressors=compressors)))
    assert set(found(r)) == {"small"} and r.arrays[0].sizes_not_checked == ""


def test_sparse_tiles_of_different_extent_are_not_constant(tmp_path):
    data = np.zeros((1, 721, 1440), "f4")
    data[0, 100:103, 200:230] = healthy(3, 30)
    data[0, 300, 1200:1210] = healthy(10)
    r = checkup(str(write(tmp_path / "s", nt=1, data=data, chunks=(1, 800, 1000), fill=0)))
    assert set(found(r)) == {"sparse"}


def test_absurd_chunk_shape_does_not_stop_the_check(tmp_path):
    p = write(tmp_path / "s")
    for doc in (p / ".zmetadata", p / "tas" / ".zarray"):
        meta = json.loads(doc.read_text())
        (meta["metadata"]["tas/.zarray"] if "metadata" in meta else meta)["chunks"] = [10, 2**31, 2**40]
        doc.write_text(json.dumps(meta))
    r = checkup(str(p))
    assert {a.name for a in r.arrays} == {"tas", "time"}


def test_bounds_in_one_chunk_longer_than_the_time_axis(tmp_path):
    p = write(tmp_path / "s")
    hours = np.arange(8760)
    b = zarr.open_group(p).create_array(
        "time_bnds", shape=(8760, 2), chunks=(100000, 2), dtype="i8", compressors=Blosc(cname="lz4")
    )
    b[:] = np.stack([hours, hours + 1], axis=1)
    b.attrs["_ARRAY_DIMENSIONS"] = ["time", "bnds"]
    zarr.consolidate_metadata(p)
    assert found(checkup(str(p)), "time_bnds") == {}


@both
def test_short_last_step_does_not_count_as_too_little_data(tmp_path, fmt):
    r = checkup(wide(tmp_path / "s", fmt, lost=range(50, 60), nt=NT + 1))
    assert set(found(r)) == {"small"} and r.arrays[0].sizes_not_checked == ""


def add_cells(path, name, dims=("cell",), attrs=None, values=None):
    """A field on 49152 cells in rings of equal latitude, as on a HEALPix grid: it compresses below 1 %."""
    values = np.repeat(np.linspace(-89, 89, 192), 256) if values is None else values
    a = zarr.open_group(path, mode="a").create_array(
        name,
        shape=values.shape,
        chunks=values.shape,
        dtype="f8",
        dimension_names=dims,
        fill_value=np.nan,
        config={"write_empty_chunks": True},
    )
    a[:] = values
    a.attrs.update(attrs or {})


@pytest.mark.parametrize(
    "name, attrs",
    [
        ("latitude", {}),
        ("clat", {"standard_name": "latitude"}),
        ("clat", {"units": "degrees_north"}),
        ("clat", {"units": "degree_north"}),
    ],
)
def test_latitudes_of_cells_are_a_coordinate(tmp_path, name, attrs):
    p = write(tmp_path / "s", 3)
    add_cells(p, name, attrs=attrs)
    r = checkup(str(p))
    assert found(r, name) == {} and not r.needs_look
    (p / name / "c" / "0").unlink()
    assert set(found(checkup(str(p)), name)) == {"empty"}


@pytest.mark.parametrize(
    "name, dims, attrs",
    [
        ("orog", ("cell",), {"units": "m", "standard_name": ["latitude"]}),
        ("latitude", ("time_counter",), {"standard_name": "latitude"}),  # of a ship, say
    ],
)
def test_other_fields_are_still_judged(tmp_path, name, dims, attrs):
    p = write(tmp_path / "s", 3)
    add_cells(p, name, dims, attrs, np.full(49152, np.nan))
    assert set(found(checkup(str(p)), name)) == {"constant"}


def test_latitude_without_dimension_names(tmp_path):
    """It may be the track of a ship, so the report says that its sizes were not checked."""
    p = write(tmp_path / "s", 3)
    add_cells(p, "latitude", None, values=np.full(49152, np.nan))
    add_cells(p, "lat", ("cell",))
    r = checkup(str(p))
    why = {a.name: a.sizes_not_checked for a in r.arrays}
    assert found(r, "latitude") == {} and "no names" in why["latitude"] and why["lat"] == ""
