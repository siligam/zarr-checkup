"""Write the small store that is used in the README: three years of made-up daily data with planted faults.

Usage: uv run python docs/example_store.py example.zarr
"""

import sys

import numpy as np
import zarr

DAYS, LAT, LON = 1095, 48, 96
FIVE_DAYS = (5, LAT, LON)


def main(path: str) -> None:
    rng = np.random.default_rng(1)
    root = zarr.open_group(path, mode="w-")  # never overwrites a store
    time = root.create_array("time", shape=(DAYS,), chunks=(DAYS,), dtype="i4", dimension_names=["time"])
    time[:] = np.arange(DAYS)
    time.attrs.update({"units": "days since 2001-01-01", "calendar": "noleap"})

    def variable(name, values):
        array = root.create_array(
            name,
            shape=values.shape,
            chunks=FIVE_DAYS,
            dtype="f4",
            fill_value=np.nan,
            dimension_names=["time", "lat", "lon"],
            config={"write_empty_chunks": True},
        )
        array[:] = values

    def noise(mean, spread):
        return rng.normal(mean, spread, (DAYS, LAT, LON)).round(1).astype("f4")

    variable("tas", noise(285, 10))  # complete
    variable("huss", np.full((DAYS, LAT, LON), np.nan, dtype="f4"))  # written, but only NaN
    psl = noise(1013, 8)
    psl[500] = np.nan  # one empty day
    variable("psl", psl)
    variable("pr", noise(3, 1))
    for chunk in range(146, 152):  # 30 days were never written
        (root.store.root / "pr" / "c" / str(chunk) / "0" / "0").unlink()


if __name__ == "__main__":
    main(sys.argv[1])
