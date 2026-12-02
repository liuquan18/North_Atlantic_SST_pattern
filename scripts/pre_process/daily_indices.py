"""
The daily ERA5 indices of 17_era5_daily_indices.sh: the SST box means MED and
NAL and their difference (the box-difference index, built as
sst_pattern_correlation/03_box_difference.py builds the seasonal one: 0.25 deg
-> 1 deg coarsening with the minimum ocean fraction, the common 1 deg ocean
mask, cos-lat weighted box means), and the precipitation box means over
30W-0, 40-60N (west, the North-East Atlantic) and 0-30E, 40-60N (east,
Europe), land and sea, with their difference east - west. Absolute values;
anomalies are formed in the figure script.

Output: data/precip/era5_daily_sst_precip_indices.nc, daily time axis
(April-October of each year), variables sst_med, sst_nal, bd (degC),
pr_w, pr_e, pr_ew (mm/day).
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, "/work/mh0033/m300883/North_Atlantic_SST_pattern")
import src.pattern_2026 as p2

WORK = os.environ.get("WORK", "/scratch/m/m300883/nalt2026/daily_idx")
OUT = p2.PROJECT_ROOT / "data" / "precip" / "era5_daily_sst_precip_indices.nc"
#: the precipitation boxes, land and sea
PR_BOXES = {"w": {"lon": (-30.0, 0.0), "lat": (40.0, 60.0), "detail": "40–60°N, 30°W–0°"},
            "e": {"lon": (0.0, 30.0), "lat": (40.0, 60.0), "detail": "40–60°N, 0°–30°E"}}


def dates(da):
    """The calendar days of `da`'s time axis (the stamps are 11:30 / 12:30 of the day itself)."""
    return pd.DatetimeIndex(da.time.values).normalize()


def sst_year(f, mask):
    with xr.open_dataset(f) as ds:
        sst = ds[[v for v in ds.data_vars if {"lat", "lon"} <= set(ds[v].dims)][0]]
        sst = sst.squeeze(drop=True).load()
    coarse = p2.coarsen_to_1deg(sst)
    np.testing.assert_allclose(coarse.lat, mask.lat)
    np.testing.assert_allclose(coarse.lon, mask.lon)
    parts = p2.dipole_index(coarse.assign_coords(lat=mask.lat, lon=mask.lon), mask)
    return pd.DataFrame({"sst_med": parts["med"].values, "sst_nal": parts["nal"].values,
                         "bd": parts["index"].values}, index=dates(sst))


def pr_year(f):
    """Cos-lat weighted means over the two PR_BOXES and their difference east - west."""
    with xr.open_dataset(f) as ds:
        pr = ds[[v for v in ds.data_vars if {"lat", "lon"} <= set(ds[v].dims)][0]]
        pr = pr.squeeze(drop=True).load()
    m = {k: p2.area_mean(pr, p2.in_box(pr, b)).values for k, b in PR_BOXES.items()}
    return pd.DataFrame({"pr_w": m["w"], "pr_e": m["e"], "pr_ew": m["e"] - m["w"]},
                        index=dates(pr))


def main():
    with xr.open_dataset(p2.RESULT_DIR / "ocean_mask_1deg.nc") as ds:
        mask = ds.ocean_mask.load()
    lat = (min(b["lat"][0] for b in p2.DIPOLE_BOXES.values()),
           max(b["lat"][1] for b in p2.DIPOLE_BOXES.values()))
    lon = (min(b["lon"][0] for b in p2.DIPOLE_BOXES.values()),
           max(b["lon"][1] for b in p2.DIPOLE_BOXES.values()))
    mask = mask.sel(lat=slice(*lat), lon=slice(*lon))

    sst = pd.concat([sst_year(f, mask) for f in sorted(glob.glob(f"{WORK}/sst/sst_*.nc"))])
    pr = pd.concat([pr_year(f) for f in sorted(glob.glob(f"{WORK}/pr2/pr_*.nc"))])
    df = sst.join(pr, how="outer")
    df.index.name = "time"
    n = df.groupby(df.index.year).size()
    if not (n == 214).all():
        raise SystemExit(f"years without 214 April-October days: {n[n != 214].to_dict()}")
    if df.isna().any().any():
        raise SystemExit(f"missing values: {df.isna().sum().to_dict()}")

    ds = xr.Dataset.from_dataframe(df)
    for v, units, name in [("sst_med", "degC", "MED box mean SST"),
                           ("sst_nal", "degC", "NAL box mean SST"),
                           ("bd", "degC", f"SST box difference {p2.DIPOLE_LABEL}"),
                           ("pr_w", "mm/day", "precipitation, 30W-0, 40-60N, land and sea"),
                           ("pr_e", "mm/day", "precipitation, 0-30E, 40-60N, land and sea"),
                           ("pr_ew", "mm/day", "precipitation difference east - west")]:
        ds[v] = ds[v].astype("float32").assign_attrs(units=units, long_name=name)
    ds.attrs["description"] = ("ERA5 daily SST box means (the 1 deg ocean mask of the SST "
                               "pattern correlation) and precipitation box means, April-October; "
                               "pre_process/17_era5_daily_indices.sh")
    ds.to_netcdf(OUT, encoding={"time": {"units": "days since 1940-01-01", "dtype": "f8"}})
    print(f"wrote {OUT}: {len(df)} days, {df.index.year.min()}-{df.index.year.max()}")


if __name__ == "__main__":
    main()
