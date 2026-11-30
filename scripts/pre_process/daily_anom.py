"""
Daily anomalies for 19_era5_daily_anom.sh (see there for sources and grids).

  anom [var ...]
          the variables named (default: sst z300 pr, the three of 19; thf and slhf
          are 20_era5_daily_thf.sh's): read the April-October raw years from
          ${WORK}/raw/<var>/, form the anomaly against the smoothed 1991-2020
          calendar-day climatology (src/daily_anomaly.py), keep May-September.
          Z300, precip, thf and slhf (already on GRID_D1) are written straight to
          data/daily_anomaly/; SST (native N320 subset) goes per year to
          ${WORK}/anom/sst/ for remapping, its climatology as sst_clim.nc
          with a dummy 2001 time axis (cdo does not carry a `doy` dimension
          through a remap; 2001 is not a leap year, so date <-> noleap doy is 1:1).
  finish  gather the remapped SST years and climatology into
          data/daily_anomaly/era5_sst_daily_anom_na025.nc.

Output files: <var> (time, lat, lon) float32, <var>_clim (doy, lat, lon) float32
on doy 121-273 (1 May - 30 Sep, 365-day calendar), zlib, chunked one month by
full map so a composite over scattered days reads whole maps.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, "/work/mh0033/m300883/North_Atlantic_SST_pattern")
import src.daily_anomaly as dan
import src.heatwave as hw

WORK = Path(os.environ.get("WORK", "/scratch/m/m300883/nalt2026/daily_anom"))
OUT = dan.DATA_DIR
KEEP_DOY = hw.DETECT_DOY            # 1 May .. 30 Sep
DUMMY_YEAR = 2001
VARS = {
    "sst": dict(units="degC", long_name="daily mean sea surface temperature anomaly",
                source="ERA5 E5/sf/an/1D code 034 (ERA5T for 2026-09/10)",
                grid="GRID_NA025: 0.25 deg, 20-60N, 80W-40E; anomaly on the native N320 grid, "
                     "then remapcon"),
    "z300": dict(units="gpm", long_name="daily mean 300 hPa geopotential height anomaly",
                 source="ERA5 E5/pl/an/1D code 129 at 300 hPa / 9.80665",
                 grid="1 deg, 10-80N, 100W-60E (cell centres on x.5), remapcon from N320"),
    "pr": dict(units="mm/day", long_name="daily total precipitation anomaly",
               source="ERA5 E5/sf/fc/1D code 228 x 1000",
               grid="1 deg, 10-80N, 100W-60E (cell centres on x.5), remapcon from N320"),
    "thf": dict(units="W m-2", long_name="daily mean surface heat flux anomaly "
                                         "(latent + sensible), positive downward",
                source="ERA5 E5/sf/fc/1D codes 147 (slhf) + 146 (sshf), daily totals / 86400 "
                       "(ERA5T for 2026-09/10); ECMWF sign: positive into the surface",
                grid="1 deg, 10-80N, 100W-60E (cell centres on x.5), remapcon from N320"),
    "slhf": dict(units="W m-2", long_name="daily mean surface latent heat flux anomaly, positive downward",
                 source="ERA5 E5/sf/fc/1D code 147 (slhf), daily totals / 86400 (ERA5T for "
                        "2026-09/10); ECMWF sign: positive into the surface",
                 grid="1 deg, 10-80N, 100W-60E (cell centres on x.5), remapcon from N320"),
}
DEFAULT_ANOM = ["sst", "z300", "pr"]


def out_file(var):
    return OUT / ("era5_sst_daily_anom_na025.nc" if var == "sst" else f"era5_{var}_daily_anom_1deg.nc")


def normalise_time(da):
    """Daily stamps (11:30, 12:30) -> the date at 00:00."""
    return da.assign_coords(time=pd.DatetimeIndex(da.indexes["time"]).normalize())


def read_raw(var):
    files = sorted((WORK / "raw" / var).glob(f"{var}_[12][0-9][0-9][0-9].nc"))
    years = [int(f.stem.split("_")[-1]) for f in files]
    if years != list(range(1940, years[-1] + 1)):
        raise SystemExit(f"{var}: raw years not complete: {years[0]}..{years[-1]}, {len(years)} files")
    parts = []
    for f in files:
        with xr.open_dataset(f) as ds:
            parts.append(normalise_time(ds[var].squeeze(drop=True)).load())
    da = xr.concat(parts, "time")
    t = da.indexes["time"]
    if t.duplicated().any():
        raise SystemExit(f"{var}: duplicated days")
    for y, g in t.to_series().groupby(t.year):
        if len(g) != 214:                     # 1 Apr .. 31 Oct
            print(f"   !! {var} {y}: {len(g)} days, not 214", flush=True)
    return da


def attrs(var):
    a = VARS[var]
    return dict(a, climatology=f"{dan.CLIM_PERIOD[0]}-{dan.CLIM_PERIOD[1]} calendar-day mean, "
                               f"{dan.SMOOTH_DAYS}-day local quadratic smoothing (src/daily_anomaly.py)",
                removed="seasonal cycle only; interannual variability and trend kept")


def encoding(ds, time_chunk=31):
    enc = {}
    for v, x in ds.data_vars.items():
        chunks = tuple(min(time_chunk, n) if d in ("time", "doy") else n for d, n in x.sizes.items())
        enc[v] = dict(zlib=True, complevel=4, dtype="float32", chunksizes=chunks)
    return enc


def anom(var):
    if var != "sst" and out_file(var).exists():
        print(f"{var}: {out_file(var)} exists, skipped")
        return
    if var == "sst" and (WORK / "anom" / "sst" / "sst_clim.nc").exists():
        print("sst: native anomalies exist, skipped")
        return
    da = read_raw(var)
    t = da.indexes["time"]
    doy = hw.noleap_doy(t)
    shape = da.shape
    x = da.values.reshape(shape[0], -1)
    a, clim = dan.daily_anomaly(x, doy, dan.ref_mask(t.year))
    keep = (doy >= KEEP_DOY[0]) & (doy <= KEEP_DOY[1])
    cdoy = np.arange(KEEP_DOY[0], KEEP_DOY[1] + 1)
    a = xr.DataArray(a[keep].reshape((keep.sum(),) + shape[1:]), dims=da.dims,
                     coords={"time": t[keep], "lat": da.lat, "lon": da.lon}, name=var)
    c = xr.DataArray(clim[cdoy].astype(np.float32).reshape((len(cdoy),) + shape[1:]),
                     dims=("doy", "lat", "lon"),
                     coords={"doy": cdoy, "lat": da.lat, "lon": da.lon}, name=f"{var}_clim")
    print(f"{var}: {len(t)} days in, {int(keep.sum())} May-Sep days out; "
          f"JJA 1991-2020 mean anomaly {float(a.sel(time=a.time.dt.month.isin([6, 7, 8]) & (a.time.dt.year >= 1991) & (a.time.dt.year <= 2020)).mean()):+.4f} "
          "(~0 expected)", flush=True)
    if var == "sst":
        d = WORK / "anom" / "sst"
        for y, g in a.groupby("time.year"):
            g.to_dataset().to_netcdf(d / f"sst_{y}.nc")
        cd = c.assign_coords(doy=pd.Timestamp(f"{DUMMY_YEAR}-01-01") + pd.to_timedelta(cdoy - 1, "D"))
        cd.rename(doy="time").to_dataset().to_netcdf(d / "sst_clim.nc")
        return
    a.attrs.update(attrs(var))
    c.attrs.update(long_name=f"smoothed {dan.CLIM_PERIOD[0]}-{dan.CLIM_PERIOD[1]} calendar-day "
                             f"climatology of {var}", units=VARS[var]["units"])
    ds = xr.Dataset({var: a, f"{var}_clim": c})
    ds.to_netcdf(out_file(var), encoding=encoding(ds))
    print(f"   -> {out_file(var)}", flush=True)


def finish():
    d = WORK / "anom025" / "sst"
    files = sorted(d.glob("sst_[12][0-9][0-9][0-9].nc"))
    a = xr.concat([normalise_time(xr.open_dataset(f).sst.load()) for f in files], "time")
    with xr.open_dataset(d / "sst_clim.nc") as ds:
        c = ds["sst_clim"].load()
    c = c.rename(time="doy").assign_coords(doy=hw.noleap_doy(c.indexes["time"])).rename("sst_clim")
    a.attrs = attrs("sst")
    c.attrs = dict(long_name="smoothed 1991-2020 calendar-day climatology of SST", units="degC")
    ds = xr.Dataset({"sst": a, "sst_clim": c})
    ds.to_netcdf(out_file("sst"), encoding=encoding(ds))
    print(f"sst: {ds.sizes['time']} days, {files[0].stem}..{files[-1].stem} -> {out_file('sst')}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["anom"]:
        names = sys.argv[2:] or DEFAULT_ANOM
        unknown = set(names) - set(VARS)
        if unknown:
            raise SystemExit(f"unknown variable(s) {sorted(unknown)}; have {list(VARS)}")
        OUT.mkdir(parents=True, exist_ok=True)
        for v in names:
            anom(v)
    elif sys.argv[1:] == ["finish"]:
        finish()
    else:
        raise SystemExit("usage: daily_anom.py anom [var ...] | finish")
