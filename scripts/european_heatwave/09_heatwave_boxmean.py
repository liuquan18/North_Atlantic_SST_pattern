"""
Daily regional heatwave days over hw.MEAN_BOX (southern Europe, 35-60N,
10W-30E), ERA5, May-September 1940-2026.

Per grid point the heatwave days are those of 05_heatwave_metrics.py (Xu et
al. 2026: >=3 consecutive days above the calendar-day 90th-percentile Tmax
anomaly, May-Sep detection), climatology and threshold recomputed the same
way from the same Tmax, so the events are exactly the ones counted in
data/heatwave/era5_heatwave_eu025.nc `hwd` (checked here, grid point by grid
point and year by year). A day is a regional heatwave day when at
least hw.BOX_FRACTION (20%) of the box's land area (ERA5 land-sea mask > 0.5,
cos-latitude weights) is inside a heatwave.

Output: data/heatwave_boxmean/era5_heatwave_boxmean.nc, dim time (May-Sep days):
  frac       share of the box's land area in a heatwave            [0, 1]
  hw_day     frac >= BOX_FRACTION                                   0/1
  tmax_anom  area-mean Tmax anomaly over the box's land, against the
             1991-2020 calendar-day mean of each grid point         degC

Needs the daily Tmax of 01_era5_tmax.sh on scratch (rerun it if purged; ~1.5 h).
Cost: ~2 min, ~10k land points x 18.6k days.

Usage: python3 09_heatwave_boxmean.py [dataset key]   (default ERA5; any key of
hw.DATASETS: member datasets (EERIE r1-r3, MPI-GE r1-50 on its native T63 grid)
get a member dimension. For the models every complete season of the Tmax on
scratch is used (fig 46 needs EERIE r2/r3 back to 1975, before their metrics
start); the hwd cross-check runs where the metrics file has the season. Control runs
(hw.CONTROL_RUNS) take climatology and threshold over ALL their years, so they are
not checked against the 1991-2020 metrics.
"""
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, "/work/mh0033/m300883/North_Atlantic_SST_pattern")
sys.path.insert(0, str(Path(__file__).resolve().parent))
metrics = importlib.import_module("05_heatwave_metrics")
import src.heatwave as hw


def out_file(key):
    return hw.BOX_DATA_DIR / f"{hw.DATASETS[key]}_heatwave_boxmean.nc"


def box_series(da, land, ref, label, member=None, years=None, all_years_ref=False):
    """
    Daily share of the box's land in a heatwave for one Tmax series (time, lat, lon)
    already cut to the box; `ref` the metrics file cut to the box (its threshold and
    hwd are the cross-check). Returns (time, frac, tmax_anom, n_mismatch).

    Seasons outside `years` (default: those of `ref`) are skipped. For the models the
    metrics file may not hold every season of the Tmax (EERIE r2/r3 Tmax was extended
    back to 1975 for the composites): those seasons are kept and simply not checked.
    """
    if member is not None:
        ref = ref.sel(member=member)
    da = metrics.fill_gaps(da, label)
    t = da.indexes["time"]
    doy = hw.noleap_doy(t)
    iy, ix = np.nonzero(land.values)
    x = da.values[:, iy, ix].astype(np.float64)
    # climatology and threshold recomputed in float64 as 05 does (the stored
    # float32 copies could flip a day sitting on the threshold)
    # control runs: climatology and threshold over all their years (hw.CONTROL_RUNS)
    rmask = (np.ones(len(t), bool) if all_years_ref else
             (t.year >= hw.REF_PERIOD[0]) & (t.year <= hw.REF_PERIOD[1]))
    clim = hw.daily_climatology(x, doy, rmask)
    anom = x - clim[doy]
    thr = hw.percentile_threshold(anom, doy, rmask,
                                  np.arange(hw.DETECT_DOY[0], hw.DETECT_DOY[1] + 1))
    dthr = np.nanmax(np.abs(thr[ref.doy.values] - ref.threshold.values[:, iy, ix]))
    if all_years_ref:
        # the metrics file uses REF_PERIOD: no cross-check, just how far the threshold moved
        print(f"   {label}: reference = all {len(np.unique(t.year))} years "
              f"{t.year.min()}-{t.year.max()}; threshold vs the 1991-2020 one of "
              f"{ref.attrs.get('_file', 'metrics')}: max |diff| {dthr:.2f} degC", flush=True)
    else:
        print(f"   {label} threshold vs {ref.attrs.get('_file', 'metrics')}: max |diff| "
              f"{dthr:.2e} degC (float32 storage)", flush=True)
        if dthr > 1e-3:
            raise SystemExit(f"{label}: threshold differs from the metrics file by {dthr:.3g} degC")
    w = np.cos(np.deg2rad(land.lat.values[iy]))
    ref_years = set(int(y) for y in ref.year.values if np.isfinite(ref.hwd.sel(year=y).values).any())

    days, frac, tanom = [], [], []
    bad = 0
    for y in np.unique(t.year):
        sel = t.year == y
        d = doy[sel]
        if d.min() > hw.DETECT_DOY[0] or d.max() < hw.DETECT_DOY[1]:
            print(f"   {label} {y}: May-Sep not complete, skipped")
            continue
        if years is None and y not in ref_years:
            print(f"   {label} {y}: not in the metrics file, skipped")
            continue
        if years is not None and not (years[0] <= y <= years[1]):
            continue
        flags = hw.heatwave_days(anom[sel], thr[d], d)
        jja = (d >= hw.JJA_DOY[0]) & (d <= hw.JJA_DOY[1])
        if y in ref_years and not all_years_ref:
            hwd_ref = ref.hwd.sel(year=y).values[iy, ix]
            bad += int((flags[jja].sum(0) != hwd_ref).sum())
        win = (d >= hw.DETECT_DOY[0]) & (d <= hw.DETECT_DOY[1])
        days.append(t[sel][win])
        frac.append(hw.area_fraction(flags[win], w))
        a = anom[sel][win]
        tanom.append(np.nansum(a * w, 1) / (np.isfinite(a) * w).sum(1))
    time = np.concatenate([np.asarray(d) for d in days])
    return time, np.concatenate(frac), np.concatenate(tanom), bad, len(iy)


def to_dataset(time, frac, tanom, key, land_desc, ref_desc="1991-2020"):
    ds = xr.Dataset(
        {"frac": ("time", frac.astype(np.float32)),
         "hw_day": ("time", (frac >= hw.BOX_FRACTION).astype(np.int8)),
         "tmax_anom": ("time", tanom.astype(np.float32))},
        coords={"time": time})
    ds.frac.attrs = dict(long_name=f"share of the land area of {hw.MEAN_BOX_LABEL} in a heatwave",
                         units="1")
    ds.hw_day.attrs = dict(long_name=f"regional heatwave day: frac >= {hw.BOX_FRACTION}", units="1")
    ds.tmax_anom.attrs = dict(long_name=f"area-mean daily Tmax anomaly over the land of "
                                        f"{hw.MEAN_BOX_LABEL}", units="degC")
    ds.attrs = dict(
        title=f"Daily regional heatwave days, {key}",
        box=f"{hw.MEAN_BOX_LABEL}, land only ({land_desc}), cos-latitude weights",
        heatwave=("Xu et al. 2026 per grid point, climatology and threshold of "
                  f"{hw.metrics_file(key).name} (1991-2020)" if ref_desc == "1991-2020" else
                  f"Xu et al. 2026 per grid point, climatology and threshold over {ref_desc} "
                  "(control run: all model years)"),
        box_fraction=hw.BOX_FRACTION)
    return ds


def report(ds, key):
    jja = ds.time.dt.month.isin([6, 7, 8])
    hwd = ds.hw_day.where(jja)
    per_year = hwd.groupby("time.year").sum()
    if "member" in per_year.dims:
        per_year = per_year.sum("member")
    top = per_year.to_series().sort_values(ascending=False).head(8)
    print(f"   JJA regional heatwave days: {int(per_year.sum())} in {per_year.sizes['year']} summers"
          + ("" if "member" not in ds.dims else f" ({ds.sizes['member']} members pooled)"))
    print("   most: " + ", ".join(f"{y}: {int(v)}" for y, v in top.items()))
    print(f"   -> {out_file(key)}")


def tmax_files(key, member=None):
    d = metrics.HW_WORK / hw.DATASETS[key]
    if key in hw.NATIVE:
        return [d / f"tmax_r{member}.nc"]
    if member is not None:
        d = d / f"r{member}"
    return sorted(d.glob("tmax_[12][0-9][0-9][0-9].nc"))


def main(key="ERA5"):
    native = key in hw.NATIVE
    box = dict(lat=slice(*hw.MEAN_BOX["lat"]), lon=slice(*hw.MEAN_BOX["lon"]))
    ref = xr.open_dataset(hw.metrics_file(key))
    land = metrics.load_land(key)
    if native:
        # MPI-GE: native T63 cells whose centres fall in the box (1.875 deg)
        lat = ref.lat.sortby(ref.lat)
        box = dict(lat=slice(*hw.MEAN_BOX["lat"]) if lat[0] == ref.lat[0] else
                   slice(*hw.MEAN_BOX["lat"][::-1]), lon=slice(*hw.MEAN_BOX["lon"]))
    ref = ref.sel(**box)
    ref.attrs["_file"] = hw.metrics_file(key).name
    land = land.sel(**box)
    land_desc = ("model land fraction > 50 %, native T63 cells" if native else
                 "ERA5 land-sea mask > 0.5")
    members = (list(range(1, metrics.N_MEMBERS + 1)) if native else hw.MEMBERS.get(key))
    #: the model composites (fig 46) use every complete season of the Tmax, not only the
    #: seasons of the metrics file; ERA5 keeps its old behaviour (seasons of the metrics file)
    years = None if key == "ERA5" else ((1940, 2026) if native else (0, 9999))

    parts, bad = [], 0
    for m in (members or [None]):
        files = tmax_files(key, m)
        if not files or not all(f.exists() for f in files):
            raise SystemExit(f"{key}: no daily Tmax in {files[0].parent if files else 'HW_WORK'}; "
                             "run the matching european_heatwave Tmax stage first")
        label = key if m is None else f"{key} r{m}"
        da = metrics.open_tmax(files)
        if native:
            da = da.sel(time=(da.time.dt.year >= 1940) & (da.time.dt.year <= 2026))
        da = da.sel(lat=land.lat, lon=land.lon, method="nearest", tolerance=1e-3).load()
        da = da.assign_coords(lat=land.lat, lon=land.lon)
        ctrl = key in hw.CONTROL_RUNS
        time, frac, tanom, b, npts = box_series(da, land, ref, label, m, years, all_years_ref=ctrl)
        bad += b
        yrs = pd.DatetimeIndex(time).year
        ds_m = to_dataset(time, frac, tanom, key, land_desc,
                          f"{yrs.min()}-{yrs.max()}" if ctrl else "1991-2020")
        parts.append(ds_m if m is None else ds_m.expand_dims(member=[m]))
        print(f"{label}: {npts} land points, {ds_m.sizes['time']} May-Sep days", flush=True)
    if bad:
        raise SystemExit(f"{key}: {bad} (grid point, year) pairs differ from hwd in "
                         f"{hw.metrics_file(key).name}: Tmax on scratch is not what 05 used")
    ds = parts[0] if members is None else xr.concat(parts, "member", join="outer")
    ds.attrs = parts[0].attrs
    hw.BOX_DATA_DIR.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(out_file(key))
    print(f"{key}: " + ("control run, reference = all years (no hwd check against the 1991-2020 "
                        "metrics)" if key in hw.CONTROL_RUNS else
                        "hwd check passed where the metrics file has the season"))
    report(ds, key)


if __name__ == "__main__":
    main(*sys.argv[1:2])
