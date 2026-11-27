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
hw.DATASETS on the eu025 grid without members works the same way)
"""
import importlib
import sys
from pathlib import Path

import numpy as np
import xarray as xr

sys.path.insert(0, "/work/mh0033/m300883/North_Atlantic_SST_pattern")
sys.path.insert(0, str(Path(__file__).resolve().parent))
metrics = importlib.import_module("05_heatwave_metrics")
import src.heatwave as hw


def out_file(key):
    return hw.BOX_DATA_DIR / f"{hw.DATASETS[key]}_heatwave_boxmean.nc"


def main(key="ERA5"):
    if key in hw.MEMBERS or key in hw.NATIVE:
        raise SystemExit(f"{key}: member / native-grid datasets not implemented here yet")
    box = dict(lat=slice(*hw.MEAN_BOX["lat"]), lon=slice(*hw.MEAN_BOX["lon"]))
    ref = xr.open_dataset(hw.metrics_file(key)).sel(**box)
    land = metrics.load_land(key).sel(**box)
    files = sorted((metrics.HW_WORK / hw.DATASETS[key]).glob("tmax_[12][0-9][0-9][0-9].nc"))
    if not files:
        raise SystemExit(f"{key}: no daily Tmax in {metrics.HW_WORK / hw.DATASETS[key]}; "
                         "run 01_era5_tmax.sh first")
    da = metrics.fill_gaps(metrics.open_tmax(files).sel(**box).load(), key)
    t = da.indexes["time"]
    doy = hw.noleap_doy(t)

    iy, ix = np.nonzero(land.values)
    x = da.values[:, iy, ix].astype(np.float64)
    # climatology and threshold recomputed in float64 as 05 does (the stored
    # float32 copies could flip a day sitting on the threshold)
    rmask = (t.year >= hw.REF_PERIOD[0]) & (t.year <= hw.REF_PERIOD[1])
    clim = hw.daily_climatology(x, doy, rmask)
    anom = x - clim[doy]
    thr = hw.percentile_threshold(anom, doy, rmask,
                                  np.arange(hw.DETECT_DOY[0], hw.DETECT_DOY[1] + 1))
    dthr = np.nanmax(np.abs(thr[ref.doy.values] - ref.threshold.values[:, iy, ix]))
    print(f"   threshold vs {hw.metrics_file(key).name}: max |diff| {dthr:.2e} degC (float32 storage)")
    w = np.cos(np.deg2rad(land.lat.values[iy]))

    days, frac, tanom = [], [], []
    bad = 0
    for y in np.unique(t.year):
        sel = t.year == y
        d = doy[sel]
        if d.min() > hw.DETECT_DOY[0] or d.max() < hw.DETECT_DOY[1] or y not in ref.year:
            print(f"   {key} {y}: May-Sep not complete, skipped")
            continue
        flags = hw.heatwave_days(anom[sel], thr[d], d)
        jja = (d >= hw.JJA_DOY[0]) & (d <= hw.JJA_DOY[1])
        hwd_ref = ref.hwd.sel(year=y).values[iy, ix]
        bad += int((flags[jja].sum(0) != hwd_ref).sum())
        win = (d >= hw.DETECT_DOY[0]) & (d <= hw.DETECT_DOY[1])
        days.append(t[sel][win])
        frac.append(hw.area_fraction(flags[win], w))
        a = anom[sel][win]
        tanom.append(np.nansum(a * w, 1) / (np.isfinite(a) * w).sum(1))
    if bad:
        raise SystemExit(f"{key}: {bad} (grid point, year) pairs differ from hwd in "
                         f"{hw.metrics_file(key).name}: Tmax on scratch is not what 05 used")
    time = np.concatenate([np.asarray(d) for d in days])
    frac = np.concatenate(frac)
    ds = xr.Dataset(
        {"frac": ("time", frac.astype(np.float32)),
         "hw_day": ("time", (frac >= hw.BOX_FRACTION).astype(np.int8)),
         "tmax_anom": ("time", np.concatenate(tanom).astype(np.float32))},
        coords={"time": time})
    ds.frac.attrs = dict(long_name=f"share of the land area of {hw.MEAN_BOX_LABEL} in a heatwave",
                         units="1")
    ds.hw_day.attrs = dict(long_name=f"regional heatwave day: frac >= {hw.BOX_FRACTION}", units="1")
    ds.tmax_anom.attrs = dict(long_name=f"area-mean daily Tmax anomaly over the land of "
                                        f"{hw.MEAN_BOX_LABEL}", units="degC")
    ds.attrs = dict(
        title=f"Daily regional heatwave days, {key}",
        box=f"{hw.MEAN_BOX_LABEL}, land only (ERA5 land-sea mask > 0.5), cos-latitude weights",
        heatwave="Xu et al. 2026 per grid point, climatology and threshold of "
                 f"{hw.metrics_file(key).name} (1991-2020)",
        box_fraction=hw.BOX_FRACTION)
    hw.BOX_DATA_DIR.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(out_file(key))

    jja = ds.time.dt.month.isin([6, 7, 8])
    per_year = ds.hw_day.where(jja, drop=True).groupby("time.year").sum()
    top = per_year.to_series().sort_values(ascending=False).head(8)
    print(f"{key}: {len(iy)} land points, {ds.sizes['time']} May-Sep days; hwd check passed")
    print(f"   JJA regional heatwave days: {int(per_year.sum())} in {per_year.sizes['year']} summers, "
          f"1991-2020 mean {float(per_year.sel(year=slice(1991, 2020)).mean()):.1f}/summer")
    print("   most: " + ", ".join(f"{y}: {int(v)}" for y, v in top.items()))
    print(f"   -> {out_file(key)}")


if __name__ == "__main__":
    main(*sys.argv[1:2])
