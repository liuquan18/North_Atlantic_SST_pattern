"""
Reduce the daily model maps of 21_model_daily_maps.sh to what fig 46 draws, one
member at a time, so no member's daily anomalies are ever stored:

  member <ds> <D> <m>   read <D>/r<m>/{sst,pr,thf,z}_<year>.nc (GRID_D1, May-Sep),
                        form the anomaly as for ERA5 (src/daily_anomaly.py: smoothed
                        calendar-day climatology), remove each summer's June-August
                        mean point by point (the "daily anomaly" of figs 42-45),
                        then reduce over the member's regional heatwave days
                        (data/heatwave_boxmean/<hw stem>_heatwave_boxmean.nc, frac
                        >= hw.BOX_FRACTION, JJA, within YEARS) -> <D>/hwc_r<m>.nc:
                          sum_<v>, n_<v>   (lat, lon) sums and sample counts over
                                           the heatwave days, per variable (a missing
                                           Z300 year or a land SST cell just drops out)
                          sum_on_<v>, n_on_<v>  the same over days hw.ONSET_MAP_LAGS
                                           (-2..+2) around every JJA onset (hw.onsets),
                                           each onset weighted equally; n_onsets
                          sst_nal, z_eur, z_nal, thf_hf, pr_pr  (time) box means
                                           (cos lat; SST over sea cells) of every
                                           May-Sep day, for the onset composites
                          frac             (time) the member's heatwave box fraction
  stack <ds> <D> <m...> -> data/model_hw_composite/<stem>.nc, dims (member, ...)

Climatology: the smoothed calendar-day mean over all the member's years of that
variable (not 1991-2020, which the controls and EERIE r2/r3 Z300 do not all have):
it only takes out the seasonal cycle, and each summer's JJA mean is removed
afterwards anyway, so the period does not enter the departures.

Heat-flux sign check: the JJA mean latent + sensible flux over HF_BOX must be
negative (ocean losing heat, ECMWF sign), or the conversion in 21 is wrong.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, "/work/mh0033/m300883/North_Atlantic_SST_pattern")
import src.daily_anomaly as dan
import src.heatwave as hw
import src.pattern_2026 as p2

OUT_DIR = p2.PROJECT_ROOT / "data" / "model_hw_composite"
VARS = ("sst", "z", "thf", "pr")
JJA = (6, 7, 8)
#: ds -> heatwave key (src/heatwave.py DATASETS), event years, Z level label, title
DATASETS = {
    "mpige": dict(key="MPI-GE", years=(1940, 2026), zlabel="Z250", title="MPI-GE (50 members)"),
    "epoc": dict(key="ICON-EPOC-hist", years=(1990, 2026), zlabel="Z300",
                 title="ICON-EPOC hist + SSP5-8.5"),
    "epocctrl": dict(key="ICON-EPOC-ctrl", years=(1990, 2024), zlabel=None,
                     title="ICON-EPOC control (heatwaves from daily mean temperature)"),
    "eerie": dict(key="EERIE", years=(1975, 2020), zlabel="Z300", title="EERIE ICON-ESM-ER r1–r3"),
    "eeriectrl": dict(key="EERIE-ctrl", years=(1950, 2050), zlabel="Z300", title="EERIE control"),
    "sap0006": dict(key="ICON-sap-ctrl", years=(1961, 2049), zlabel=None,
                    title="ICON Sapphire control sap0006"),
}
#: box-mean series: name -> (variable, box, sea cells only)
SERIES = {
    "sst_nal": ("sst", p2.DIPOLE_BOXES["nal"]),
    "z_eur": ("z", p2.Z300_BOXES["eur"]),
    "z_nal": ("z", p2.Z300_BOXES["nal"]),
    "thf_hf": ("thf", p2.HF_BOX),
    "pr_pr": ("pr", p2.PR_BOX),
}


def out_file(ds):
    return OUT_DIR / f"{hw.DATASETS[DATASETS[ds]['key']]}.nc"


def read_var(d, v, years):
    """(time, lat, lon) of variable v over `years`, May-Sep days only; None if absent.
    Only z may have missing years (by design, see 21); any other gap is an error."""
    parts = []
    missing = [y for y in range(years[0], years[1] + 1) if not (d / f"{v}_{y}.nc").exists()]
    if missing and v != "z" and len(missing) < years[1] - years[0] + 1:
        raise SystemExit(f"{d} {v}: years missing {missing} -- rerun 21_model_daily_maps.sh")
    for y in range(years[0], years[1] + 1):
        f = d / f"{v}_{y}.nc"
        if not f.exists():
            continue
        with xr.open_dataset(f) as ds:
            # the field, whatever its name (MPI-GE SST is still `tos`), not e.g. time_bnds
            name = v if v in ds else next(k for k, a in ds.data_vars.items()
                                          if {"lat", "lon"} <= set(a.dims))
            x = ds[name].squeeze(drop=True).load()
        t = pd.DatetimeIndex(x.indexes["time"].to_datetimeindex()
                             if hasattr(x.indexes["time"], "to_datetimeindex") else x.indexes["time"])
        x = x.assign_coords(time=t.normalize())
        x = x.sel(time=x.time.dt.month.isin([5, 6, 7, 8, 9]))
        if x.sizes["time"] != 153:
            raise SystemExit(f"{f}: {x.sizes['time']} May-Sep days, not 153 (truncated?) -- "
                             "delete it and rerun 21_model_daily_maps.sh")
        parts.append(x.astype(np.float32))
    if not parts:
        return None
    return xr.concat(parts, "time")


def departures(x):
    """Daily anomaly (smoothed calendar-day climatology over all years) minus each
    summer's JJA mean, point by point."""
    t = x.indexes["time"]
    doy = hw.noleap_doy(t)
    shape = x.shape
    a, _ = dan.daily_anomaly(x.values.reshape(shape[0], -1), doy, np.ones(len(t), bool))
    a = xr.DataArray(a.reshape(shape), dims=x.dims, coords=x.coords)
    jja = a.sel(time=a.time.dt.month.isin(JJA)).groupby("time.year").mean("time")
    return a - jja.sel(year=a.time.dt.year).drop_vars("year")


def box_mean(x, box):
    return p2.area_mean(x.where(p2.in_box(x, box)))


def heatwave_days(ds_key, member, years):
    with xr.open_dataset(hw.BOX_DATA_DIR / f"{hw.DATASETS[ds_key]}_heatwave_boxmean.nc") as f:
        fr = f.frac.sel(member=member) if "member" in f.frac.dims else f.frac
        fr = fr.load()
    fr = fr.dropna("time")
    t = fr.time
    keep = (fr >= hw.BOX_FRACTION) & t.dt.month.isin(JJA) & (t.dt.year >= years[0]) & (t.dt.year <= years[1])
    return fr, fr.time[keep].to_index()


def member(ds, d, m):
    cfg = DATASETS[ds]
    d = Path(d)
    out = d / f"hwc_r{m}.nc"
    if out.exists():
        print(f"{ds} r{m}: {out} exists, skipped")
        return
    frac, days = heatwave_days(cfg["key"], m, cfg["years"])
    # onset windows for the maps of figs 45/46: days ONSET_MAP_LAGS around every JJA onset
    on = hw.onsets(frac.to_series())
    on = on[(on.year >= cfg["years"][0]) & (on.year <= cfg["years"][1])]
    wdays = hw.onset_window_days(on)
    res, series = {}, {}
    for v in VARS:
        x = read_var(d / f"r{m}", v, cfg["years"])
        if x is None:
            print(f"   {ds} r{m} {v}: no data", flush=True)
            continue
        if v == "thf":
            clim = float(box_mean(x.sel(time=x.time.dt.month.isin(JJA)).mean("time"), p2.HF_BOX))
            if not clim < 0:
                raise SystemExit(f"{ds} r{m}: JJA mean thf over HF_BOX {clim:+.1f} W m-2 -- "
                                 "sign not ECMWF (positive downward)")
            print(f"   {ds} r{m}: JJA mean thf over HF_BOX {clim:+.1f} W m-2 (ocean losing heat: ok)")
        dep = departures(x)
        hd = dep.sel(time=days.intersection(dep.indexes["time"]))
        res[f"sum_{v}"] = hd.sum("time", skipna=True).astype(np.float32)
        res[f"n_{v}"] = hd.notnull().sum("time").astype(np.int32)
        ow = dep.sel(time=wdays[wdays.isin(dep.indexes["time"])])   # repeats kept: one weight per onset
        res[f"sum_on_{v}"] = ow.sum("time", skipna=True).astype(np.float32)
        res[f"n_on_{v}"] = ow.notnull().sum("time").astype(np.int32)
        for name, (var, box) in SERIES.items():
            if var == v:
                series[name] = box_mean(dep, box).astype(np.float32)
        print(f"   {ds} r{m} {v}: {x.sizes['time']} days, {hd.sizes['time']} heatwave days, "
              f"{len(on)} onsets", flush=True)
    out_ds = xr.Dataset(res)
    for name, s in series.items():
        out_ds[name] = s
    out_ds["frac"] = frac.astype(np.float32)
    out_ds["n_hwdays"] = len(days)
    out_ds["n_onsets"] = len(on)
    out_ds.attrs = dict(dataset=ds, member=m, years=f"{cfg['years'][0]}-{cfg['years'][1]}")
    tmp = out.with_suffix(".tmp")
    out_ds.to_netcdf(tmp)
    tmp.rename(out)
    print(f"{ds} r{m}: {len(days)} JJA heatwave days -> {out}", flush=True)


def stack(ds, d, members):
    cfg = DATASETS[ds]
    parts = [xr.open_dataset(Path(d) / f"hwc_r{m}.nc").load() for m in members]
    # members without a variable (EERIE r2/r3: no z) get it as NaN / zero counts, since
    # xr.concat needs the same variables everywhere
    names = {v: p_[v] for p_ in parts for v in p_.data_vars}
    for i, p_ in enumerate(parts):
        for v, tmpl in names.items():
            if v not in p_:
                fill = 0 if v.startswith("n_") else np.nan
                p_[v] = xr.full_like(tmpl.reindex_like(p_, method=None) if "time" in tmpl.dims
                                     else tmpl, fill, dtype=tmpl.dtype if fill == 0 else np.float32)
        parts[i] = p_.expand_dims(member=[int(members[i])])
    out = xr.concat(parts, "member", join="outer")
    out.attrs = dict(dataset=ds, hw_key=cfg["key"], title=cfg["title"],
                     years=f"{cfg['years'][0]}-{cfg['years'][1]}", zlabel=cfg["zlabel"] or "",
                     method="daily anomaly (smoothed calendar-day climatology over all years) minus "
                            "each summer's JJA mean; sums over the JJA regional heatwave days "
                            f"(frac >= {hw.BOX_FRACTION}); box means cos-lat weighted",
                     source="scripts/pre_process/21_model_daily_maps.sh + model_hw_composite.py")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_netcdf(out_file(ds))
    print(f"{ds}: {len(members)} members, {int(out.n_hwdays.sum())} heatwave days -> {out_file(ds)}")


if __name__ == "__main__":
    mode, ds, d = sys.argv[1:4]
    if mode == "member":
        member(ds, d, int(sys.argv[4]))
    elif mode == "stack":
        stack(ds, d, [int(m) for m in sys.argv[4:]])
    else:
        raise SystemExit("usage: model_hw_composite.py member|stack <ds> <dir> <m...>")
