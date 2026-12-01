"""
Figure 46 -- fig 45 for each model with daily output and heatwaves: the
regional heatwave days (top, maps) and the evolution around their onsets
(bottom, lines), one figure per dataset, members pooled.

  python3 fig46_model_hw_days_onset.py {mpige|epoc|epocctrl|eerie|eeriectrl|sap0006|all}

Data: data/model_hw_composite/<stem>.nc (pre_process/21_model_daily_maps.sh +
model_hw_composite.py): per member the sums over its JJA regional heatwave days
(frac >= 20% of hw.MEAN_BOX land, the model's own per-grid-point thresholds over
1991-2020, or over all model years for the control runs (hw.CONTROL_RUNS);
european_heatwave/09_heatwave_boxmean.py) of the daily departures
(daily anomaly minus the summer's JJA mean, as fig 42), and the box-mean daily
departures over NAL, EUR, HF_BOX, PR_BOX (as fig 44). Here:

  maps   days hw.ONSET_MAP_LAGS (-2..+2) around every onset (the onsets of the lines),
         pooled over members: sum of the sums / sum of the counts, per grid point
         and variable (a variable missing in some member-years just drops out)
  lines  onsets found per member in its own box fraction (fig44.onsets_from),
         windows of all members pooled; bootstrap over the pooled onsets

Differences to ERA5 (fig 45), all stated in the caption:
  * 1 deg grid for every field, SST included (ERA5 SST 0.25 deg)
  * the climatology removed before the summer mean is the smoothed calendar-day
    mean over all years of the run (only the seasonal cycle; the summer mean is
    removed afterwards in both)
  * Z: MPI-GE 250 hPa (no daily 300 hPa), EERIE r1 only, EERIE control
    2000-2025 only, none for the EPOC control and sap0006 (ZNOTE)
  * ICON-EPOC control heatwaves from daily mean, not maximum, temperature

Output: figures/regression_composite/fig46_<stem>_hw_days_onset.png
"""
import importlib
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, "/work/mh0033/m300883/North_Atlantic_SST_pattern")
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plotting"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pre_process"))
fig22 = importlib.import_module("fig22_era5_hwd_corr_mpige")
fig36 = importlib.import_module("fig36_era5_jja_vs_hwday_composite")
fig42 = importlib.import_module("fig42_era5_hwday_departure_composite")
fig44 = importlib.import_module("fig44_era5_hw_onset_composite")
fig45 = importlib.import_module("fig45_era5_hw_days_onset_combined")
mhc = importlib.import_module("model_hw_composite")
import src.heatwave as hw
import src.pattern_2026 as p2

#: series names of the reduced files -> window keys of fig 44
SERIES_KEYS = {"sst_nal": "sst", "z_eur": "z300", "z_nal": "z300_nal", "thf_hf": "thf", "pr_pr": "pr"}
ZNOTE = {
    "mpige": "Z250: the 250 hPa height, used as is (CMIP6 daily zg has no 300 hPa level)",
    "epoc": "Z300: daily mean of the 6-hourly 300 hPa height",
    "epocctrl": "no Z300 (the control has no pressure-level output)",
    "eerie": "Z300 from r1 only (r2 and r3 have daily pressure levels for a few years only)",
    "eeriectrl": "Z300 only from the heatwave days of 2000–2025 (daily zg not archived for "
                 "other years)",
    "sap0006": "no Z300 (the run has no pressure-level output)",
}


def out_file(ds):
    return fig36.OUT_DIR / f"fig46_{hw.DATASETS[mhc.DATASETS[ds]['key']]}_hw_days_onset.png"


def pooled_maps(f, kind="on_"):
    """{sst, thf, pr} and z (or None) pooled over members, NaN where nothing was summed.
    kind "on_": days hw.ONSET_MAP_LAGS around the onsets (default, the maps of fig 46);
    "": the heatwave days."""
    maps = {}
    for v in ("sst", "thf", "pr", "z"):
        if f"sum_{kind}{v}" not in f:
            maps[v] = None
            continue
        n = f[f"n_{kind}{v}"].sum("member")
        m = (f[f"sum_{kind}{v}"].sum("member") / n).where(n > 0)
        maps[v] = None if bool(m.isnull().all()) else m
    return {k: maps[k] for k in ("sst", "thf", "pr")}, maps["z"]


def pooled_windows(f, years):
    """Onsets per member (in its own box fraction) and the pooled windows."""
    wins, ons = [], []
    for m in f.member.values:
        g = f.sel(member=m)
        fr = g.frac.to_series()
        on = fig44.onsets_from(fr, years=range(years[0], years[1] + 1))
        df = pd.DataFrame({SERIES_KEYS[k]: g[k].to_series() for k in SERIES_KEYS if k in g})
        wins.append(fig44.windows(df, on))
        ons.append(on)
    keys = wins[0].keys()
    win = {k: np.concatenate([w[k] for w in wins]) for k in keys}
    return win, ons


def caption(ds, f, n_days, n_on, sst_vmax, zstep, pr_vmax, has_z):
    cfg = mhc.DATASETS[ds]
    nm = f.sizes["member"]
    y0, y1 = cfg["years"]
    members = f"{nm} members pooled, " if nm > 1 else ""
    tmean = " (daily mean temperature: the run's daily maxima are on tape only)" \
        if ds == "epocctrl" else ""
    nz = int(f.n_on_z.sum("member").max()) if "n_on_z" in f else 0
    ref = (f"all model years of the control run, {y0}–{y1}" if cfg["key"] in hw.CONTROL_RUNS
           else "1991–2020")
    return (
        f"{cfg['title']}, JJA {y0}–{y1} ({members}model years). Regional heatwave days: days on "
        f"which at least {hw.BOX_FRACTION:.0%} of the land of {hw.MEAN_BOX_LABEL} (dashed box) is "
        "inside a heatwave (≥ 3 days above the calendar-day 90th percentile of the run's own "
        f"Tmax anomaly{tmean}, climatology and threshold over {ref}, per grid point). All "
        "fields on a 1° grid, daily "
        "anomalies against the run's smoothed calendar-day climatology minus the June–August "
        "mean of those anomalies of their own summer, so each summer's interannual signal is "
        f"gone. Top (a–c): mean over days {hw.ONSET_MAP_LAGS[0]:+d} to {hw.ONSET_MAP_LAGS[1]:+d} "
        f"around the {n_on} heatwave onsets of the bottom row (each onset weighted equally). (a) "
        f"SST shading (±{sst_vmax:g} °C)"
        + (f", {cfg['zlabel']} contours every {zstep:g} gpm, negative dashed, zero omitted "
           f"({nz // (hw.ONSET_MAP_LAGS[1] - hw.ONSET_MAP_LAGS[0] + 1)} onsets)" if has_z else "")
        + f"; {ZNOTE[ds]}. (b) Surface latent plus sensible heat flux, ECMWF sign, positive "
        "downward (red: the ocean gains heat or loses less). (c) Precipitation (±"
        f"{pr_vmax:g} mm day⁻¹, saturating where the drying is strongest). Green boxes: (a) NAL "
        f"({p2.DIPOLE_BOXES['nal']['detail']}) and EUR ({p2.Z300_BOXES['eur']['detail']}); (b) "
        f"the heat flux box {p2.HF_BOX['detail']}; (c) the precipitation box "
        f"{p2.PR_BOX['detail']}. Bottom (d–f): box means over the green boxes, composited on the "
        f"{n_on} heatwave onsets of June–August (onset: the first day of a run of heatwave days, "
        "runs found over May–September, per member), days −10 to +10 (red dashed: onset). (d) "
        "SST over NAL (sea cells)" + (f", {cfg['zlabel']} over EUR and NAL" if has_z else "")
        + "; (e) latent plus sensible heat flux over the heat flux box; (f) precipitation over "
        "the precipitation box. Thick lines: mean over the onsets; shading: 5–95% range of "
        f"{fig44.N_BOOT} bootstrap resamples of the onsets. As Fig. 45 for ERA5.")


def main(ds):
    cfg = mhc.DATASETS[ds]
    with xr.open_dataset(mhc.out_file(ds)) as f:
        f = f.load()
    maps, z = pooled_maps(f)
    has_z = z is not None and bool(cfg["zlabel"])
    n_days = int(f.n_hwdays.sum())
    sst_vmax, zstep = fig42.data_scales(maps["sst"], z if has_z else maps["sst"] * 0)
    pr_vmax = fig42.pr_range(maps["pr"], fig42.PANELS["pr"][3])
    win, ons = pooled_windows(f, cfg["years"])
    if not has_z:
        win = {k: v for k, v in win.items() if not k.startswith("z300")}
    n_on = sum(len(o) for o in ons)
    print(f"{ds}: {f.sizes['member']} members, {n_days} heatwave days, {n_on} onsets")
    for k in win:
        m = np.nanmean(win[k], axis=0)
        print(f"   {k}: " + ", ".join(f"{l:+d}: {m[list(fig44.LAGS).index(l)]:+.2f}"
                                       for l in (-5, -2, 0, 2, 5)))
    text = textwrap.fill(caption(ds, f, n_days, n_on, sst_vmax, zstep, pr_vmax, has_z),
                         fig22.CAPTION_WIDTH)
    head = f"{cfg['title']}: maps and evolution around heatwave onset"
    fig45.draw_page(maps, z if has_z else None, n_days, sst_vmax, zstep, win,
                    pd.DatetimeIndex(np.concatenate([np.asarray(o) for o in ons])),
                    text, head, out_file(ds), zlabel=cfg["zlabel"] if has_z else None,
                    tag=f"n = {n_on} onsets, days {hw.ONSET_MAP_LAGS[0]:+d}…{hw.ONSET_MAP_LAGS[1]:+d}")


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "all"
    for d in (list(mhc.DATASETS) if arg == "all" else [arg]):
        if mhc.out_file(d).exists():
            main(d)
        else:
            print(f"{d}: {mhc.out_file(d)} not there yet (pre_process/21_model_daily_maps.sh {d})")
