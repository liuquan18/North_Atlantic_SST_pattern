"""
Figure 43 -- daily time series over the NAL box (p2.DIPOLE_BOXES["nal"],
35-55N, 50-20W, the North Atlantic SST box of fig 25), June-August of one
summer (default 2026): precipitation, latent + sensible heat flux, and the
2-10 day part of that heat flux.

Three strips on one time axis:
  precip    daily anomaly minus the June-August mean of the daily anomalies of
            the same summer (as fig 40 a)
  LH + SH   SSHF + SLHF (ECMWF sign: positive downward, red = the surface loses
            less heat), daily anomaly minus the summer's JJA mean (as fig 40 c)
  LH + SH 2-10 day   the same flux band-passed over 1 May - 30 Sep of the summer
            (src/daily_anomaly.synoptic, as fig 40 b): the fast part of the strip above
All from data/daily_anomaly/ (against the smoothed 1991-2020 calendar-day
climatology), cos(lat)-weighted box means (box mean and filter are linear, so
their order does not matter). The two flux strips share one axis range.
Heatwave days (fig36.heatwave_days, >= 20% of hw.MEAN_BOX land) as pale red
shading, as fig 39.

Wording: "latent + sensible", never "turbulent" -- here that word would read as
"band-passed". Data key `thf`.

Arguments: <YYYY> (default 2026).
Output: figures/regression_composite/fig43_era5_nal_pr_thf_timeseries_<YYYY>.png
"""
import importlib
import sys
import textwrap
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, "/work/mh0033/m300883/North_Atlantic_SST_pattern")
sys.path.insert(0, str(Path(__file__).resolve().parent))
fig18 = importlib.import_module("fig18_era5_return_period_mpige")
fig22 = importlib.import_module("fig22_era5_hwd_corr_mpige")
fig36 = importlib.import_module("fig36_era5_jja_vs_hwday_composite")
fig37 = importlib.import_module("fig37_era5_hwday_timeline")
import src.daily_anomaly as dan
import src.heatwave as hw
import src.pattern_2026 as p2
import src.viz2026 as vz

BOX = p2.DIPOLE_BOXES["nal"]
#: (key, strip label, unit, fill colour of positive / negative values)
STRIPS = [
    ("pr", "precipitation, daily anomaly", "mm/day", ("#7fbfb0", "#d4b483")),
    ("thf", "LH + SH heat flux (downward), daily anomaly", "W m⁻²", ("#e6a08a", "#8fb3d6")),
    ("thf_band", "LH + SH heat flux (downward), 2–10 day band", "W m⁻²", ("#e6a08a", "#8fb3d6")),
]
SHARE_LIM = {"thf_band": "thf"}


def box_series(var, year) -> pd.Series:
    """cos(lat)-weighted BOX mean of the daily anomaly of `var`, 1 May - 30 Sep of `year`."""
    with xr.open_dataset(fig36.daily_file(var)) as ds:
        x = ds[var].sel(time=ds.time.dt.year == year,
                        lat=slice(*BOX["lat"]), lon=slice(*BOX["lon"])).load()
    return x.weighted(np.cos(np.deg2rad(x.lat))).mean(("lat", "lon"))


def series(year) -> pd.DataFrame:
    """JJA of `year`: pr and thf minus their JJA mean, and the 2-10 day band of thf."""
    out = {}
    for var in ("pr", "thf"):
        x = box_series(var, year)
        jja = x.sel(time=x.time.dt.month.isin(fig36.JJA))
        out[var] = (jja - jja.mean("time")).to_series()
        if var == "thf":
            out["thf_band"] = dan.synoptic(x).sel(time=jja.time).to_series()
    df = pd.DataFrame(out)
    if df.isnull().any().any():
        raise ValueError("missing days in June-August")
    return df


def main(year=2026):
    df = series(year)
    hw_days = fig36.heatwave_days(hw.BOX_FRACTION, [year])
    runs = fig37.runs(hw_days)
    counted = df.index.isin(hw_days)
    vz.use_style()
    out = fig36.OUT_DIR / f"fig43_era5_nal_pr_thf_timeseries_{year}.png"

    caption = (
        f"ERA5 daily anomalies (against the smoothed 1991–2020 calendar-day climatology), June–August "
        f"{year}, averaged over the NAL box {BOX['detail']} (cos-latitude weighted). Top: "
        "precipitation (ERA5 forecast precipitation; green wetter) and middle: surface latent plus "
        "sensible heat flux (ECMWF sign, positive downward; red: the surface loses less heat), each "
        f"day's anomaly minus the June–August {year} mean of the daily anomalies. Bottom: the same "
        "heat flux band-passed to 2–10 days (61-weight Lanczos filter, Duchon 1979, over 1 May – 30 "
        f"September {year}), the fast part of the middle strip, on the same axis range. Pale red "
        f"shading: the regional heatwave days (≥ {hw.BOX_FRACTION:.0%} of the land of "
        f"{hw.MEAN_BOX_LABEL} in a heatwave).")
    text = textwrap.fill(caption, fig22.CAPTION_WIDTH)
    caption_in = fig22.CAPTION_HEAD_IN + fig22.LINE_IN * (text.count("\n") + 1)
    width = fig18.FIG_SIZE[0]
    plot_in = 4.2
    height = caption_in + plot_in + 0.55
    fig = plt.figure(figsize=(width, height))
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(len(STRIPS), 1, left=0.1, right=0.975, top=1 - 0.15 / height,
                          bottom=(caption_in + 0.4) / height, hspace=0.1)
    axes = [fig.add_subplot(gs[0])]
    axes += [fig.add_subplot(gs[k], sharex=axes[0]) for k in range(1, len(STRIPS))]
    lims = {k: fig37.nice_lim(df[k]) for k, *_ in STRIPS}
    for k, other in SHARE_LIM.items():
        lims[k] = lims[other] = fig37.nice_lim(pd.concat([df[k], df[other]]))
    half = pd.Timedelta(hours=12)
    fs = fig18.FS - 0.5
    summary = []
    for ax, (k, label, unit, (pos, neg)) in zip(axes, STRIPS):
        v = df[k]
        for a, b in runs:
            ax.axvspan(a - half, b + half, color=fig37.HW_PALE, alpha=0.3, zorder=1, lw=0)
        ax.fill_between(df.index, 0, v, where=v >= 0, color=pos, lw=0, zorder=2, interpolate=True)
        ax.fill_between(df.index, 0, v, where=v < 0, color=neg, lw=0, zorder=2, interpolate=True)
        ax.plot(df.index, v, color=vz.INK, lw=0.7, zorder=3)
        ax.axhline(0, color=vz.INK_SOFT, lw=0.5, zorder=2.5)
        ax.set_ylim(*lims[k])
        ax.set_ylabel(unit, fontsize=fs, color=vz.INK_SOFT)
        ax.text(0.006, 0.9, label, transform=ax.transAxes, ha="left", va="top", fontsize=fs,
                color=vz.INK, zorder=6,
                bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85))
        ax.tick_params(labelsize=fs)
        ax.grid(axis="y", lw=0.4, alpha=0.5)
        if ax is not axes[-1]:
            ax.tick_params(labelbottom=False)
        summary.append(f"{k}: sd {v.std():.2f}, heatwave-day mean {v[counted].mean():+.2f}")
    ax = axes[-1]
    ax.set_xlim(df.index[0] - pd.Timedelta(days=1), df.index[-1] + pd.Timedelta(days=1))
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_minor_locator(mdates.DayLocator(bymonthday=[8, 15, 22]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("1 %b"))
    fig.align_ylabels(axes)
    r = df.corr()
    print(f"{year} NAL: " + "; ".join(summary))
    print(f"   r(pr, thf) {r.loc['pr', 'thf']:+.2f}, r(pr, thf_band) {r.loc['pr', 'thf_band']:+.2f}, "
          f"r(thf, thf_band) {r.loc['thf', 'thf_band']:+.2f}; "
          f"band variance share {df.thf_band.var() / df.thf.var():.2f}")

    head = f"ERA5 precipitation and surface heat flux over NAL ({BOX['detail']}), JJA {year}"
    fig.text(0.012, (caption_in - 0.04) / height, head, ha="left", va="top",
             fontsize=fig18.FS, fontweight="bold", color=vz.INK)
    fig.text(0.012, (caption_in - fig22.CAPTION_HEAD_IN) / height, text, ha="left",
             va="top", fontsize=fig18.FS, color=vz.INK, linespacing=1.45)
    fig36.OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), facecolor="white")
    print(f"wrote {out}")


if __name__ == "__main__":
    yrs = [int(a) for a in sys.argv[1:] if a.isdigit() and len(a) == 4]
    main(yrs[0] if yrs else 2026)
