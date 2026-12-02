"""
Figure 40 -- longitude-time (Hovmoeller) diagram around the first 2026
heatwave, 12 June - 20 July: precipitation and surface latent + sensible heat
flux, both daily anomalies, unfiltered. Rain bands propagate eastward across
the North Atlantic and stop near 20-10W, at the edge of the heatwave region.

  (a) precipitation, daily anomaly: each day's anomaly minus the June-August
      mean of the daily anomalies of the same summer (as fig 38, column 2)
  (b) latent + sensible heat flux (SSHF + SLHF, ECMWF sign: positive downward,
      red = the surface loses less heat), daily anomaly minus the summer's JJA
      mean as (a)

A third column with the 2-10 day band of the heat flux (src/daily_anomaly.
synoptic) was shown and dropped (2026-12-01); the band still feeds the
`overlay` variant.

Wording: "latent + sensible", never "turbulent" -- here that word would read as
"band-passed". Data key `thf`.

x longitude 80W-0, y time increasing UPWARD (future up), averaged over
LAT_BAND (30-50N, the latitudes of fig37.PR_BOX), cos(lat)-weighted (linear, so
averaging before or after the filter is the same). A latitude-time version
averaged over 40-10W was tried and dropped: averaging along the propagation
direction mixes the phases of the passing systems. Data: data/daily_anomaly/
(pre_process/19 and 20). Heatwave days (fig36.heatwave_days, >= 20% of
hw.MEAN_BOX land) are marked in red on the time axis.

Arguments, in any order:
  <YYYY>          the summer (default 2026)
  MMDD-MMDD       the period (default 0612-0720)
  overlay         one panel instead: the 2-10 day band of the heat flux as
                  shading, (a) as contours (every
                  PR_CONTOUR mm/day, solid wetter, dashed drier, zero omitted),
                  output suffix `_overlay`

Output: figures/regression_composite/fig40_era5_hovmoller_synoptic_lon[_overlay]_<YYYY>.png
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
import src.viz2026 as vz

LON_RANGE = (-80.0, 0.0)
LAT_RANGE = (20.0, 60.0)
LAT_BAND = fig37.PR_BOX["lat"]          # averaged over
#: (variable, which field: "anom" = minus the JJA mean, "band" = 2-10 day, title,
#:  colour-bar label, colour map, colour-range rounding step)
PANELS = [
    ("pr", "anom", "precipitation, daily anomaly", "precipitation (mm day⁻¹)", "BrBG", 0.5),
    ("thf", "anom", "latent + sensible heat flux, daily anomaly",
     "latent + sensible heat flux, downward (W m⁻²)", None, 5.0),
]


#: precipitation contour interval of the `overlay` figure (mm/day)
PR_CONTOUR = 2.0


def daily(var, year):
    """Daily anomaly of `var`, 1 May - 30 Sep of `year`, on the plotted domain."""
    with xr.open_dataset(fig36.daily_file(var)) as ds:
        return ds[var].sel(time=ds.time.dt.year == year,
                           lon=slice(*LON_RANGE), lat=slice(*LAT_RANGE)).load()


def lon_time(x):
    """cos(lat)-weighted mean over LAT_BAND: (time, lon)."""
    b = x.sel(lat=slice(*LAT_BAND))
    return b.weighted(np.cos(np.deg2rad(b.lat))).mean("lat")


def columns(var, year, t0, t1):
    """(anomaly minus the summer's JJA mean, 2-10 day band), lon-time over t0..t1."""
    x = lon_time(daily(var, year))
    jja = x.sel(time=x.time.dt.month.isin(fig36.JJA)).mean("time")
    band = dan.synoptic(x).sel(time=slice(t0, t1))
    if bool(band.isnull().any()):
        raise ValueError(f"{var}: band-passed series missing on some days of {t0:%d %b}-{t1:%d %b}")
    return (x - jja).sel(time=slice(t0, t1)), band


def levels(f, step):
    vmax = float(np.nanpercentile(np.abs(f.values), 98))
    vmax = max(step, step * np.round(vmax / step))
    return vmax, np.linspace(-vmax, vmax, 21)


def deg(v, axis):
    if axis == "lon":
        return f"{abs(v):g}°{'W' if v < 0 else 'E' if v > 0 else ''}"
    return f"{abs(v):g}°{'S' if v < 0 else 'N'}"


def figure(data, hw_days, year, period):
    vz.use_style()
    t0, t1 = period
    runs = fig37.runs(hw_days)
    caption = (
        f"Longitude–time diagram, {t0:%-d %B} – {t1:%-d %B} {year} (time increasing upward), of "
        "ERA5 daily anomalies (against the smoothed 1991–2020 calendar-day climatology) averaged "
        f"over {deg(LAT_BAND[0], 'lat')}–{deg(LAT_BAND[1], 'lat')} (cos-latitude weighted). "
        "(a) Precipitation (ERA5 forecast precipitation; green wetter), each day's anomaly minus "
        f"the June–August {year} mean of the daily anomalies, unfiltered. (b) Surface latent plus "
        "sensible heat flux, ECMWF sign, positive downward (red: the surface loses less heat), "
        f"each day's anomaly minus the June–August {year} mean, unfiltered. Red bars on the time axis: the regional heatwave days "
        f"(≥ {hw.BOX_FRACTION:.0%} of the land of {hw.MEAN_BOX_LABEL} in a heatwave, JJA).")
    text = textwrap.fill(caption, fig22.CAPTION_WIDTH)
    caption_in = fig22.CAPTION_HEAD_IN + fig22.LINE_IN * (text.count("\n") + 1)
    width = fig18.FIG_SIZE[0]
    plot_in = 0.14 * ((t1 - t0).days + 1)       # ~0.14 in per day
    height = caption_in + plot_in + 0.95
    fig = plt.figure(figsize=(width, height))
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(1, len(PANELS), left=0.09, right=0.99, top=1 - 0.25 / height,
                          bottom=(caption_in + 0.75) / height, wspace=0.07)
    half = pd.Timedelta(hours=12)
    fs = fig18.FS - 0.5
    for c, (var, kind, title, label, cmap, step) in enumerate(PANELS):
        f = data[(var, kind)]
        cmap = plt.get_cmap(cmap) if cmap else vz.anomaly_cmap()
        vmax, lv = levels(f, step)
        ax = fig.add_subplot(gs[0, c])
        im = ax.contourf(f.lon, f.indexes["time"], f.values, levels=lv, cmap=cmap, extend="both")
        ax.set_ylim(t0 - half, t1 + half)                      # time upward: future up
        ax.set_xticks(range(-70, 0, 10))                       # no end labels: they collide between panels
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: deg(v, "lon")))
        ax.yaxis.set_major_locator(mdates.DayLocator(bymonthday=[1, 5, 10, 15, 20, 25]))
        ax.yaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
        if c:
            ax.tick_params(labelleft=False)
        for a, b in runs:                                      # heatwave days, left edge
            ax.axhspan(a - half, b + half, xmin=0, xmax=0.015, color=fig37.HW_RED,
                       zorder=5, lw=0)
        ax.tick_params(labelsize=fs)
        ax.grid(lw=0.4, alpha=0.4, color="white")
        ax.set_title(f"({'abc'[c]}) {title}", loc="left", fontsize=fig18.FS + 0.5,
                     color=vz.INK, pad=3)
        ax.apply_aspect()
        pos = ax.get_position()
        cax = fig.add_axes([pos.x0 + 0.08 * pos.width, pos.y0 - 0.48 / height,
                            0.84 * pos.width, 0.07 / height])
        cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend="both",
                          ticks=np.linspace(-vmax, vmax, 5))
        cb.ax.tick_params(labelsize=fs - 1)
        cb.set_label(label, fontsize=fs, color=vz.INK_SOFT, labelpad=1)

    head = f"ERA5 precipitation and surface heat flux, daily anomalies, longitude–time, {year}"
    fig.text(0.012, (caption_in - 0.04) / height, head, ha="left", va="top",
             fontsize=fig18.FS, fontweight="bold", color=vz.INK)
    fig.text(0.012, (caption_in - fig22.CAPTION_HEAD_IN) / height, text, ha="left",
             va="top", fontsize=fig18.FS, color=vz.INK, linespacing=1.45)
    out = fig36.OUT_DIR / f"fig40_era5_hovmoller_synoptic_lon_{year}.png"
    fig36.OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), facecolor="white")
    print(f"wrote {out}")


def figure_overlay(data, hw_days, year, period):
    """One panel: 2-10 day latent + sensible heat flux shaded, precipitation anomaly contoured."""
    vz.use_style()
    t0, t1 = period
    runs = fig37.runs(hw_days)
    pr, hf = data[("pr", "anom")], data[("thf", "band")]
    caption = (
        f"Longitude–time diagram, {t0:%-d %B} – {t1:%-d %B} {year} (time increasing upward), of "
        "ERA5 daily anomalies (against the smoothed 1991–2020 calendar-day climatology) averaged "
        f"over {deg(LAT_BAND[0], 'lat')}–{deg(LAT_BAND[1], 'lat')} (cos-latitude weighted). "
        "Shading: surface latent plus sensible heat flux, ECMWF sign, positive downward (red: the "
        "surface loses less heat), band-passed to 2–10 days (61-weight Lanczos filter, Duchon "
        f"1979, over 1 May – 30 September {year}). Contours: precipitation (ERA5 forecast "
        f"precipitation), each day's anomaly minus the June–August {year} mean of the daily "
        f"anomalies, unfiltered, every {PR_CONTOUR:g} mm day⁻¹, solid wetter, dashed drier, zero "
        "omitted. Red bar on the time axis: the regional heatwave days "
        f"(≥ {hw.BOX_FRACTION:.0%} of the land of {hw.MEAN_BOX_LABEL} in a heatwave, JJA).")
    text = textwrap.fill(caption, fig22.CAPTION_WIDTH)
    caption_in = fig22.CAPTION_HEAD_IN + fig22.LINE_IN * (text.count("\n") + 1)
    width = fig18.FIG_SIZE[0]
    plot_in = 0.14 * ((t1 - t0).days + 1)
    height = caption_in + plot_in + 0.95
    fig = plt.figure(figsize=(width, height))
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.1, (caption_in + 0.75) / height, 0.885,
                       1 - (caption_in + 0.75 + 0.25) / height])
    half = pd.Timedelta(hours=12)
    fs = fig18.FS - 0.5
    vmax, lv = levels(hf, 5.0)
    im = ax.contourf(hf.lon, hf.indexes["time"], hf.values, levels=lv, cmap=vz.anomaly_cmap(),
                     extend="both")
    top = PR_CONTOUR * np.ceil(float(np.abs(pr).max()) / PR_CONTOUR)
    cl = [v for v in np.arange(-top, top + PR_CONTOUR / 2, PR_CONTOUR) if abs(v) > PR_CONTOUR / 2]
    cs = ax.contour(pr.lon, pr.indexes["time"], pr.values, levels=cl, colors=vz.INK, linewidths=0.7,
                    linestyles=["--" if v < 0 else "-" for v in cl], zorder=4)
    ax.clabel(cs, fmt="%g", fontsize=5.5, inline_spacing=1)
    ax.set_ylim(t0 - half, t1 + half)                          # time upward: future up
    ax.set_xticks(range(-80, 1, 10))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: deg(v, "lon")))
    ax.yaxis.set_major_locator(mdates.DayLocator(bymonthday=[1, 5, 10, 15, 20, 25]))
    ax.yaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
    for a, b in runs:
        ax.axhspan(a - half, b + half, xmin=0, xmax=0.01, color=fig37.HW_RED, zorder=5, lw=0)
    ax.tick_params(labelsize=fs)
    ax.grid(lw=0.4, alpha=0.4, color="white")
    ax.set_title("2–10 day latent + sensible heat flux (shading), precipitation anomaly (contours)",
                 loc="left", fontsize=fig18.FS + 0.5, color=vz.INK, pad=3)
    pos = ax.get_position()
    cax = fig.add_axes([pos.x0 + 0.25 * pos.width, pos.y0 - 0.48 / height,
                        0.5 * pos.width, 0.07 / height])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend="both",
                      ticks=np.linspace(-vmax, vmax, 5))
    cb.ax.tick_params(labelsize=fs - 1)
    cb.set_label("latent + sensible heat flux, downward, 2–10 day band (W m⁻²)", fontsize=fs,
                 color=vz.INK_SOFT, labelpad=1)
    head = f"ERA5 2–10 day surface heat flux and precipitation, longitude–time, {year}"
    fig.text(0.012, (caption_in - 0.04) / height, head, ha="left", va="top",
             fontsize=fig18.FS, fontweight="bold", color=vz.INK)
    fig.text(0.012, (caption_in - fig22.CAPTION_HEAD_IN) / height, text, ha="left",
             va="top", fontsize=fig18.FS, color=vz.INK, linespacing=1.45)
    out = fig36.OUT_DIR / f"fig40_era5_hovmoller_synoptic_lon_overlay_{year}.png"
    fig36.OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), facecolor="white")
    print(f"wrote {out}")


def main(year=2026, period=("0612", "0720"), overlay=False):
    t0, t1 = (pd.Timestamp(f"{year}-{p[:2]}-{p[2:]}") for p in period)
    hw_days = fig36.heatwave_days(hw.BOX_FRACTION, [year])
    hw_days = hw_days[(hw_days >= t0) & (hw_days <= t1)]
    data = {}
    for var in dict.fromkeys(v for v, *_ in PANELS):          # each file read once
        data[(var, "anom")], data[(var, "band")] = columns(var, year, t0, t1)
    (figure_overlay if overlay else figure)(data, hw_days, year, (t0, t1))


if __name__ == "__main__":
    args = sys.argv[1:]
    yrs = [int(a) for a in args if a.isdigit() and len(a) == 4]
    per = [a.split("-") for a in args if len(a) == 9 and a[4] == "-"]
    main(yrs[0] if yrs else 2026, tuple(per[0]) if per else ("0612", "0720"), "overlay" in args)
