"""
Figure 36 -- ERA5: the seasonal-mean composite of the three observed heatwave
summers (fig 25 a) against the composite over the regional heatwave days
themselves, every JJA day of 1940-2026.

           (left) JJA mean, 1947 + 2003 + 2026       (right) heatwave days, JJA 1940-2026
  top      SST shading, Z300 contours = fig 25 (a)   daily SST and Z300 anomalies
  bottom   JJA precipitation anomaly (fig 32 a)      daily precipitation anomaly

Heatwave days: days on which at least hw.BOX_FRACTION (20%) of the land area of
hw.MEAN_BOX (35-60N, 10W-30E) is inside a grid-point heatwave
(data/heatwave_boxmean/era5_heatwave_boxmean.nc, european_heatwave/
09_heatwave_boxmean.py); only their June-August days enter.

Daily anomalies: data/daily_anomaly/ (pre_process/19_era5_daily_anom.sh),
against the smoothed 1991-2020 calendar-day climatology, seasonal cycle
removed, nothing else -- so the heatwave-day composite keeps the
interannual and trend signal of the years the days fall in, as the left
column does. SST and Z300 are treated as in fig 25: each day's area-weighted
mean over the analysis box (20-60N, 80W-40E) removed, then averaged; precipitation
keeps its box mean (as fig 32). r: centred pattern correlation of the SST
composite with ERA5 JJA 2026 (1 deg), as in fig 25.

Optional arguments, in any order:
  <NN>    the area fraction in percent (default 20 = hw.BOX_FRACTION), applied
          to the stored daily `frac`; output suffix `_frac<NN>`
  events  the right column only from the heatwave days of the left column's
          summers (EVENTS: 1947, 2003, 2026), so both columns cover the same
          summers and differ only in JJA mean vs heatwave days; suffix `_events`
  prseas  check version of (d): from each heatwave day's precipitation anomaly
          the JJA mean of the daily anomalies of its own summer is removed
          (box mean still kept), so (d) is the heatwave-day departure from the
          summer the day falls in, without that summer's interannual/trend
          signal. The subtracted part is day-weighted (in `events`, 2026 has 43
          of the 66 days), so it is not panel (c), which weights the summers
          equally and is left unchanged; suffix `_prseas`

Output: figures/regression_composite/fig36_era5_jja_vs_hwday_composite[_frac<NN>][_events][_prseas].png
"""
import importlib
import sys
import textwrap
from pathlib import Path

import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

sys.path.insert(0, "/work/mh0033/m300883/North_Atlantic_SST_pattern")
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plotting"))
fig18 = importlib.import_module("fig18_era5_return_period_mpige")
fig22 = importlib.import_module("fig22_era5_hwd_corr_mpige")
fig25 = importlib.import_module("fig25_composite_maps")
import src.daily_anomaly as dan
import src.heatwave as hw
import src.pattern_2026 as p2
import src.viz2026 as vz

OUT_DIR = p2.PROJECT_ROOT / "figures" / "regression_composite"
OUT = OUT_DIR / "fig36_era5_jja_vs_hwday_composite.png"
EVENTS = fig25.ERA5_EVENTS
YEARS = (1940, p2.REF_YEAR)
JJA = (6, 7, 8)
PR_FILE = p2.PROJECT_ROOT / "data" / "precip" / "era5_jja_pr_1deg.nc"
HW_FILE = hw.BOX_DATA_DIR / "era5_heatwave_boxmean.nc"
#: Z300 contour interval (gpm), JJA-mean column and heatwave-day column
ZSTEP = (10, 20)
#: precipitation colour range (mm/day) of (c) and (d): shared in the all-years figure; in the
#: `events` figure the 66 days of three summers are ~1.5x stronger and (d) gets +-1.5
PR_VMAX = (1.0, 1.0)
PR_VMAX_EVENTS = (1.0, 1.5)
PR_FILE_DAILY = dan.DATA_DIR / "era5_pr_daily_anom_1deg.nc"


def in_view(x):
    lon0, lon1, lat0, lat1 = vz.MAP_EXTENT
    return x.sel(lon=slice(lon0 - 5, lon1 + 5), lat=slice(lat0 - 5, lat1 + 5))


def out_file(fraction, years=None, pr_seasonal=False):
    tag = "" if np.isclose(fraction, hw.BOX_FRACTION) else f"_frac{round(100 * fraction)}"
    tag += "_events" if years else ""
    tag += "_prseas" if pr_seasonal else ""
    return OUT_DIR / f"fig36_era5_jja_vs_hwday_composite{tag}.png"


def heatwave_days(fraction=hw.BOX_FRACTION, years=None):
    """JJA days of YEARS (or of the list `years`) on which at least `fraction` of the
    box's land is in a heatwave."""
    with xr.open_dataset(HW_FILE) as ds:
        f = ds.frac.load()
    t = f.time
    keep = (f >= fraction) & t.dt.month.isin(JJA) & (t.dt.year >= YEARS[0]) & (t.dt.year <= YEARS[1])
    if years:
        keep = keep & t.dt.year.isin(list(years))
    return f.time[keep].to_index()


def daily(var, days):
    """The daily anomaly of `var` on `days` (time, lat, lon); errors if a day is missing."""
    f = dan.DATA_DIR / ("era5_sst_daily_anom_na025.nc" if var == "sst"
                        else f"era5_{var}_daily_anom_1deg.nc")
    with xr.open_dataset(f) as ds:
        return ds[var].sel(time=days).load()


def pr_minus_jja_mean(days):
    """Daily precipitation anomaly on `days` minus the JJA mean of the daily anomalies of
    each day's own summer (all 92 JJA days of that year, heatwave or not)."""
    years = sorted(set(days.year))
    with xr.open_dataset(PR_FILE_DAILY) as ds:
        pr = ds.pr
        t = pr.time
        jja = (pr.sel(time=t.dt.month.isin(JJA) & t.dt.year.isin(years))
               .groupby("time.year").mean("time").load())
        d = pr.sel(time=days).load()
    return d - jja.sel(year=d.time.dt.year).drop_vars("year")


def left_column():
    """JJA-mean composites of EVENTS: SST pattern, Z300 (both box mean removed), precipitation."""
    sst = fig25.sst_pattern("ERA5", None, EVENTS).mean("year")
    z = fig25.zg_pattern("ERA5", None, EVENTS).mean("year")
    with xr.open_dataset(PR_FILE) as ds:
        pr = ds.pr.load()
    pr = (pr - pr.sel(year=slice(*p2.CLIM_PERIOD)).mean("year")).sel(year=EVENTS).mean("year")
    return sst, z, pr


def right_column(days, pr_seasonal=False):
    """Heatwave-day composites: SST pattern and Z300 with each day's box mean removed,
    precipitation (box mean kept; with `pr_seasonal`, its own summer's JJA mean removed)."""
    sst = daily("sst", days)
    sst = p2.remove_spatial_mean(sst.where(~p2.excluded_mask(sst))).mean("time")
    z = fig25.minus_box_mean(daily("z300", days)).mean("time")
    pr = (pr_minus_jja_mean(days) if pr_seasonal else daily("pr", days)).mean("time")
    return sst, z, pr


def sym_levels(x, cap=None, step=0.25):
    vmax = float(np.nanpercentile(np.abs(in_view(x).values), 98))
    vmax = max(step, step * np.round(vmax / step))
    if cap:
        vmax = min(cap, vmax)
    return vmax, np.linspace(-vmax, vmax, 21)


def contours(ax, z, step):
    zmax = step * np.ceil(float(np.abs(in_view(z)).max()) / step)
    zl = [v for v in np.arange(-zmax, zmax + step / 2, step) if abs(v) > step / 2]
    cs = ax.contour(z.lon, z.lat, z.values, levels=zl, colors=vz.INK, linewidths=0.8,
                    linestyles=["--" if v < 0 else "-" for v in zl],
                    transform=ccrs.PlateCarree(), zorder=5)
    ax.clabel(cs, fmt="%g", fontsize=5.5, inline_spacing=1, zorder=5.5)


def figure(left, right, days, ref, fraction=hw.BOX_FRACTION, out=OUT, years=None,
           pr_seasonal=False):
    vz.use_style()
    n_days, n_years = len(days), len(np.unique(days.year))
    if years:
        per = days.year.value_counts()
        period = "JJA " + ", ".join(map(str, years))
        count = "(" + ", ".join(f"{y}: {int(per.get(y, 0))}" for y in years) + \
                "; the summers of the left column)"
    else:
        period = f"JJA {YEARS[0]}–{YEARS[1]}"
        count = f"({n_years} summers have at least one)"
    r = [float(p2.pattern_corr(p2.coarsen_to_1deg(s), p2.coarsen_to_1deg(ref), centered=True))
         for s in (left[0], right[0])]
    # (a) as fig 25; (b) the daily composite is ~2x stronger: 20 gpm keeps ~5 lines on the high
    zstep = ZSTEP
    events = ", ".join(map(str, EVENTS[:-1])) + f" and {EVENTS[-1]}"

    caption = (
        f"Left: JJA mean of {events}, the observed summers at or above 90% of the MPI-GE summers "
        "of their 10-year window in heatwave days (Fig. 25 a, Fig. 32 a). Right: mean over the "
        f"{n_days} regional heatwave days of {period} {count}: days on which at least {fraction:.0%} of the land area of "
        f"{hw.MEAN_BOX_LABEL} (dashed box) is inside a heatwave (≥ 3 days above the calendar-day "
        "90th percentile of Tmax anomaly, 1991–2020, per grid point). Daily anomalies are taken "
        "against the 1991–2020 calendar-day climatology, smoothed over 31 days by a local quadratic fit; only "
        "the seasonal cycle is removed, so interannual variability and the trend remain, as in "
        "the JJA-mean column. (a, b) Shading: SST anomaly, the area-weighted mean over "
        f"{p2.REGION_LABEL} removed (day by day on the right); contours: 300 hPa geopotential "
        f"height anomaly treated the same way, every {zstep[0]:g} gpm (a) and {zstep[1]:g} gpm "
        "(b), negative dashed, zero omitted. Green boxes in (a): MED, NAL and EUR of Fig. 25. "
        "r: centred pattern correlation of the SST pattern with ERA5 JJA "
        f"{p2.REF_YEAR} (1° grid); both composites include 2026. (c, d) Precipitation anomaly "
        "(ERA5 forecast precipitation; green wetter), box mean kept"
        + (". In (d) each day's anomaly has, in addition, the JJA mean of the daily anomalies of "
           "its own summer removed, so (d) is the departure of the heatwave days from the summers "
           "they fall in; (c) is unchanged (summers weighted equally, whereas the part removed "
           "from (d) is weighted by heatwave days)" if pr_seasonal else "")
        + ". Before September 2007 ERA5 "
        "SST is monthly HadISST2 interpolated to days (OSTIA after), so most of the heatwave-day "
        "SST signal is not day-to-day SST variability but the anomaly of the months the days "
        "fall in. Each panel has its own colour scale" + ("." if years else "; (c) and (d) share one."))
    text = textwrap.fill(caption, fig22.CAPTION_WIDTH)
    caption_in = fig22.CAPTION_HEAD_IN + fig22.LINE_IN * (text.count("\n") + 1)

    width = fig18.FIG_SIZE[0]
    panel_w = (width - 0.75) / 2
    panel_h = panel_w / vz.panel_aspect()
    row_in = panel_h + 0.3 + 0.45          # title + its own colour bar
    top = 0.995
    height = (caption_in + 2 * row_in + 0.15) / top
    fig = plt.figure(figsize=(width, height))
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(2, 2, left=0.06, right=0.985, top=top,
                          bottom=(caption_in + 0.55) / height, hspace=0.5, wspace=0.08)

    titles = [[f"(a) JJA mean, {', '.join(map(str, EVENTS))}",
               f"(b) heatwave days, {period}"],
              ["(c) JJA mean precipitation",
               "(d) precipitation on heatwave days" + (", minus JJA mean" if pr_seasonal else "")]]
    tags = [f"n = {len(EVENTS)} summers", f"n = {n_days} days, {n_years} summers"]
    pr_cmap = plt.get_cmap("BrBG")
    for c, (col, rr) in enumerate(zip((left, right), r)):
        sst, z, pr = col
        for row in range(2):
            ax = fig.add_subplot(gs[row, c], projection=vz.map_projection())
            if row == 0:
                vmax, lv = sym_levels(sst, cap=fig25.VMAX_CAP, step=0.1 if c else 0.25)
                im = vz.draw_map(ax, sst, lv, vz.anomaly_cmap(), labels_bottom=True,
                                 labels_left=c == 0)
                contours(ax, z, zstep[c])
                vz.panel_tag(ax, f"r = {rr:+.2f}", loc="upper right")
                label = "SST anomaly, box mean removed (°C)"
            else:
                vmax = (PR_VMAX_EVENTS if years else PR_VMAX)[c]
                lv = np.linspace(-vmax, vmax, 21)
                im = vz.draw_map(ax, pr, lv, pr_cmap, land=False, labels_bottom=True,
                                 labels_left=c == 0)
                label = ("precipitation anomaly (mm day⁻¹)" if c == 0 or not pr_seasonal
                         else "precipitation anomaly minus its JJA mean (mm day⁻¹)")
            vz.panel_tag(ax, tags[c], loc="lower left")
            if c == 0 and row == 0:
                for name, b in fig25.MARKED_BOXES.items():
                    vz.draw_box(ax, b, lw=1.4, ls="-", color=fig25.BOX_COLOR, zorder=6)
                    right_lab = name in fig25.LOWER_RIGHT_LABEL
                    ax.text(b["lon"][1] - 0.8 if right_lab else b["lon"][0] + 0.8,
                            b["lat"][0] + 0.8 if right_lab else b["lat"][1] - 0.8, name.upper(),
                            transform=ccrs.PlateCarree(), ha="right" if right_lab else "left",
                            va="bottom" if right_lab else "top", fontsize=fig18.FS - 0.5,
                            fontweight="bold", color=fig25.BOX_COLOR, zorder=7,
                            bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=0.8))
            if c == 1:
                vz.draw_box(ax, hw.MEAN_BOX, lw=0.9, color=vz.INK_SOFT)
            ax.set_title(titles[row][c], loc="left", fontsize=fig18.FS + 0.5, color=vz.INK, pad=3)
            ax.apply_aspect()
            pos = ax.get_position()
            cax = fig.add_axes([pos.x0 + 0.15 * pos.width, pos.y0 - 0.36 / height,
                                0.7 * pos.width, 0.08 / height])
            cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend="both",
                              ticks=np.linspace(-vmax, vmax, 5))
            cb.ax.tick_params(labelsize=fig18.FS - 1.5)
            cb.set_label(label, fontsize=fig18.FS - 1, color=vz.INK_SOFT, labelpad=1)

    head = ("ERA5 SST, Z300 and precipitation: three heatwave summers, JJA mean against their "
            "heatwave days" if years else
            "ERA5 SST, Z300 and precipitation: three heatwave summers against all heatwave days")
    fig.text(0.012, (caption_in - 0.04) / height, head, ha="left", va="top",
             fontsize=fig18.FS, fontweight="bold", color=vz.INK)
    fig.text(0.012, (caption_in - fig22.CAPTION_HEAD_IN) / height, text, ha="left",
             va="top", fontsize=fig18.FS, color=vz.INK, linespacing=1.45)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), facecolor="white")
    print(f"wrote {out}  r(JJA) = {r[0]:+.2f}  r(hw days) = {r[1]:+.2f}")


def main(fraction=hw.BOX_FRACTION, years=None, pr_seasonal=False):
    days = heatwave_days(fraction, years)
    per_year = days.year.value_counts().sort_index()
    print(f"area fraction >= {fraction:.0%}: {len(days)} JJA heatwave days in {len(per_year)} "
          "summers; most: "
          + ", ".join(f"{y}: {n}" for y, n in per_year.sort_values(ascending=False).head(8).items()))
    ref = fig25.sst_pattern("ERA5", None, [p2.REF_YEAR]).squeeze("year")
    figure(left_column(), right_column(days, pr_seasonal), days, ref, fraction,
           out_file(fraction, years, pr_seasonal), years, pr_seasonal)


if __name__ == "__main__":
    args = sys.argv[1:]
    nums = [float(a) / 100 for a in args if a.replace(".", "", 1).isdigit()]
    main(nums[0] if nums else hw.BOX_FRACTION, EVENTS if "events" in args else None,
         "prseas" in args)
