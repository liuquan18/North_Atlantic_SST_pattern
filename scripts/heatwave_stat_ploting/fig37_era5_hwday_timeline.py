"""
Figure 37 -- the regional heatwave days of the three observed heatwave summers
(1947, 2003, 2026; fig 25 a), the days composited in fig 36 (`events` version),
against the daily evolution of the three box indices behind the fig 36 maps.

One block per summer, 1 May - 30 Sep, four strips on one time axis:
  area    share of the land area of hw.MEAN_BOX (35-60N, 10W-30E) inside a
          grid-point heatwave (data/heatwave_boxmean/era5_heatwave_boxmean.nc,
          `frac`); red where the day counts as a heatwave day (frac >=
          hw.BOX_FRACTION = 20% and in JJA), pale red where frac reaches 20% in
          May or September (not counted: fig 36 is JJA only); dashed: the 20% line
  SST     MED - NAL (p2.DIPOLE_BOXES) of the daily SST anomaly
  Z300    EUR - NAL (p2.Z300_BOXES) of the daily 300 hPa height anomaly
  precip  daily precipitation anomaly over PR_BOX (30-50N, 40-10W)
All three from data/daily_anomaly/ (anomaly against the smoothed 1991-2020
calendar-day climatology, src/daily_anomaly.py), cos(lat)-weighted box means.
The heatwave days are marked in the index strips (red band at the top, pale shading); the dotted line is the
index's mean over 1 Jun - 31 Aug of that summer, i.e. its JJA-mean value.

Box means of the daily files differ slightly from the JJA box-difference index
of fig 25/28 (p2.dipole_index): SST is averaged here over the 0.25 deg ocean
points rather than the 1 deg coarsened field with its ocean-fraction mask. A
box difference is unchanged by removing a common box mean, so these are also
the indices of the box-mean-removed fig 36 maps.

Arguments, in any order:
  <NN>    the area fraction in percent (default 20), output suffix `_frac<NN>` as fig 36
  proj    lower strips show the daily projections onto the fig 36 `events` heatwave-day
          composites (b SST, b Z300, d precipitation) instead of the box indices,
          output suffix `_proj` (see projections())
  <YYYY>  one or more summers instead of the three EVENTS; a single one (e.g. 2026)
          gets one taller block with its own axis ranges, output suffix `_<YYYY>`

Output: figures/regression_composite/fig37_era5_hwday_timeline[_frac<NN>][_proj][_<YYYY>].png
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
import src.daily_anomaly as dan
import src.heatwave as hw
import src.pattern_2026 as p2
import src.viz2026 as vz

fig25_minus_box_mean = importlib.import_module("fig25_composite_maps").minus_box_mean

EVENTS = fig36.EVENTS
HW_RED = "#c2381f"
HW_PALE = "#eab3a6"
#: precipitation box of the bottom strip: the subtropical/mid-latitude North Atlantic
#: under the trough upstream of the European high
PR_BOX = dict(label="North Atlantic", detail="30–50°N, 40–10°W", lon=(-40.0, -10.0), lat=(30.0, 50.0))
#: heat flux box (figs 42, 44): the latitudes of PR_BOX, shifted 10 deg west to 50-20W, over the
#: extra ocean heat loss of the heatwave-day composite (fig 42 b), centred near 45N, 30W
HF_BOX = dict(label="heat flux box", detail="30–50°N, 50–20°W", lon=(-50.0, -20.0), lat=(30.0, 50.0))

#: (key, strip label, unit, fill colour of positive / negative values)
BOX_INDICES = [
    ("sst", f"SST {p2.DIPOLE_LABEL}", "°C", ("#e6a08a", "#8fb3d6")),
    ("z300", "Z300 EUR − NAL", "gpm", ("#e6a08a", "#8fb3d6")),
    ("pr", f"precipitation {PR_BOX['detail']}", "mm/day", ("#7fbfb0", "#d4b483")),
]
PROJ_INDICES = [
    ("sst", "SST pattern (Fig. 36 b, shading)", "amplitude", ("#e6a08a", "#8fb3d6")),
    ("z300", "Z300 pattern (Fig. 36 b, contours)", "amplitude", ("#e6a08a", "#8fb3d6")),
    ("pr", "precipitation pattern (Fig. 36 d)", "amplitude", ("#7fbfb0", "#d4b483")),
]


def box_mean(da, box):
    return p2.area_mean(da.where(p2.in_box(da, box)))


def indices(years) -> pd.DataFrame:
    """Daily SST MED - NAL, Z300 EUR - NAL and PR_BOX precipitation, May-Sep of `years`."""
    out = {}
    for var, f in [("sst", "era5_sst_daily_anom_na025.nc"), ("z300", "era5_z300_daily_anom_1deg.nc"),
                   ("pr", "era5_pr_daily_anom_1deg.nc")]:
        with xr.open_dataset(dan.DATA_DIR / f) as ds:
            x = ds[var].sel(time=ds.time.dt.year.isin(list(years))).load()
        if var == "sst":
            out[var] = box_mean(x, p2.DIPOLE_BOXES["med"]) - box_mean(x, p2.DIPOLE_BOXES["nal"])
        elif var == "z300":
            out[var] = box_mean(x, p2.Z300_BOXES["eur"]) - box_mean(x, p2.Z300_BOXES["nal"])
        else:
            out[var] = box_mean(x, PR_BOX)
    return pd.DataFrame({k: v.to_series() for k, v in out.items()})


def projections(years, fraction=hw.BOX_FRACTION) -> pd.DataFrame:
    """
    Daily amplitude of the heatwave-day composite patterns of fig 36 `events` (b, d) in
    the daily anomalies of `years`, May-Sep (p2.pattern_projection over p2.REGION).

    Each daily field is treated as its composite was: SST with the Red Sea masked and
    its box mean removed, Z300 minus its box mean, precipitation as it is. SST is
    projected on the 1 deg coarsened grid (invariant 3), Z300 and precipitation are
    1 deg already.
    """
    days = fig36.heatwave_days(fraction, EVENTS)
    pat_sst, pat_z, pat_pr = fig36.right_column(days)
    region = dict(lon=slice(*p2.REGION["lon"]), lat=slice(*p2.REGION["lat"]))
    out = {}
    for var, f in [("sst", "era5_sst_daily_anom_na025.nc"), ("z300", "era5_z300_daily_anom_1deg.nc"),
                   ("pr", "era5_pr_daily_anom_1deg.nc")]:
        with xr.open_dataset(dan.DATA_DIR / f) as ds:
            x = ds[var].sel(time=ds.time.dt.year.isin(list(years))).load()
        if var == "sst":
            x = p2.coarsen_to_1deg(p2.remove_spatial_mean(x.where(~p2.excluded_mask(x))))
            out[var] = p2.pattern_projection(x, p2.coarsen_to_1deg(pat_sst))
        elif var == "z300":
            out[var] = p2.pattern_projection(fig25_minus_box_mean(x).sel(**region), pat_z.sel(**region))
        else:
            out[var] = p2.pattern_projection(x.sel(**region), pat_pr.sel(**region))
    print(f"patterns from {len(days)} heatwave days")
    return pd.DataFrame({k: v.to_series() for k, v in out.items()})


def runs(days: pd.DatetimeIndex) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Consecutive stretches of `days` as (first, last)."""
    if not len(days):
        return []
    days = days.sort_values()
    breaks = np.flatnonzero(np.diff(days.values).astype("timedelta64[D]").astype(int) > 1)
    starts = np.r_[0, breaks + 1]
    ends = np.r_[breaks, len(days) - 1]
    return [(days[s], days[e]) for s, e in zip(starts, ends)]


def fmt_run(a, b):
    if a == b:
        return f"{a:%-d %b}"
    return f"{a:%-d}–{b:%-d %b}" if a.month == b.month else f"{a:%-d %b}–{b:%-d %b}"


def nice(v):
    v = max(v, 1e-6) * 1.08
    step = 10 ** np.floor(np.log10(v)) / 2
    return step * np.ceil(v / step)


def nice_lim(x):
    """Axis range rounded outward on each side separately: SST MED - NAL is positive
    throughout these summers, a symmetric axis would leave half the strip empty."""
    return -nice(max(-float(np.nanmin(x)), 0)), nice(max(float(np.nanmax(x)), 0))


def main(fraction=hw.BOX_FRACTION, years=EVENTS, proj=False):
    years = list(years)
    single = len(years) == 1
    INDICES = PROJ_INDICES if proj else BOX_INDICES
    with xr.open_dataset(fig36.HW_FILE) as ds:
        df = ds[["frac"]].to_dataframe()
    df = df[df.index.year.isin(years)].join(projections(years, fraction) if proj else indices(years))
    vz.use_style()
    tag = "" if np.isclose(fraction, hw.BOX_FRACTION) else f"_frac{round(100 * fraction)}"
    tag += "_proj" if proj else ""
    tag += f"_{years[0]}" if single else ""
    out = fig36.OUT_DIR / f"fig37_era5_hwday_timeline{tag}.png"
    shared = ("" if single else " Each axis is shared by the three summers.")

    caption = (
        f"Top strip{'' if single else ' of each summer'}: daily share of the land area of {hw.MEAN_BOX_LABEL} that is "
        "inside a heatwave (≥ 3 consecutive days above the calendar-day 90th percentile of Tmax "
        "anomaly, 1991–2020, per 0.25° grid point; ERA5), 1 May – 30 September. Red: the regional "
        f"heatwave days, JJA days with at least {fraction:.0%} of the box's land in a heatwave "
        "(dashed line), the days composited in Fig. 36 (events version); pale red: days above the "
        "line in May or September, not counted (JJA only). Lower strips: " + (
            "daily ERA5 anomalies (against the smoothed 1991–2020 calendar-day climatology) "
            "projected onto the heatwave-day composite patterns of Fig. 36 (events version): SST "
            "(b, shading; each day's box mean removed, 1° grid), 300 hPa geopotential height (b, "
            "contours; box mean removed) and precipitation (d), over "
            f"{p2.REGION_LABEL}. Amplitude a of the cos(lat)-weighted least-squares fit "
            "anomaly ≈ a × pattern: 1 is the composite at its own strength, 0 none of it, "
            "negative the opposite pattern; the patterns are the mean of the heatwave days of "
            "1947, 2003 and 2026, so those days average 1 by construction"
            if proj else
            "daily ERA5 anomalies against the smoothed 1991–2020 calendar-day climatology, as box "
            f"means: SST Mediterranean ({p2.DIPOLE_BOXES['med']['detail']}) minus North Atlantic "
            f"({p2.DIPOLE_BOXES['nal']['detail']}); 300 hPa geopotential height Europe "
            f"({p2.Z300_BOXES['eur']['detail']}) minus the same North Atlantic box; precipitation "
            f"over {PR_BOX['detail']}") + (". Pale red shading: the heatwave days." if proj else
                ". Red tick band and pale shading: the heatwave days; dotted: the mean over "
                "June–August of that summer.") + " Grey shading: outside JJA." + shared)
    text = textwrap.fill(caption, fig22.CAPTION_WIDTH)
    caption_in = fig22.CAPTION_HEAD_IN + fig22.LINE_IN * (text.count("\n") + 1)
    width = fig18.FIG_SIZE[0]
    block_in = 5.6 if single else 3.3
    height = caption_in + len(years) * block_in + 0.35
    fig = plt.figure(figsize=(width, height))
    fig.patch.set_facecolor("white")
    outer = fig.add_gridspec(len(years), 1, left=0.13, right=0.975, top=1 - 0.12 / height,
                             bottom=(caption_in + 0.3) / height, hspace=0.42)
    ymax = 100 * max(0.5, float(df.frac.max()) + 0.05)
    lims = {k: nice_lim(df[k]) for k, *_ in INDICES}
    fs = fig18.FS - 0.5

    for i, (y, letter) in enumerate(zip(years, "abc")):
        d = df[df.index.year == y]
        jja = d.index.month.isin(fig36.JJA)
        above = d.frac >= fraction
        counted = above & jja
        rr = runs(d.index[counted])
        gs = outer[i].subgridspec(1 + len(INDICES), 1, height_ratios=[1.4 if not single else 1.1] + [1] * len(INDICES),
                                  hspace=0.2 if not single else 0.08)
        axes = [fig.add_subplot(gs[0])]
        axes += [fig.add_subplot(gs[k], sharex=axes[0]) for k in range(1, 1 + len(INDICES))]
        half = pd.Timedelta(hours=12)
        for ax in axes:
            ax.axvspan(d.index[0] - half, pd.Timestamp(f"{y}-06-01") - half, color="#f0efec", zorder=0, lw=0)
            ax.axvspan(pd.Timestamp(f"{y}-09-01") - half, d.index[-1] + half, color="#f0efec", zorder=0, lw=0)
            ax.tick_params(labelsize=fs)
            ax.grid(axis="y", lw=0.4, alpha=0.5)
            if ax is not axes[-1]:
                ax.tick_params(labelbottom=False)

        ax = axes[0]
        colors = np.where(counted, HW_RED, np.where(above, HW_PALE, vz.CONTEXT))
        ax.bar(d.index, 100 * d.frac, width=0.9, color=colors, zorder=2, lw=0)
        ax.axhline(100 * fraction, color=vz.INK, ls="--", lw=0.8, zorder=3)
        ax.set_ylim(0, ymax)
        ax.set_ylabel("land area in\na heatwave (%)", fontsize=fs, color=vz.INK_SOFT)
        listing = ", ".join(fmt_run(a, b) for a, b in rr) or "none"
        ax.set_title(f"{'' if single else f'({letter}) '}{y}: {int(counted.sum())} heatwave days in JJA", loc="left",
                     fontsize=fig18.FS + 0.5, color=vz.INK, pad=14)
        ax.text(0, 1.03, textwrap.fill(listing, 150), transform=ax.transAxes, ha="left",
                va="bottom", fontsize=fig18.FS - 1, color=HW_RED)

        summary = []
        for ax, (k, label, unit, (pos, neg)) in zip(axes[1:], INDICES):
            v = d[k]
            for a, b in rr:
                ax.axvspan(a - half, b + half, color=HW_PALE, alpha=0.3, zorder=1, lw=0)
                if not proj:
                    ax.axvspan(a - half, b + half, ymin=0.93, color=HW_RED, zorder=5, lw=0)
            ax.fill_between(d.index, 0, v, where=v >= 0, color=pos, lw=0, zorder=2, interpolate=True)
            ax.fill_between(d.index, 0, v, where=v < 0, color=neg, lw=0, zorder=2, interpolate=True)
            ax.plot(d.index, v, color=vz.INK, lw=0.7, zorder=3)
            ax.axhline(0, color=vz.INK_SOFT, lw=0.5, zorder=2.5)
            m = float(v[jja].mean())
            if not proj:      # proj: shading only, no reference lines below the top strip
                ax.plot([pd.Timestamp(f"{y}-06-01"), pd.Timestamp(f"{y}-08-31")], [m, m],
                        color=vz.INK, ls=":", lw=1.0, zorder=4)
            ax.set_ylim(*lims[k])
            ax.set_ylabel(unit, fontsize=fs, color=vz.INK_SOFT)
            ax.text(0.006, 0.88, label, transform=ax.transAxes, ha="left", va="top", fontsize=fs,
                    color=vz.INK, zorder=6,
                    bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85))
            hwm = float(v[counted].mean()) if counted.any() else np.nan
            summary.append(f"{k} JJA {m:+.2f} hw {hwm:+.2f} max {v.max():+.2f} min {v.min():+.2f}")

        ax = axes[-1]
        ax.set_xlim(d.index[0] - pd.Timedelta(days=1), d.index[-1] + pd.Timedelta(days=1))
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_minor_locator(mdates.DayLocator(bymonthday=[8, 15, 22]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("1 %b"))
        fig.align_ylabels(axes)
        print(f"{y}: {int(counted.sum())} JJA days; {listing}; " + "; ".join(summary))

    head = (f"ERA5 regional heatwave days ({fraction:.0%} of {hw.MEAN_BOX_LABEL} land) and daily "
            f"{'projections on the heatwave-day patterns' if proj else 'box indices'}, {', '.join(map(str, years))}")
    fig.text(0.012, (caption_in - 0.04) / height, head, ha="left", va="top",
             fontsize=fig18.FS, fontweight="bold", color=vz.INK)
    fig.text(0.012, (caption_in - fig22.CAPTION_HEAD_IN) / height, text, ha="left",
             va="top", fontsize=fig18.FS, color=vz.INK, linespacing=1.45)
    fig36.OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), facecolor="white")
    print(f"wrote {out}")


if __name__ == "__main__":
    args = sys.argv[1:]
    fracs = [float(a) / 100 for a in args if a.isdigit() and len(a) < 4]
    yrs = [int(a) for a in args if a.isdigit() and len(a) == 4]
    main(fracs[0] if fracs else hw.BOX_FRACTION, yrs or EVENTS, "proj" in args)
