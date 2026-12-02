"""
Figure 39 -- the regional heatwave days of one summer (default 2026) against
the synoptic (2-10 day) precipitation and surface latent + sensible heat flux over the
North Atlantic box of fig 37, 1 May - 30 Sep; the timeline companion of fig 38.

Three strips on one time axis, drawn as the `proj` version of fig 37 (heatwave
days as pale shading only, no reference lines):
  area    share of the land area of hw.MEAN_BOX in a heatwave, as fig 37
  precip  2-10 day band of the daily precipitation anomaly, box mean over fig37.PR_BOX
  THF     the same for latent + sensible heat flux, ECMWF sign (positive downward)
  SLHF    the same for the latent heat flux alone, on the THF axis range

Box mean first, then band-pass: both are linear, so the order does not matter,
and a 1-D series is cheaper. The band-pass (src/daily_anomaly.synoptic) runs
over 1 May - 30 Sep of each summer, so 1-30 May and 1-30 Sep are empty (the
filter's 30-day edges); all of June-August is there.

Arguments, in any order:
  <YYYY>  one or more summers (default 2026); several get one block each
  <NN>    area fraction in percent (default 20), suffix `_frac<NN>`

Output: figures/regression_composite/fig39_era5_hwday_synoptic_timeline[_frac<NN>]_<YYYY>[_<YYYY>...].png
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

BOX = fig37.PR_BOX
#: (key, strip label, unit, fill colour of positive / negative values)
INDICES = [
    ("pr", f"precipitation, 2–10 day band, {BOX['detail']}", "mm/day", ("#7fbfb0", "#d4b483")),
    ("thf", f"latent + sensible heat flux (downward), 2–10 day band, {BOX['detail']}", "W m⁻²",
     ("#e6a08a", "#8fb3d6")),
    ("slhf", f"latent heat flux (downward), 2–10 day band, {BOX['detail']}", "W m⁻²",
     ("#e6a08a", "#8fb3d6")),
]
#: strips drawn on the axis range of another (SLHF on THF's: the sensible part is the difference)
SHARE_LIM = {"slhf": "thf"}


def synoptic_box(years) -> pd.DataFrame:
    """Daily 2-10 day band of the PR_BOX mean of pr and thf, May-Sep of `years`."""
    out = {}
    for var, *_ in INDICES:
        with xr.open_dataset(fig36.daily_file(var)) as ds:
            x = ds[var].sel(time=ds.time.dt.year.isin(list(years))).load()
        out[var] = dan.synoptic(fig37.box_mean(x, BOX))
    return pd.DataFrame({k: v.to_series() for k, v in out.items()})


def main(fraction=hw.BOX_FRACTION, years=(2026,)):
    years = list(years)
    with xr.open_dataset(fig36.HW_FILE) as ds:
        df = ds[["frac"]].to_dataframe()
    df = df[df.index.year.isin(years)].join(synoptic_box(years))
    vz.use_style()
    tag = "" if np.isclose(fraction, hw.BOX_FRACTION) else f"_frac{round(100 * fraction)}"
    out = fig36.OUT_DIR / f"fig39_era5_hwday_synoptic_timeline{tag}_{'_'.join(map(str, years))}.png"
    single = len(years) == 1

    caption = (
        f"Top strip{'' if single else ' of each summer'}: daily share of the land area of "
        f"{hw.MEAN_BOX_LABEL} that is inside a heatwave (≥ 3 consecutive days above the "
        "calendar-day 90th percentile of Tmax anomaly, 1991–2020, per 0.25° grid point; ERA5), "
        "1 May – 30 September. Red: the regional heatwave days, JJA days with at least "
        f"{fraction:.0%} of the box's land in a heatwave (dashed line), the days composited in "
        "Figs. 36 and 38; pale red: days above the line in May or September, not counted (JJA "
        "only). Lower strips: ERA5 daily anomalies (against the smoothed 1991–2020 calendar-day "
        f"climatology), averaged over {BOX['detail']} (solid box in Fig. 38) and band-passed to "
        "2–10 days (61-weight Lanczos filter, Duchon 1979, over 1 May – 30 September of the "
        "summer, so the first and last 30 days are empty): precipitation (ERA5 forecast "
        "precipitation; green wetter), surface latent plus sensible heat flux, and "
        "latent heat flux alone (same axis range), ECMWF sign, positive downward (red: the ocean gains heat or loses less). Pale red "
        "shading: the heatwave days. Grey shading: outside JJA."
        + ("" if single else " Each axis is shared by the summers."))
    text = textwrap.fill(caption, fig22.CAPTION_WIDTH)
    caption_in = fig22.CAPTION_HEAD_IN + fig22.LINE_IN * (text.count("\n") + 1)
    width = fig18.FIG_SIZE[0]
    block_in = 5.4 if single else 3.6
    height = caption_in + len(years) * block_in + 0.35
    fig = plt.figure(figsize=(width, height))
    fig.patch.set_facecolor("white")
    outer = fig.add_gridspec(len(years), 1, left=0.13, right=0.975, top=1 - 0.12 / height,
                             bottom=(caption_in + 0.3) / height, hspace=0.42)
    ymax = 100 * max(0.5, float(df.frac.max()) + 0.05)
    lims = {k: fig37.nice_lim(df[k].dropna()) for k, *_ in INDICES}
    for k, other in SHARE_LIM.items():
        lo, hi = fig37.nice_lim(pd.concat([df[k], df[other]]).dropna())
        lims[k] = lims[other] = (lo, hi)
    fs = fig18.FS - 0.5
    half = pd.Timedelta(hours=12)

    for i, y in enumerate(years):
        d = df[df.index.year == y]
        jja = d.index.month.isin(fig36.JJA)
        above = d.frac >= fraction
        counted = above & jja
        rr = fig37.runs(d.index[counted])
        gs = outer[i].subgridspec(1 + len(INDICES), 1, height_ratios=[1.1] + [1] * len(INDICES),
                                  hspace=0.1)
        axes = [fig.add_subplot(gs[0])]
        axes += [fig.add_subplot(gs[k], sharex=axes[0]) for k in range(1, 1 + len(INDICES))]
        for ax in axes:
            ax.axvspan(d.index[0] - half, pd.Timestamp(f"{y}-06-01") - half, color="#f0efec", zorder=0, lw=0)
            ax.axvspan(pd.Timestamp(f"{y}-09-01") - half, d.index[-1] + half, color="#f0efec", zorder=0, lw=0)
            ax.tick_params(labelsize=fs)
            ax.grid(axis="y", lw=0.4, alpha=0.5)
            if ax is not axes[-1]:
                ax.tick_params(labelbottom=False)

        ax = axes[0]
        colors = np.where(counted, fig37.HW_RED, np.where(above, fig37.HW_PALE, vz.CONTEXT))
        ax.bar(d.index, 100 * d.frac, width=0.9, color=colors, zorder=2, lw=0)
        ax.axhline(100 * fraction, color=vz.INK, ls="--", lw=0.8, zorder=3)
        ax.set_ylim(0, ymax)
        ax.set_ylabel("land area in\na heatwave (%)", fontsize=fs, color=vz.INK_SOFT)
        listing = ", ".join(fig37.fmt_run(a, b) for a, b in rr) or "none"
        ax.set_title(f"{y}: {int(counted.sum())} heatwave days in JJA", loc="left",
                     fontsize=fig18.FS + 0.5, color=vz.INK, pad=14)
        ax.text(0, 1.03, textwrap.fill(listing, 150), transform=ax.transAxes, ha="left",
                va="bottom", fontsize=fig18.FS - 1, color=fig37.HW_RED)

        summary = []
        for ax, (k, label, unit, (pos, neg)) in zip(axes[1:], INDICES):
            v = d[k]
            for a, b in rr:
                ax.axvspan(a - half, b + half, color=fig37.HW_PALE, alpha=0.3, zorder=1, lw=0)
            ok = v.notna()
            ax.fill_between(d.index, 0, v, where=ok & (v >= 0), color=pos, lw=0, zorder=2, interpolate=True)
            ax.fill_between(d.index, 0, v, where=ok & (v < 0), color=neg, lw=0, zorder=2, interpolate=True)
            ax.plot(d.index, v, color=vz.INK, lw=0.7, zorder=3)
            ax.axhline(0, color=vz.INK_SOFT, lw=0.5, zorder=2.5)
            ax.set_ylim(*lims[k])
            ax.set_ylabel(unit, fontsize=fs, color=vz.INK_SOFT)
            ax.text(0.006, 0.9, label, transform=ax.transAxes, ha="left", va="top", fontsize=fs,
                    color=vz.INK, zorder=6,
                    bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85))
            hwm = float(v[counted].mean()) if counted.any() else np.nan
            summary.append(f"{k} JJA {float(v[jja].mean()):+.2f} hw {hwm:+.2f} "
                           f"sd {float(v[jja].std()):.2f}")

        ax = axes[-1]
        ax.set_xlim(d.index[0] - pd.Timedelta(days=1), d.index[-1] + pd.Timedelta(days=1))
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_minor_locator(mdates.DayLocator(bymonthday=[8, 15, 22]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("1 %b"))
        fig.align_ylabels(axes)
        print(f"{y}: {int(counted.sum())} JJA days; {listing}; " + "; ".join(summary))

    # short enough for one line: a longer heading widens the tight bounding box past the strips
    head = (f"ERA5 heatwave days and 2–10 day precipitation and surface heat fluxes, "
            f"{', '.join(map(str, years))}")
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
    main(fracs[0] if fracs else hw.BOX_FRACTION, yrs or [2026])
