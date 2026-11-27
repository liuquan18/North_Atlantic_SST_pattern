"""
Figure 37 -- which days of the three observed heatwave summers (1947, 2003,
2026; fig 25 a) are the regional heatwave days composited in fig 36
(`events` version).

One panel per summer, 1 May - 30 Sep:
  bars    share of the land area of hw.MEAN_BOX (35-60N, 10W-30E) inside a
          grid-point heatwave (data/heatwave_boxmean/era5_heatwave_boxmean.nc,
          `frac`); red where the day counts as a heatwave day (frac >=
          hw.BOX_FRACTION = 20% and in JJA), pale red where frac reaches 20% in
          May or September (not counted: fig 36 is JJA only)
  dashed  the 20% line
  line    area-mean daily Tmax anomaly over the box's land (right axis, `tmax_anom`)
The panel subtitle lists the counted days as date ranges.

Argument: the area fraction in percent (default 20), output suffix `_frac<NN>`
as fig 36.

Output: figures/regression_composite/fig37_era5_hwday_timeline[_frac<NN>].png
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
import src.heatwave as hw
import src.viz2026 as vz

EVENTS = fig36.EVENTS
HW_RED = "#c2381f"
HW_PALE = "#eab3a6"
TMAX_COLOR = vz.INK_SOFT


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


def main(fraction=hw.BOX_FRACTION):
    with xr.open_dataset(fig36.HW_FILE) as ds:
        df = ds[["frac", "tmax_anom"]].to_dataframe()
    vz.use_style()
    tag = "" if np.isclose(fraction, hw.BOX_FRACTION) else f"_frac{round(100 * fraction)}"
    out = fig36.OUT_DIR / f"fig37_era5_hwday_timeline{tag}.png"

    caption = (
        f"Bars: daily share of the land area of {hw.MEAN_BOX_LABEL} that is inside a heatwave "
        "(≥ 3 consecutive days above the calendar-day 90th percentile of Tmax anomaly, 1991–2020, "
        f"per 0.25° grid point; ERA5), 1 May – 30 September. Red: the regional heatwave days, "
        f"JJA days with at least {fraction:.0%} of the box's land in a heatwave (dashed line), "
        "the days composited in Fig. 36 (events version); pale red: days above the line in May "
        "or September, not counted (JJA only). Grey line, right axis: area-mean daily Tmax "
        "anomaly over the box's land against the 1991–2020 calendar-day mean. Shaded: outside "
        "JJA. The subtitle of each panel lists the counted days.")
    text = textwrap.fill(caption, fig22.CAPTION_WIDTH)
    caption_in = fig22.CAPTION_HEAD_IN + fig22.LINE_IN * (text.count("\n") + 1)
    width = fig18.FIG_SIZE[0]
    row_in = 1.75
    height = caption_in + len(EVENTS) * row_in + 0.35
    fig = plt.figure(figsize=(width, height))
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(len(EVENTS), 1, left=0.075, right=0.925, top=1 - 0.12 / height,
                          bottom=(caption_in + 0.3) / height, hspace=0.75)
    ymax = 100 * max(0.5, float(df.frac[df.index.year.isin(EVENTS)].max()) + 0.05)
    tmax_lim = max(abs(df.tmax_anom[df.index.year.isin(EVENTS)]).max() + 0.5, 4)

    for i, (y, letter) in enumerate(zip(EVENTS, "abc")):
        d = df[df.index.year == y]
        jja = d.index.month.isin(fig36.JJA)
        above = d.frac >= fraction
        counted = above & jja
        colors = np.where(counted, HW_RED, np.where(above, HW_PALE, vz.CONTEXT))
        ax = fig.add_subplot(gs[i])
        ax.axvspan(d.index[0] - pd.Timedelta(hours=12), pd.Timestamp(f"{y}-06-01") - pd.Timedelta(hours=12),
                   color="#f0efec", zorder=0, lw=0)
        ax.axvspan(pd.Timestamp(f"{y}-09-01") - pd.Timedelta(hours=12), d.index[-1] + pd.Timedelta(hours=12),
                   color="#f0efec", zorder=0, lw=0)
        ax.bar(d.index, 100 * d.frac, width=0.9, color=colors, zorder=2, lw=0)
        ax.axhline(100 * fraction, color=vz.INK, ls="--", lw=0.8, zorder=3)
        ax.set_xlim(d.index[0] - pd.Timedelta(days=1), d.index[-1] + pd.Timedelta(days=1))
        ax.set_ylim(0, ymax)
        ax.set_ylabel("land area in\na heatwave (%)", fontsize=fig18.FS - 0.5, color=vz.INK_SOFT)
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_minor_locator(mdates.DayLocator(bymonthday=[8, 15, 22]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("1 %b"))
        ax.tick_params(labelsize=fig18.FS - 0.5)
        ax.grid(axis="y", lw=0.4, alpha=0.5)

        tx = ax.twinx()
        tx.plot(d.index, d.tmax_anom, color=TMAX_COLOR, lw=0.9, zorder=4)
        tx.axhline(0, color=TMAX_COLOR, lw=0.4, alpha=0.6)
        tx.set_ylim(-tmax_lim, tmax_lim)
        tx.set_ylabel("Tmax anomaly (°C)", fontsize=fig18.FS - 0.5, color=TMAX_COLOR)
        tx.tick_params(labelsize=fig18.FS - 0.5, colors=TMAX_COLOR)
        tx.grid(False)

        rr = runs(d.index[counted])
        listing = ", ".join(fmt_run(a, b) for a, b in rr) or "none"
        ax.set_title(f"({letter}) {y}: {int(counted.sum())} heatwave days in JJA", loc="left",
                     fontsize=fig18.FS + 0.5, color=vz.INK, pad=14)
        ax.text(0, 1.02, textwrap.fill(listing, 150), transform=ax.transAxes, ha="left",
                va="bottom", fontsize=fig18.FS - 1, color=HW_RED)
        print(f"{y}: {int(counted.sum())} JJA days, max frac {d.frac.max():.2f} "
              f"on {d.frac.idxmax():%d %b}; {listing}; "
              f"May/Sep days above: {int((above & ~jja).sum())}")

    head = f"ERA5 regional heatwave days ({fraction:.0%} of {hw.MEAN_BOX_LABEL} land) in 1947, 2003 and 2026"
    fig.text(0.012, (caption_in - 0.04) / height, head, ha="left", va="top",
             fontsize=fig18.FS, fontweight="bold", color=vz.INK)
    fig.text(0.012, (caption_in - fig22.CAPTION_HEAD_IN) / height, text, ha="left",
             va="top", fontsize=fig18.FS, color=vz.INK, linespacing=1.45)
    fig36.OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), facecolor="white")
    print(f"wrote {out}")


if __name__ == "__main__":
    main(*[float(a) / 100 for a in sys.argv[1:2]])
