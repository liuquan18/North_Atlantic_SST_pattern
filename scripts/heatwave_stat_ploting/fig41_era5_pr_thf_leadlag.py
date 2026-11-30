"""
Figure 41 -- daily lead-lag correlation of precipitation with the synoptic
(2-10 day) surface latent + sensible heat flux over the North Atlantic box of
figs 38-40 (fig37.PR_BOX, 30-50N, 40-10W), ERA5 1940-2026: the general
(climatological) relation behind the fig 40 Hovmoeller diagram.

  P(t)  precipitation, daily anomaly (data/daily_anomaly/, against the smoothed
        1991-2020 calendar-day climatology) minus the June-August mean of the
        daily anomalies of the same summer, unfiltered, cos(lat)-weighted box mean
  H(t)  latent + sensible heat flux (SSHF + SLHF, ECMWF sign: positive downward,
        so negative = more heat lost by the surface), box mean, band-passed to
        2-10 days over 1 May - 30 Sep of the summer (src/daily_anomaly.synoptic;
        box mean and filter are linear, so their order does not matter)

Wording: "latent + sensible", never "turbulent" -- here that word would read as
"band-passed". Data key `thf`.

r(lag) = corr(P(t), H(t + lag)), t the JJA days, pairs within the same summer,
pooled over 1940-2026 (src.pattern_2026.lagged_sums, as fig 34), with the 5-95%
range of a bootstrap over whole years. lag > 0: the heat flux follows the
precipitation. H is NaN on 1-30 May and 1-30 Sep (filter edges), so at |lag| > 0
the pairs whose t + lag falls there are skipped.

Tried and dropped (2026-11-30): r per grid point or per longitude of the 30-50N
mean, then averaged, and precipitation band-passed as well -- all peak at
r(+1) = -0.11 to -0.14 like the box mean, so the weak signal is not
cancellation inside the box; the point-wise versions add a positive r at lag 0
(+0.07 to +0.11). A single summer (2026) swings by +-0.2 and is not shown.

Output: figures/regression_composite/fig41_era5_pr_thf_leadlag.png
"""
import importlib
import sys
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, "/work/mh0033/m300883/North_Atlantic_SST_pattern")
sys.path.insert(0, str(Path(__file__).resolve().parent))
fig18 = importlib.import_module("fig18_era5_return_period_mpige")
fig22 = importlib.import_module("fig22_era5_hwd_corr_mpige")
fig34 = importlib.import_module("fig34_era5_sst_precip_leadlag")
fig36 = importlib.import_module("fig36_era5_jja_vs_hwday_composite")
fig37 = importlib.import_module("fig37_era5_hwday_timeline")
import src.daily_anomaly as dan
import src.pattern_2026 as p2
import src.viz2026 as vz

OUT = fig36.OUT_DIR / "fig41_era5_pr_thf_leadlag.png"
BOX = fig37.PR_BOX
LAGS = np.arange(-10, 11)
BASE_MONTHS = fig36.JJA
N_BOOT = 1000
REPORT_LAGS = (-3, -2, -1, 0, 1, 2, 3)


def box_series(var) -> xr.DataArray:
    """cos(lat)-weighted BOX mean of the daily anomaly of `var`, 1 May - 30 Sep of every year."""
    with xr.open_dataset(fig36.daily_file(var)) as ds:
        x = ds[var].sel(lat=slice(*BOX["lat"]), lon=slice(*BOX["lon"])).load()
    return x.weighted(np.cos(np.deg2rad(x.lat))).mean(("lat", "lon"))


def series() -> tuple[pd.Series, pd.Series]:
    """P: precipitation minus each summer's JJA mean; H: 2-10 day latent + sensible heat flux."""
    pr = box_series("pr").to_series()
    jja = pr[pr.index.month.isin(BASE_MONTHS)].groupby(lambda t: t.year).mean()
    pr = pr - jja.reindex(pr.index.year).values
    hf = dan.synoptic(box_series("thf")).to_series()
    return pr, hf


def year_sums(s: pd.Series, p: pd.Series) -> np.ndarray:
    """Per-year pair sums (years, lags, 6) of s(t), p(t + lag) over the JJA days t."""
    sums = []
    for _, sy in s.groupby(s.index.year):
        py = p.loc[sy.index]
        sums.append(p2.lagged_sums(sy.values, py.values, sy.index.month.isin(BASE_MONTHS), LAGS))
    return np.stack(sums)


def figure(r, band, n_days):
    vz.use_style()
    fs = fig18.FS
    caption = (
        f"Pearson correlation between ERA5 daily precipitation over {BOX['detail']} on day t and "
        "the surface latent plus sensible heat flux over the same box on day t + lag, 1940–2026. "
        "Precipitation: daily anomaly against the smoothed 1991–2020 calendar-day climatology, "
        "minus the June–August mean of the daily anomalies of the same summer, unfiltered. Heat "
        "flux: daily anomaly band-passed to 2–10 days (61-weight Lanczos filter, Duchon 1979, over "
        "1 May – 30 September of each summer), ECMWF sign, positive downward, so a negative "
        "correlation means more heat lost by the surface when (lag 0), after (lag > 0) or before "
        "(lag < 0) it rains. Base days t: June–August; pairs within the same summer, pooled over "
        f"the summers ({n_days} base days at lag 0, fewer at |lag| > 0 where t + lag falls outside "
        "31 May – 31 August, the filtered range). Both series are box means (cos-latitude "
        f"weighted). Shading: 5–95% range of {N_BOOT} bootstrap resamples of whole years.")
    text = textwrap.fill(caption, fig22.CAPTION_WIDTH)
    caption_in = fig22.CAPTION_HEAD_IN + fig22.LINE_IN * (text.count("\n") + 1)
    panel_in, top_in, bottom_in = 2.6, 0.15, 0.55
    height = top_in + panel_in + bottom_in + caption_in
    fig, ax = plt.subplots(figsize=(fig18.FIG_SIZE[0] * 0.75, height))
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.12, right=0.97, top=1 - top_in / height,
                        bottom=(caption_in + bottom_in) / height)
    ax.fill_between(LAGS, *band, color=fig18.OBS, alpha=0.13, lw=0, zorder=1)
    ax.plot(LAGS, r, color=fig18.OBS, lw=1.4, marker="o", ms=2.5, zorder=3)
    ax.axhline(0, color=vz.INK_SOFT, lw=0.6, zorder=0.5)
    ax.axvline(0, color=vz.INK_SOFT, lw=0.6, ls=":", zorder=0.5)
    ax.set_xlim(LAGS[0], LAGS[-1])
    ax.set_xticks(np.arange(LAGS[0], LAGS[-1] + 1, 2))
    ax.set_xlabel("Lag (days)", fontsize=fs)
    ax.set_ylabel("Correlation r", fontsize=fs)
    ax.tick_params(labelsize=fs - 0.5)
    ax.text(0.0, -0.105, "← heat flux leads", transform=ax.transAxes, ha="left", va="top",
            fontsize=fs - 0.5, color=vz.INK_SOFT)
    ax.text(1.0, -0.105, "precipitation leads →", transform=ax.transAxes, ha="right", va="top",
            fontsize=fs - 0.5, color=vz.INK_SOFT)
    fig18.style_axes([ax])
    head = "Lead–lag correlation of precipitation and 2–10 day surface heat flux, North Atlantic"
    fig.text(0.012, (caption_in - 0.04) / height, head, ha="left", va="top", fontsize=fs,
             fontweight="bold", color=vz.INK)
    fig.text(0.012, (caption_in - fig22.CAPTION_HEAD_IN) / height, text, ha="left", va="top",
             fontsize=fs, color=vz.INK, linespacing=1.45)
    fig36.OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300, facecolor="white")
    fig.savefig(OUT.with_suffix(".pdf"), facecolor="white")
    print(f"wrote {OUT}")


def main():
    pr, hf = series()
    sums = year_sums(pr, hf)
    r = p2.corr_from_sums(sums.sum(0))
    band = np.nanpercentile(fig34.bootstrap(sums, np.random.default_rng(0)), [5, 95], axis=0)
    k = int(np.nanargmax(np.abs(r)))
    print("ERA5 1940–2026: " + ", ".join(f"r({l:+d}) {r[list(LAGS).index(l)]:+.2f}" for l in REPORT_LAGS)
          + f"; extremum r({LAGS[k]:+d}) = {r[k]:+.2f}")
    figure(r, band, int(sums.sum(0)[list(LAGS).index(0), 0]))


if __name__ == "__main__":
    main()
