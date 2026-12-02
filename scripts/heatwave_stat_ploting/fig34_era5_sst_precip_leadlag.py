"""
Figure 34 -- who leads: the daily lead-lag correlation of the SST contrast
MED - NAL and the west - east precipitation difference across 0 deg at
40-60N in ERA5.

  S(t)  daily MED - NAL SST box difference over the sea cells of the 1 deg
        ocean mask (as data/sst_pattern_corr/box_difference.nc, but daily)
  P(t)  daily precipitation over 30W-0, 40-60N (west, the North-East Atlantic)
        minus that over 0-30E, 40-60N (east, Europe), box means over land and
        sea (data/precip/era5_daily_sst_precip_indices.nc, pr_w - pr_e,
        pre_process/17_era5_daily_indices.sh); positive like MED - NAL: the
        Atlantic side wetter, Europe drier

Anomalies: daily climatology over 1991-2020 (per calendar day, smoothed by a
31-day running mean), then each summer's April-October mean removed, so only
the day-to-week variations within a season remain (no interannual signal, no
trend).

r(lag) = corr(S(t), P(t + lag)), t the JJA days, pairs within the same
year's April-October record, pooled over the years (src.pattern_2026.lagged_sums).
lag > 0: SST leads; lag < 0: precipitation leads. ERA5 1940-2026 with the 5-95%
range of a bootstrap over whole years, and ERA5 1990-2026. Prints r at a few
lags, the extremum and the e-folding times of the autocorrelations, and the
same correlations for each precipitation box alone.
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
import src.heatwave as hw
import src.pattern_2026 as p2
import src.viz2026 as vz

IN = p2.PROJECT_ROOT / "data" / "precip" / "era5_daily_sst_precip_indices.nc"
OUT = p2.FIG_DIR / "fig34_era5_sst_precip_leadlag.png"
LAGS = np.arange(-40, 41)
BASE_MONTHS = (6, 7, 8)
SMOOTH_DAYS = 31
N_BOOT = 1000
PERIODS = {"ERA5 1940–2026": (1940, p2.REF_YEAR), "ERA5 1990–2026": (1990, p2.REF_YEAR)}
#: the precipitation index: west box minus east box (pre_process/daily_indices.py PR_BOXES)
PR_SHORT = "west − east precipitation"
PR_DETAIL = "30°W–0° minus 0°–30°E, 40–60°N"
PR_SEASONAL_BOXES = {"pr_w": (-30, 0), "pr_e": (0, 30)}
REPORT_LAGS = (-20, -10, -5, 0, 5, 10, 20)


def anomalies(x: pd.Series) -> pd.Series:
    """Daily anomaly against the smoothed 1991-2020 calendar-day climatology, each
    year's April-October mean removed."""
    doy = hw.noleap_doy(x.index)
    ref = x.index.year.isin(range(p2.CLIM_PERIOD[0], p2.CLIM_PERIOD[1] + 1))
    clim = hw.daily_climatology(x.values[:, None], doy, ref)[:, 0]
    clim = pd.Series(clim).rolling(SMOOTH_DAYS, center=True,
                                   min_periods=SMOOTH_DAYS // 2 + 1).mean().values
    a = pd.Series(x.values - clim[doy], index=x.index)
    return a - a.groupby(a.index.year).transform("mean")


def year_sums(s: pd.Series, p: pd.Series, lags) -> tuple[np.ndarray, np.ndarray]:
    """Per-year pair sums (years, lags, 6) of S(t), P(t + lag) over the JJA days t."""
    years, sums = [], []
    for y, sy in s.groupby(s.index.year):
        py = p.loc[sy.index]
        sums.append(p2.lagged_sums(sy.values, py.values, sy.index.month.isin(BASE_MONTHS), lags))
        years.append(y)
    return np.array(years), np.stack(sums)


def bootstrap(sums: np.ndarray, rng) -> np.ndarray:
    """r of N_BOOT resamples of whole years (with replacement), (N_BOOT, lags)."""
    ny = len(sums)
    counts = rng.multinomial(ny, np.full(ny, 1 / ny), size=N_BOOT).astype(float)
    return p2.corr_from_sums(np.einsum("by,ylk->blk", counts, sums))


def efold(x: pd.Series) -> int:
    """First lag (days) at which the JJA-based autocorrelation drops below 1/e."""
    lags = np.arange(0, 61)
    _, sums = year_sums(x, x, lags)
    r = p2.corr_from_sums(sums.sum(0))
    below = np.flatnonzero(r < np.exp(-1))
    return int(lags[below[0]]) if len(below) else lags[-1]


def figure(curves, band, check):
    vz.use_style()
    fs = fig18.FS
    caption = (
        f"Pearson correlation between the daily SST contrast {p2.DIPOLE_LABEL} on day t (the box "
        f"difference of {p2.DIPOLE_BOXES['med']['detail']} minus {p2.DIPOLE_BOXES['nal']['detail']}, "
        "sea cells of the 1° ocean mask, as the seasonal index) and the daily precipitation "
        f"difference {PR_DETAIL} (box means over land and sea; positive: wetter over the "
        "North-East Atlantic than over Europe) on day t + lag, ERA5. Lag > 0: the SST leads; lag < "
        "0: precipitation leads. Base days t: June–August; pairs within the same year's "
        "April–October, pooled over the years. Anomalies against the 1991–2020 calendar-day "
        f"climatology ({SMOOTH_DAYS}-day running mean), each summer's April–October mean removed, so "
        "only variations within a season enter (no interannual signal, no trend). Shading: 5–95% "
        f"range of {N_BOOT} bootstrap resamples of whole years, 1940–2026. Autocorrelation e-folding "
        f"time within the season: SST contrast {check['tau_s']} days, precipitation difference "
        f"{check['tau_p']} day{'s' if check['tau_p'] != 1 else ''}; a persistent SST stretches any "
        "relation over many lags, so the asymmetry between the two sides, not the width, tells who "
        "leads. Removing each season's mean shifts the correlation at long lags slightly towards the "
        "opposite sign of the main extremum (a few hundredths), so small values of that sign far "
        "from it are not a clear response.")
    text = textwrap.fill(caption, fig22.CAPTION_WIDTH)
    caption_in = fig22.CAPTION_HEAD_IN + fig22.LINE_IN * (text.count("\n") + 1)
    panel_in, top_in, bottom_in = 2.6, 0.15, 0.55
    height = top_in + panel_in + bottom_in + caption_in
    fig, ax = plt.subplots(figsize=(fig18.FIG_SIZE[0] * 0.75, height))
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.12, right=0.97, top=1 - top_in / height,
                        bottom=(caption_in + bottom_in) / height)
    lo, hi = band
    ax.fill_between(LAGS, lo, hi, color=fig18.OBS, alpha=0.13, lw=0, zorder=1)
    styles = {"ERA5 1940–2026": dict(color=fig18.OBS, lw=1.4),
              "ERA5 1990–2026": dict(color=vz.INK_MUTED, lw=1.1)}
    for label, r in curves.items():
        ax.plot(LAGS, r, label=label, zorder=3, **styles[label])
    ax.axhline(0, color=vz.INK_SOFT, lw=0.6, zorder=0.5)
    ax.axvline(0, color=vz.INK_SOFT, lw=0.6, ls=":", zorder=0.5)
    ax.set_xlim(LAGS[0], LAGS[-1])
    ax.set_xticks(np.arange(LAGS[0], LAGS[-1] + 1, 10))
    ax.set_xlabel("Lag (days)", fontsize=fs)
    ax.set_ylabel("Correlation r", fontsize=fs)
    ax.tick_params(labelsize=fs - 0.5)
    ax.text(0.0, -0.105, "← precipitation leads", transform=ax.transAxes, ha="left", va="top",
            fontsize=fs - 0.5, color=vz.INK_SOFT)
    ax.text(1.0, -0.105, "SST leads →", transform=ax.transAxes, ha="right", va="top",
            fontsize=fs - 0.5, color=vz.INK_SOFT)
    ax.legend(loc="upper left", frameon=False, fontsize=fs)
    fig18.style_axes([ax])
    head = f"Daily lead–lag correlation of {p2.DIPOLE_LABEL} SST and {PR_SHORT}"
    fig.text(0.012, (caption_in - 0.04) / height, head, ha="left", va="top", fontsize=fs,
             fontweight="bold", color=vz.INK)
    fig.text(0.012, (caption_in - fig22.CAPTION_HEAD_IN) / height, text, ha="left", va="top",
             fontsize=fs, color=vz.INK, linespacing=1.45)
    fig.savefig(OUT, dpi=300, facecolor="white")
    fig.savefig(OUT.with_suffix(".pdf"), facecolor="white")
    print(f"wrote {OUT}")


def consistency(df):
    """JJA means of the daily indices against the seasonal products."""
    jja = df[df.index.month.isin(BASE_MONTHS)]
    bd = jja.bd.groupby(jja.index.year).mean()
    bd = bd - bd.loc[p2.CLIM_PERIOD[0]:p2.CLIM_PERIOD[1]].mean()
    with xr.open_dataset(p2.dipole_file()) as ds:
        ref = ds["ERA5"].load().to_series()
    both = pd.concat([bd, ref], axis=1, join="inner").dropna()
    print(f"JJA mean of daily bd vs box_difference.nc: r = {both.corr().iloc[0, 1]:.4f}, "
          f"max |diff| = {(both.iloc[:, 0] - both.iloc[:, 1]).abs().max():.3f} degC")
    with xr.open_dataset(p2.PROJECT_ROOT / "data" / "precip" / "era5_jja_pr_1deg.nc") as ds:
        field = ds.pr.load()
    for v, lon in PR_SEASONAL_BOXES.items():
        pr = jja[v].groupby(jja.index.year).mean()
        box = field.sel(lat=slice(40, 60), lon=slice(*lon))
        w = np.cos(np.deg2rad(box.lat)) * xr.ones_like(box.lon)
        seasonal = ((box * w).sum(("lat", "lon")) / w.sum()).to_series()
        d = (pr - seasonal.reindex(pr.index)).abs().max()
        print(f"JJA mean of daily {v} vs era5_jja_pr_1deg.nc box mean: max |diff| = {d:.4f} mm/day")


def main():
    with xr.open_dataset(IN) as ds:
        df = ds.to_dataframe()
    df.index = pd.DatetimeIndex(df.index)
    n = df.groupby(df.index.year).size()
    print(f"{len(n)} years {n.index.min()}-{n.index.max()}, days per year {n.min()}-{n.max()}")
    consistency(df)
    s, p = anomalies(df.bd), anomalies(df.pr_w - df.pr_e)
    rng = np.random.default_rng(2026)
    curves, band = {}, None
    for label, (a, b) in PERIODS.items():
        keep = (s.index.year >= a) & (s.index.year <= b)
        years, sums = year_sums(s[keep], p[keep], LAGS)
        curves[label] = p2.corr_from_sums(sums.sum(0))
        if band is None:
            bs = bootstrap(sums, rng)
            band = np.nanpercentile(bs, [5, 95], axis=0)
        r = curves[label]
        k = int(np.nanargmax(np.abs(r)))
        print(f"{label}: " + "  ".join(f"r({l:+d}) {r[LAGS == l][0]:+.3f}" for l in REPORT_LAGS)
              + f"   extremum r({LAGS[k]:+d}) {r[k]:+.3f}")
    lo, hi = band
    print("5-95% band 1940-2026: " + "  ".join(
        f"{l:+d}: [{lo[LAGS == l][0]:+.3f}, {hi[LAGS == l][0]:+.3f}]" for l in REPORT_LAGS))
    check = dict(tau_s=efold(s), tau_p=efold(p))
    print(f"e-folding: SST contrast {check['tau_s']} d, precipitation difference {check['tau_p']} d")
    for v in PR_SEASONAL_BOXES:
        _, sums = year_sums(s, anomalies(df[v]), LAGS)
        r = p2.corr_from_sums(sums.sum(0))
        k = int(np.nanargmax(np.abs(r)))
        print(f"  {v} alone, 1940-2026: "
              + "  ".join(f"r({l:+d}) {r[LAGS == l][0]:+.3f}" for l in REPORT_LAGS)
              + f"   extremum r({LAGS[k]:+d}) {r[k]:+.3f}")
    figure(curves, band, check)


if __name__ == "__main__":
    main()
