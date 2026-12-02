"""
Figure 44 -- composites on the onset of the regional heatwaves, lag -10 .. +10
days: (a) SST over NAL (p2.DIPOLE_BOXES["nal"], 35-55N, 50-20W) and Z300 over
EUR (p2.Z300_BOXES["eur"], 35-55N, 10W-20E), the boxes of fig 25 (twin y axes);
(b) surface latent + sensible heat flux over the heat flux box (p2.HF_BOX,
35-55N, 50-20W) and (c) precipitation over the precipitation box (p2.PR_BOX,
35-55N, 30W-0); the boxes are marked in fig 42.

Heatwave events: runs of consecutive days on which at least hw.BOX_FRACTION
(20%) of the land of hw.MEAN_BOX (35-60N, 10W-30E) is inside a grid-point
heatwave (data/heatwave_boxmean/era5_heatwave_boxmean.nc, `frac`; the days of
figs 36-39). Runs are found over the whole 1 May - 30 Sep record and kept when
their first day -- the onset, lag 0 -- falls in June-August, so a heatwave that
started in May does not get a false onset on 1 June. A run of one day counts;
short gaps are not bridged (2026 has four events: 18 Jun, 5 Jul, 29 Jul, 9 Aug).
Windows of neighbouring events overlap, so a composite also holds the other
events of the same summer.

Series: daily anomalies (data/daily_anomaly/, against the smoothed 1991-2020
calendar-day climatology), cos(lat)-weighted box means (SST over the sea cells
only), each minus the June-August mean of the daily anomalies of its own summer
(as figs 40 and 43), unfiltered: SST (NAL), Z300 (EUR), precipitation and SSHF +
SLHF (PR_BOX; ECMWF sign: positive downward = ocean gain). Wording: "latent +
sensible", never "turbulent". SST before September 2007 is monthly HadISST2
interpolated to days, so its composite is smooth across onset for most events.

Composite: mean over the events of the series at onset + lag; shading: 5-95%
range of a bootstrap over events. `events` (default): the onsets of 1947, 2003
and 2026 (fig 36 EVENTS), each event also drawn thin in its summer's colour;
`all`: every onset 1940-2026. In (a) only the means and their bands are drawn.
`znal` (check, 2026-12-01): (a) also shows Z300 over NAL (Z_NAL) on the Z300
axis, output suffix `_znal`; without it the figures are unchanged, so dropping
the check is just not passing `znal` (and deleting the `_znal` files).

Output: figures/regression_composite/fig44_era5_hw_onset_composite_{events,all}.png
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
fig36 = importlib.import_module("fig36_era5_jja_vs_hwday_composite")
fig37 = importlib.import_module("fig37_era5_hwday_timeline")
fig41 = importlib.import_module("fig41_era5_pr_thf_leadlag")
import src.heatwave as hw
import src.pattern_2026 as p2
import src.viz2026 as vz

LAGS = np.arange(-10, 11)
N_BOOT = 1000
#: (key, panel title, unit)
#: (key, panel title, unit, box)
VARS = [("thf", "latent + sensible heat flux", "W m⁻²", p2.HF_BOX),
        ("pr", "precipitation", "mm day⁻¹", p2.PR_BOX)]
YEAR_COLORS = {1947: "#2a78d6", 2003: "#1baf7a", 2026: "#eb6834"}
#: panel (a): (key, box, label, unit, colour); SST on the left axis, Z300 on the right
CIRC = [("sst", p2.DIPOLE_BOXES["nal"], "SST, NAL", "°C", "#2a78d6"),
        ("z300", p2.Z300_BOXES["eur"], "Z300, EUR", "gpm", "#eb6834")]
#: `znal` check: Z300 over NAL on the Z300 axis of (a) -- (key, variable, box, label, colour)
Z_NAL = ("z300_nal", "z300", p2.Z300_BOXES["nal"], "Z300, NAL", "#4a3aa7")


def onsets(fraction=hw.BOX_FRACTION, years=None) -> pd.DatetimeIndex:
    """First days of the runs of frac >= fraction over May-Sep, kept if in JJA."""
    with xr.open_dataset(fig36.HW_FILE) as ds:
        f = ds.frac.to_series()
    return onsets_from(f, fraction, years)


def onsets_from(f: pd.Series, fraction=hw.BOX_FRACTION, years=None) -> pd.DatetimeIndex:
    """Onsets in a daily box-fraction series `f` (May-Sep of each year; also the
    model members of fig 46)."""
    t = hw.onsets(f, fraction, fig36.JJA)                       # src/heatwave.py
    return t[t.year.isin(list(years))] if years else t


def box_mean(var, box) -> pd.Series:
    """cos(lat)-weighted mean of the daily anomaly of `var` over `box`, NaN (land) cells skipped."""
    with xr.open_dataset(fig36.daily_file(var)) as ds:
        x = ds[var].sel(lat=slice(*box["lat"]), lon=slice(*box["lon"])).load()
    return p2.area_mean(x).to_series()


def series() -> pd.DataFrame:
    """Box-mean daily anomaly minus each summer's JJA mean, May-Sep of every year: SST (NAL),
    Z300 (EUR), thf (HF_BOX) and pr (PR_BOX)."""
    raw = {var: box_mean(var, box) for var, box, *_ in CIRC}
    raw[Z_NAL[0]] = box_mean(Z_NAL[1], Z_NAL[2])
    raw.update({var: box_mean(var, box) for var, _, _, box in VARS})
    out = {}
    for var, x in raw.items():
        jja = x[x.index.month.isin(fig36.JJA)].groupby(lambda t: t.year).mean()
        out[var] = x - jja.reindex(x.index.year).values
    return pd.DataFrame(out)


def windows(df: pd.DataFrame, on: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    """{var: (events, lags)} values at onset + lag; NaN where the day is outside the record."""
    out = {}
    for var in df.columns:
        rows = [df[var].reindex(t + pd.to_timedelta(LAGS, "D")).values for t in on]
        out[var] = np.array(rows)
    return out


def bootstrap(w: np.ndarray, rng) -> np.ndarray:
    n = len(w)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    return np.nanpercentile(np.nanmean(w[idx], axis=1), [5, 95], axis=0)


def circulation_panel(ax, win, rng, fs, znal=False, letter="a", zlabel="Z300"):
    """(a): SST (NAL, left axis) and Z300 (EUR, right axis) composites with their bands;
    with `znal` also Z300 over NAL on the right axis. `zlabel` names the height (Z250
    for MPI-GE in fig 46); zlabel None: no height curves (models without them)."""
    twin = ax.twinx()
    curves = [(ax, var, label, color) for (var, _, label, _, color) in CIRC[:1]]
    if zlabel:
        curves += [(twin, CIRC[1][0], CIRC[1][2].replace("Z300", zlabel), CIRC[1][4])]
        if znal:
            curves.append((twin, Z_NAL[0], Z_NAL[3].replace("Z300", zlabel), Z_NAL[4]))
    lim = {}
    for a, var, label, color in curves:
        w = win[var]
        lo, hi = bootstrap(w, rng)
        a.fill_between(LAGS, lo, hi, color=color, alpha=0.15, lw=0, zorder=1)
        a.plot(LAGS, np.nanmean(w, axis=0), color=color, lw=1.6, marker="o", ms=2.2, zorder=3,
               label=label)
        # zero in the middle of both axes, so the two zero lines coincide
        lim[a] = max(lim.get(a, 0), abs(lo.min()), abs(hi.max()))
    for a, m in lim.items():
        a.set_ylim(-1.08 * m, 1.08 * m)
    ax.set_ylabel(f"{CIRC[0][2]} ({CIRC[0][3]})", fontsize=fs, color=CIRC[0][4])
    if not zlabel:
        twin.set_visible(False)
    elif znal:
        twin.set_ylabel(f"{zlabel} (gpm)", fontsize=fs, color=vz.INK_SOFT)
        # labels in the colour of their curve, no line samples
        handles = [plt.Line2D([], [], color="none") for _ in curves]
        leg = ax.legend(handles, [lab for _, _, lab, _ in curves], loc="lower left",
                        frameon=False, fontsize=fs - 1.5, handlelength=0, handletextpad=0)
        for t, (*_, c) in zip(leg.get_texts(), curves):
            t.set_color(c)
    else:
        twin.set_ylabel(f"{CIRC[1][2].replace('Z300', zlabel)} ({CIRC[1][3]})", fontsize=fs,
                        color=CIRC[1][4])
    ax.axhline(0, color=vz.INK_SOFT, lw=0.6, zorder=0.5)
    ax.axvline(0, color=fig37.HW_RED, lw=0.9, ls="--", zorder=0.5)
    ax.set_xlim(LAGS[0], LAGS[-1])
    ax.set_xticks(np.arange(LAGS[0], LAGS[-1] + 1, 4))
    ax.set_xlabel("Days from heatwave onset", fontsize=fs)
    title = ("SST over NAL" if not zlabel else
             f"SST NAL; {zlabel} EUR, NAL" if znal else f"SST over NAL, {zlabel} over EUR")
    ax.set_title(f"({letter}) " + title,
                 loc="left",
                 fontsize=fs + 0.5, color=vz.INK, pad=3)
    return twin


def draw_lines(axes, win, on, all_years, znal=False, letters="abc", zlabel="Z300"):
    """The three line panels into `axes` (bootstrap seeded here, so the bands do not depend on
    the caller); shared with fig 45."""
    fs = fig18.FS
    rng = np.random.default_rng(0)
    twin = circulation_panel(axes[0], win, rng, fs, znal, letters[0], zlabel)
    for i, (ax, (var, title, unit, _)) in enumerate(zip(axes[1:], VARS), start=1):
        w = win[var]
        if not all_years:
            for t, row in zip(on, w):
                ax.plot(LAGS, row, color=YEAR_COLORS.get(t.year, vz.CONTEXT), lw=0.6, alpha=0.7,
                        zorder=2)
        lo, hi = bootstrap(w, rng)
        ax.fill_between(LAGS, lo, hi, color=fig18.OBS, alpha=0.13, lw=0, zorder=1)
        ax.plot(LAGS, np.nanmean(w, axis=0), color=fig18.OBS, lw=1.6, marker="o", ms=2.2, zorder=3)
        ax.axhline(0, color=vz.INK_SOFT, lw=0.6, zorder=0.5)
        ax.axvline(0, color=fig37.HW_RED, lw=0.9, ls="--", zorder=0.5)
        ax.set_xlim(LAGS[0], LAGS[-1])
        ax.set_xticks(np.arange(LAGS[0], LAGS[-1] + 1, 4))
        ax.set_xlabel("Days from heatwave onset", fontsize=fs)
        # heat flux: name the direction (ECMWF sign, positive downward = into the ocean; the
        # box is all sea); the rotated label reads bottom to top
        ax.set_ylabel(f"ocean loss  ←  {unit}  →  ocean gain" if var == "thf" else unit,
                      fontsize=fs)
        ax.tick_params(labelsize=fs - 0.5)
        ax.set_title(f"({letters[i]}) {title}", loc="left", fontsize=fs + 0.5, color=vz.INK, pad=3)
    if not all_years:
        handles = [plt.Line2D([], [], color=c, lw=1) for c in YEAR_COLORS.values()]
        handles.append(plt.Line2D([], [], color=fig18.OBS, lw=1.6))
        axes[1].legend(handles, [str(y) for y in YEAR_COLORS] + ["mean"], loc="upper right",
                       frameon=False, fontsize=fs - 1.5, ncol=2)
    fig18.style_axes(list(axes) + [twin])
    twin.spines["right"].set_visible(True)                    # Z300 axis
    twin.spines["right"].set_linewidth(0.6)
    twin.spines["right"].set_color(vz.INK if znal else CIRC[1][4])
    twin.spines["left"].set_visible(False)
    axes[0].spines["left"].set_color(CIRC[0][4])
    twin.tick_params(axis="y", colors=vz.INK if znal else CIRC[1][4], labelsize=fs - 0.5)
    axes[0].tick_params(axis="y", colors=CIRC[0][4], labelsize=fs - 0.5)


def figure(win, on, all_years, out, znal=False):
    vz.use_style()
    fs = fig18.FS
    years = sorted(set(on.year))
    if all_years:
        which = f"all {len(on)} heatwave onsets of June–August 1940–2026 ({len(years)} summers)"
    else:
        which = (f"the {len(on)} heatwave onsets of " + ", ".join(
            f"{y} ({', '.join(f'{t:%-d %b}' for t in on[on.year == y])})" for y in years))
    caption = (
        f"Composite of ERA5 daily anomalies on {which}, against days relative to the onset. Onset: the "
        f"first day of a run of consecutive days on which at least {hw.BOX_FRACTION:.0%} of the "
        f"land of {hw.MEAN_BOX_LABEL} is inside a heatwave (≥ 3 days above the calendar-day 90th "
        "percentile of Tmax anomaly, 1991–2020, per grid point), runs found over May–September and "
        "kept when they start in June–August. Anomalies against the smoothed 1991–2020 "
        "calendar-day climatology, each minus the June–August mean of the daily anomalies of its "
        "own summer, unfiltered; cos-latitude weighted box means. (a) SST over NAL "
        f"({CIRC[0][1]['detail']}, sea cells; left axis) and 300 hPa geopotential height over EUR "
        f"({CIRC[1][1]['detail']}; right axis), the boxes of Fig. 25"
        + (f"; check: also 300 hPa geopotential height over NAL ({Z_NAL[2]['detail']}; right "
           "axis)" if znal else "")
        + "; before September 2007 ERA5 "
        "SST is monthly HadISST2 interpolated to days. (b) Surface latent plus sensible heat flux "
        f"over the heat flux box {p2.HF_BOX['detail']}, ECMWF sign, "
        "positive downward: above zero an anomalous heat gain of the ocean (or less loss), below "
        f"zero an anomalous loss. (c) Precipitation (ERA5 forecast precipitation) over the precipitation "
        f"box {p2.PR_BOX['detail']}. The boxes are marked in Fig. 42. Thick line: mean over the events; shading: 5–95% range of {N_BOOT} bootstrap "
        "resamples of the events"
        + ("" if all_years else "; thin lines in (b, c): the single events, coloured by summer")
        + ". Windows of events of the same summer overlap.")
    text = textwrap.fill(caption, fig22.CAPTION_WIDTH)
    caption_in = fig22.CAPTION_HEAD_IN + fig22.LINE_IN * (text.count("\n") + 1)
    panel_in, top_in, bottom_in = 2.4, 0.3, 0.55
    height = top_in + panel_in + bottom_in + caption_in
    fig, axes = plt.subplots(1, 3, figsize=(fig18.FIG_SIZE[0], height))
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.07, right=0.97, top=1 - top_in / height, wspace=0.85,
                        bottom=(caption_in + bottom_in) / height)
    draw_lines(axes, win, on, all_years, znal)
    head = ("ERA5 SST, Z300, surface heat flux and precipitation around heatwave onset, "
            + ("1940–2026" if all_years else "1947, 2003, 2026"))
    fig.text(0.012, (caption_in - 0.04) / height, head, ha="left", va="top", fontsize=fs,
             fontweight="bold", color=vz.INK)
    fig.text(0.012, (caption_in - fig22.CAPTION_HEAD_IN) / height, text, ha="left", va="top",
             fontsize=fs, color=vz.INK, linespacing=1.45)
    fig36.OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), facecolor="white")
    print(f"wrote {out}")


def main(all_years=False, df=None, znal=False):
    on = onsets(years=None if all_years else fig36.EVENTS)
    df = series() if df is None else df
    win = windows(df, on)
    tag = "all" if all_years else "events"
    print(f"{tag}: {len(on)} onsets in {len(set(on.year))} summers")
    for var in win:
        m = np.nanmean(win[var], axis=0)
        print(f"   {var}: " + ", ".join(f"{l:+d}: {m[list(LAGS).index(l)]:+.2f}"
                                       for l in (-5, -2, 0, 2, 5, 10)))
    suffix = "_znal" if znal else ""
    figure(win, on, all_years, fig36.OUT_DIR / f"fig44_era5_hw_onset_composite_{tag}{suffix}.png",
           znal)
    return df


if __name__ == "__main__":
    args = sys.argv[1:]
    zn = "znal" in args
    if "both" in args:
        d = main(False, znal=zn)
        main(True, d, znal=zn)
    else:
        main("all" in args, znal=zn)
