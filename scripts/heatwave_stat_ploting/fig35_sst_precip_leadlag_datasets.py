"""
Figure 35 -- the daily lead-lag correlation of fig 34 in every dataset with
daily SST and precipitation: ERA5, MPI-GE (1940-2026 and 2061-2100), the
ICON-EPOC run and its control, ICON-EERIE r1-r3 and its control, and the ICON
Sapphire control. MPI-ESM1.2-ER is missing: its ocean has monthly output only.

  S(t)  daily MED - NAL SST box difference over the sea cells of the common
        1 deg ocean mask (as data/sst_pattern_corr/box_difference.nc, but daily)
  P(t)  daily precipitation index (argument; default pr_we):
        pr_we  pr_w - pr_e, the box difference west - east (default; the sign
               of fig 34's W - E scatter plots, fig34_precip_boxdiff_*)
        pr_w   30W-0, 40-60N (the North-East Atlantic)
        pr_e   0-30E, 40-60N (Europe)
        pr_ew  pr_e - pr_w
        box means over land and sea
  data/precip/<stem>_daily_sst_precip_indices.nc (pre_process/17_era5_daily_indices.sh,
  18_model_daily_indices.sh)

As fig 34, for every record (dataset member): anomalies against the smoothed
calendar-day climatology of 1991-2020 (of 2061-2100 for MPI-GE's late
period), each April-October mean removed; r(lag) = corr(S(t), P(t + lag)) over
the JJA days t, pairs within the same April-October, pooled over the summers
and members. lag > 0: SST leads.

Shading: MPI-GE, the 5-95% range of the 50 single-member curves (the spread of
one record as long as ERA5's); every other dataset, the 5-95% range of a
bootstrap over whole summers (member-summers for EERIE r1-r3). Thin black: ERA5
1940-2026 for reference.

Prints, per dataset, r at a few lags, the extremum, the e-folding times of the
two autocorrelations, and the JJA means of the daily indices against the
seasonal products.

Usage: fig35_sst_precip_leadlag_datasets.py [pr_we|pr_w|pr_e|pr_ew]
Output: figures/pattern_2026/fig35_sst_precip_leadlag_<var>.{png,pdf}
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
import src.heatwave as hw
import src.pattern_2026 as p2
import src.viz2026 as vz

PR_DIR = p2.PROJECT_ROOT / "data" / "precip"
LAGS = fig34.LAGS
REPORT_LAGS = fig34.REPORT_LAGS
LATE = (2061, 2100)
#: the precipitation index: (short name, detail, seasonal box longitudes of its parts)
PR_INDEX = {
    "pr_we": ("west − east precipitation difference", "30°W–0° minus 0°–30°E, 40–60°N"),
    "pr_w": ("precipitation over the North-East Atlantic", "30°W–0°, 40–60°N"),
    "pr_e": ("precipitation over Europe", "0°–30°E, 40–60°N"),
    "pr_ew": ("east − west precipitation difference", "0°–30°E minus 30°W–0°, 40–60°N"),
}
PR_SEASONAL_BOXES = {"pr_w": (-30, 0), "pr_e": (0, 30)}


class Panel:
    def __init__(self, key, stem, title, period=None, ref=p2.CLIM_PERIOD, pr_stem=None):
        self.key, self.stem, self.title = key, stem, title
        self.period, self.ref = period, ref
        #: the seasonal precipitation product to check against (None: there is none)
        self.pr_stem = pr_stem


PANELS = [
    Panel("ERA5", "era5", "ERA5", (1940, p2.REF_YEAR), pr_stem="era5"),
    Panel("MPI-GE", "mpige", "MPI-GE", (1940, p2.REF_YEAR), pr_stem="mpige"),
    Panel("MPI-GE", "mpige", "MPI-GE, SSP2-4.5", LATE, ref=LATE, pr_stem="mpige"),
    Panel("ICON-EPOC-hist", "epoc2_020", "ICON-EPOC", pr_stem="epoc2_020"),
    Panel("ICON-EPOC-ctrl", "epoc2_010", "ICON-EPOC control", pr_stem="epoc2_010"),
    Panel("EERIE", "eerie_hist_ssp245", "ICON-EERIE r1–r3", pr_stem="eerie_hist_ssp245"),
    Panel("EERIE-ctrl", "eerie_control", "ICON-EERIE control"),
    Panel("ICON-sap-ctrl", "sap0006", "ICON Sapphire control"),
]
ERA5_SHORT = (1990, p2.REF_YEAR)


def load(stem: str) -> xr.Dataset:
    with xr.open_dataset(PR_DIR / f"{stem}_daily_sst_precip_indices.nc") as ds:
        ds = ds.load()
    ds["pr_we"] = (ds.pr_w - ds.pr_e).assign_attrs(
        units="mm/day", long_name="precipitation difference west - east")
    return ds.expand_dims(member=[1]) if "member" not in ds.dims else ds


def anomalies(x: pd.Series, ref) -> pd.Series:
    """fig34.anomalies with the climatology of `ref` (years) instead of 1991-2020."""
    doy = hw.noleap_doy(x.index)
    in_ref = x.index.year.isin(range(ref[0], ref[1] + 1))
    clim = hw.daily_climatology(x.values[:, None], doy, in_ref)[:, 0]
    clim = pd.Series(clim).rolling(fig34.SMOOTH_DAYS, center=True,
                                   min_periods=fig34.SMOOTH_DAYS // 2 + 1).mean().values
    a = pd.Series(x.values - clim[doy], index=x.index)
    return a - a.groupby(a.index.year).transform("mean")


def records(ds: xr.Dataset, var: str, period, ref):
    """(member, S anomaly, P anomaly) of every member over `period` (None: all its days)."""
    out = []
    for m in ds.member.values:
        df = ds.sel(member=m)[["bd", var]].to_dataframe()[["bd", var]].dropna()
        df.index = pd.DatetimeIndex(df.index)
        if period is not None:
            df = df[(df.index.year >= period[0]) & (df.index.year <= period[1])]
        if df.empty:
            continue
        out.append((int(m), anomalies(df.bd, ref), anomalies(df[var], ref)))
    return out


def stats(recs, rng, member_band: bool) -> dict:
    """Pooled r(lag), its 5-95% band, the e-folding times and the sample size."""
    sums, per_member = [], []
    for _, s, p in recs:
        _, su = fig34.year_sums(s, p, LAGS)
        sums.append(su)
        per_member.append(p2.corr_from_sums(su.sum(0)))
    units = np.concatenate(sums)
    r = p2.corr_from_sums(units.sum(0))
    if member_band:
        band = np.nanpercentile(np.stack(per_member), [5, 95], axis=0)
    else:
        band = np.nanpercentile(fig34.bootstrap(units, rng), [5, 95], axis=0)
    lags0 = np.arange(0, 61)
    tau = {}
    for i, name in ((1, "s"), (2, "p")):
        acs = np.concatenate([fig34.year_sums(rec[i], rec[i], lags0)[1] for rec in recs])
        ac = p2.corr_from_sums(acs.sum(0))
        below = np.flatnonzero(ac < np.exp(-1))
        tau[name] = int(lags0[below[0]]) if len(below) else int(lags0[-1])
    k = int(np.nanargmax(np.abs(r)))
    return dict(r=r, band=band, tau=tau, n=len(units), members=len(recs),
                peak=(int(LAGS[k]), float(r[k])),
                years=(min(s.index.year.min() for _, s, _ in recs),
                       max(s.index.year.max() for _, s, _ in recs)))


def consistency(panel: Panel, ds: xr.Dataset):
    """JJA means of the daily indices against box_difference.nc and the seasonal precipitation."""
    jja = ds.where(ds.time.dt.month.isin(fig34.BASE_MONTHS), drop=True)
    jja = jja.groupby("time.year").mean()
    with xr.open_dataset(p2.dipole_file()) as f:
        ref = f[panel.key].load()
    mdim = p2.member_dim(ref)
    ref = ref.rename({mdim: "member"}) if mdim else ref.expand_dims(member=[1])
    rs, ds_ = [], []
    for m in jja.member.values:
        a = jja.bd.sel(member=m).to_series().dropna()
        b = ref.sel(member=m).to_series().dropna()
        both = pd.concat([a, b], axis=1, join="inner")
        both = both - both.mean()
        rs.append(both.corr().iloc[0, 1])
        ds_.append((both.iloc[:, 0] - both.iloc[:, 1]).abs().max())
    line = (f"  bd vs box_difference.nc: r >= {min(rs):.4f}, max |diff| {max(ds_):.3f} degC "
            f"({len(rs)} member(s), mean over common summers removed)")
    if panel.pr_stem:
        with xr.open_dataset(PR_DIR / f"{panel.pr_stem}_jja_pr_1deg.nc") as f:
            field = f.pr.load()
        if "member" not in field.dims:
            field = field.expand_dims(member=[1])
        for v, lon in PR_SEASONAL_BOXES.items():
            box = field.sel(lat=slice(40, 60), lon=slice(*lon))
            w = np.cos(np.deg2rad(box.lat)) * xr.ones_like(box.lon)
            seasonal = (box * w).sum(("lat", "lon")) / w.sum()
            d = (jja[v] - seasonal).sel(member=jja.member.values)
            line += f"; {v} vs {panel.pr_stem}_jja_pr_1deg.nc max |diff| {float(np.abs(d).max()):.3f} mm/day"
    print(line)


def signed(x, fmt):
    """`x` formatted with a typographic minus."""
    return format(x, fmt).replace("-", "−")


def tag(st) -> str:
    lag, r = st["peak"]
    n = (f"{st['n']} summers" if st["members"] == 1
         else f"{st['members']} members, {st['n']} member-summers")
    return (f"extremum r({signed(lag, '+d')}) = {signed(r, '+.2f')}\n"
            f"e-folding: SST {st['tau']['s']} d, precip. {st['tau']['p']} d\n{n}")


def figure(results, var, out):
    vz.use_style()
    fs = fig18.FS
    short, detail = PR_INDEX[var]
    era5 = results[0]["main"]
    lo = min(np.nanmin(res["main"]["band"][0]) for res in results)
    hi = max(np.nanmax(res["main"]["band"][1]) for res in results)
    pad = 0.08 * (hi - lo)
    ylim = (lo - pad, hi + 4.2 * pad)

    caption = (
        f"Pearson correlation between the daily SST contrast {p2.DIPOLE_LABEL} on day t (box "
        f"difference of {p2.DIPOLE_BOXES['med']['detail']} minus {p2.DIPOLE_BOXES['nal']['detail']} "
        f"on the common 1° ocean mask, as the seasonal index) and the daily {short} ({detail}, box "
        "means over land and sea) on day t + lag; lag > 0: the SST leads, lag < 0: precipitation "
        "leads. Base days t: June–August; pairs within the same April–October, pooled over the "
        "summers and members. Anomalies against each record's calendar-day climatology of "
        f"1991–2020 ({LATE[0]}–{LATE[1]} in c; {fig34.SMOOTH_DAYS}-day running mean), each "
        "April–October mean removed, so only variations within a season enter. Shading: (b, c) "
        "5–95% range of the 50 single-member curves, i.e. the spread of one record of the "
        "period's length; elsewhere 5–95% of 1000 bootstrap resamples of whole summers "
        "(member-summers in f). Thin black: ERA5 1940–2026, from (a). Records: ICON-EPOC "
        "(hist + SSP5-8.5) 1990–2026, its control 1990–2024; ICON-EERIE (hist + SSP2-4.5) r1 1950–2050, r2 and r3 1975–2030, its "
        "control 1950–2050; ICON Sapphire control (constant 1950 forcing) 1961–2049. "
        "MPI-ESM1.2-ER has no daily ocean output. e-folding: the lag at which the within-season "
        "autocorrelation falls below 1/e; a persistent SST stretches any relation over many lags, "
        "so the asymmetry about lag 0, not the width, tells who leads. Removing each season's "
        "mean biases the correlation at long lags slightly negative (a few hundredths).")
    text = textwrap.fill(caption, fig22.CAPTION_WIDTH)
    caption_in = fig22.CAPTION_HEAD_IN + fig22.LINE_IN * (text.count("\n") + 1)
    ncol, nrow = 2, int(np.ceil(len(results) / 2))
    panel_in, gap_in, top_in, bottom_in = 1.5, 0.42, 0.12, 0.62
    height = top_in + nrow * panel_in + (nrow - 1) * gap_in + bottom_in + caption_in
    fig, axes = plt.subplots(nrow, ncol, figsize=(fig18.FIG_SIZE[0], height), sharex=True,
                             sharey=True)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.075, right=0.985, top=1 - top_in / height,
                        bottom=(caption_in + bottom_in) / height, hspace=gap_in / panel_in,
                        wspace=0.06)
    axes = axes.ravel()
    for i, (ax, res) in enumerate(zip(axes, results)):
        panel, st = res["panel"], res["main"]
        colour = vz.COLORS[panel.key]
        ax.fill_between(LAGS, *st["band"], color=colour, alpha=0.16, lw=0, zorder=1)
        ax.axhline(0, color=vz.INK_SOFT, lw=0.5, zorder=0.5)
        ax.axvline(0, color=vz.INK_SOFT, lw=0.5, ls=":", zorder=0.5)
        if panel.key == "ERA5":
            ax.plot(LAGS, st["r"], color=colour, lw=1.4, zorder=3,
                    label=f"{st['years'][0]}–{st['years'][1]}")
            ax.plot(LAGS, res["short"]["r"], color=vz.INK_MUTED, lw=1.0, zorder=2.5,
                    label=f"{ERA5_SHORT[0]}–{ERA5_SHORT[1]}")
            ax.legend(loc="upper left", frameon=False, fontsize=fs - 1, handlelength=1.6)
        else:
            ax.plot(LAGS, era5["r"], color=vz.INK, lw=0.7, zorder=2, label="ERA5 1940–2026")
            if panel.period == LATE:
                ax.plot(LAGS, results[1]["main"]["r"], color=colour, lw=0.9, ls=(0, (3, 1.5)),
                        zorder=2.5, label="MPI-GE 1940–2026")
                ax.legend(loc="upper left", frameon=False, fontsize=fs - 1, handlelength=1.6)
            ax.plot(LAGS, st["r"], color=colour, lw=1.4, zorder=3)
        ax.text(0.985, 0.955, tag(st), transform=ax.transAxes, ha="right", va="top",
                fontsize=fs - 1.2, color=vz.INK, linespacing=1.3, zorder=5,
                bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=1))
        span = f"{st['years'][0]}–{st['years'][1]}"
        ax.set_title(f"({'abcdefgh'[i]}) {panel.title}, {span}", loc="left", fontsize=fs + 0.5,
                     color=vz.INK, pad=3)
        ax.set_xlim(LAGS[0], LAGS[-1])
        ax.set_ylim(*ylim)
        ax.set_xticks(np.arange(LAGS[0], LAGS[-1] + 1, 10))
        ax.tick_params(labelsize=fs - 0.5)
        if i % ncol == 0:
            ax.set_ylabel("Correlation r", fontsize=fs)
    for ax in axes[len(results):]:
        ax.set_visible(False)
    for ax in axes[(nrow - 1) * ncol:]:
        ax.set_xlabel("Lag (days)", fontsize=fs)
        ax.text(0.0, -0.3, "← precipitation leads", transform=ax.transAxes, ha="left", va="top",
                fontsize=fs - 0.8, color=vz.INK_SOFT)
        ax.text(1.0, -0.3, "SST leads →", transform=ax.transAxes, ha="right", va="top",
                fontsize=fs - 0.8, color=vz.INK_SOFT)
    fig18.style_axes(axes)
    head = (f"Daily lead–lag correlation of the SST contrast {p2.DIPOLE_LABEL} and the {short} "
            "in observations and models")
    fig.text(0.012, (caption_in - 0.04) / height, head, ha="left", va="top", fontsize=fs,
             fontweight="bold", color=vz.INK)
    fig.text(0.012, (caption_in - fig22.CAPTION_HEAD_IN) / height, text, ha="left", va="top",
             fontsize=fs, color=vz.INK, linespacing=1.45)
    fig.savefig(out, dpi=300, facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), facecolor="white")
    print(f"wrote {out}")


def main(var):
    if var not in PR_INDEX:
        raise SystemExit(f"unknown precipitation index {var}; one of {list(PR_INDEX)}")
    rng = np.random.default_rng(2026)
    results, cache = [], {}
    for panel in PANELS:
        if panel.stem not in cache:
            cache[panel.stem] = load(panel.stem)
            if panel.key != "ERA5":   # fig 34 prints the ERA5 checks
                print(f"{panel.stem}:")
                consistency(panel, cache[panel.stem])
        ds = cache[panel.stem]
        recs = records(ds, var, panel.period, panel.ref)
        res = dict(panel=panel, main=stats(recs, rng, member_band=len(recs) >= vz.BAND_MIN_MEMBERS))
        if panel.key == "ERA5":
            res["short"] = stats(records(ds, var, ERA5_SHORT, panel.ref), rng, False)
        st = res["main"]
        r = st["r"]
        print(f"{panel.title} {st['years'][0]}-{st['years'][1]} ({st['members']} member(s), "
              f"{st['n']} summers): "
              + "  ".join(f"r({l:+d}) {r[LAGS == l][0]:+.3f}" for l in REPORT_LAGS)
              + f"   extremum r({st['peak'][0]:+d}) {st['peak'][1]:+.3f}"
              + f"   e-folding SST {st['tau']['s']} d, P {st['tau']['p']} d")
        results.append(res)
    figure(results, var, p2.FIG_DIR / f"fig35_sst_precip_leadlag_{var}.png")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "pr_we")
