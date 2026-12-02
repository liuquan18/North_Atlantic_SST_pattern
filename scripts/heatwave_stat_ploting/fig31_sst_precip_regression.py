"""
Figure 31 -- JJA SST and precipitation, the latter as a proxy for the latent
heat released in the column: linear regressions over boxes (bars, as fig 28's)
and the regression slope of precipitation on the MED - NAL SST contrast at
every grid point (maps).

Quantities per season (and member), all anomalies against 1991-2020 of the
same dataset and member:

  sst_nal, sst_med, bd  JJA SST box means over NAL (35-55N, 50-20W) and MED
        (30-45N, 0-30E) and their difference MED - NAL
        (data/sst_pattern_corr/box_difference.nc, the 1 deg ocean mask)
  pr_nal, pr_med  JJA precipitation (mm/day) over the same boxes, sea cells
        only: the cells of data/sst_pattern_corr/ocean_mask_1deg.nc that the
        SST box means use, so SST and precipitation are averaged over the
        identical cells (the MED box is about half land)
  pr_eur  JJA precipitation over the EUR box of the Z300 index (p2.Z300_BOXES,
        35-55N, 10W-20E), land and sea, as Z300 and SLP there
  precipitation from data/precip/<ds>_jja_pr_1deg.nc (pre_process/14_precip.sh)

Regressions (PAIRS, y on x): NAL precip on NAL SST and MED precip on MED SST
(local), NAL precip and EUR precip on MED - NAL (the contrast of figs 22-28).

Datasets as fig 28 (ERA5, MPI-GE 1990-2026 and 2061-2100, the ICON-EPOC
control, ICON-EPOC, MPI-ER r2, ICON-EERIE r1-r3 pooled; models over 1990-2026)
plus GPCP v2.3 precipitation on ERA5 SST, 1979-2025: ERA5 precipitation is a
forecast-model product, GPCP the observational check. MPI-ER enters with r2,
the only member with monthly ECHAM output over 1990-2026.

Two versions, as fig 28: as is, and detrended (fig28.detrend: MPI-GE minus its
50-member mean year by year, every other record and member, GPCP included,
minus its own linear trend over the seasons used). The maps detrend each grid
point the same way, so the area mean of a map slope over a box equals the
bar slope of that box (printed as a check).

Outputs (figures/pattern_2026/):
  fig31_sst_precip_regression_bars{,_detrended}   slope and r per dataset,
        both versions on the same axes; MPI-GE whisker the 5th-95th percentile
        of the single-member fits over the same years
  fig31_precip_on_sst_index_slope_map{,_detrended}  slope of precipitation on
        MED - NAL per grid point, one panel per bar; dots p < 0.05 (MPI-GE: at
        least 90% of the single-member slopes share the sign of the pooled one)
  fig31_precip_on_sst_index_corr_map{,_detrended}  as the slope maps for the
        correlation r (same fits, so the same dots)
  Both map sets carry Z300 as contours, regressed on (slope maps) or correlated
  with (r maps) the same index over the same seasons, detrended alike
  (data/sst_anomaly/<ds>_jja_z300_anom_1deg.nc; ICON-EERIE r1 and MPI-ER r2
  only, ICON-EPOC from 1991, GPCP with ERA5's Z300).
  fig31_precip_sst_climatology_map  mean JJA precipitation (shading) and SST
        (contours) over the seasons of each panel of the maps above; the SST is
        the 1991-2020 climatology (data/sst_anomaly/<ds>_jja_sst_clim_na025.nc,
        pre_process/16_sst_clim.sh) plus the mean anomaly over those seasons
        (ICON-EERIE r1 only, GPCP with ERA5's SST)
  data/precip/sst_precip_regression.csv  every statistic of the bars
"""
import importlib
import sys
import textwrap
from pathlib import Path

import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, "/work/mh0033/m300883/North_Atlantic_SST_pattern")
sys.path.insert(0, str(Path(__file__).resolve().parent))
fig18 = importlib.import_module("fig18_era5_return_period_mpige")
fig22 = importlib.import_module("fig22_era5_hwd_corr_mpige")
fig28 = importlib.import_module("fig28_hwd_sst_blocking_regression")
import src.pattern_2026 as p2
import src.viz2026 as vz

PR_DIR = p2.PROJECT_ROOT / "data" / "precip"
PR_STEM = dict(fig28.SLP_STEM, GPCP="gpcp")
KEYS = fig28.KEYS
NAMES = fig28.NAMES
PERIOD, LATE, LATE_LABEL = fig28.PERIOD, fig28.LATE, fig28.LATE_LABEL
UNIT = "mm day⁻¹ °C⁻¹"
NAL, MED, EUR = p2.DIPOLE_BOXES["nal"], p2.DIPOLE_BOXES["med"], p2.Z300_BOXES["eur"]
DL = p2.DIPOLE_LABEL
#: (x, y, panel title) of each regression, y on x
PAIRS = [("sst_nal", "pr_nal", "NAL precip on NAL SST"),
         ("sst_med", "pr_med", "MED precip on MED SST"),
         ("bd", "pr_nal", f"NAL precip on {DL} SST"),
         ("bd", "pr_eur", f"EUR precip on {DL} SST")]
COLS = ["sst_nal", "sst_med", "bd", "pr_nal", "pr_med", "pr_eur"]
TICK = dict(fig28.TICK, **{"ICON-EERIE r1–r3": "ICON-EERIE r1–r3"})
NCOL = 3
#: candidate contour intervals of the Z300 maps: slope (m per degC) and r
Z_STEPS = {"slope": (2, 4, 5, 10, 20, 25, 50), "r": (0.1, 0.2)}
#: at most this many contours of one sign
Z_MAX_LINES = 6


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
_PR_ABS, _PR = {}, {}


def precip_abs(key):
    """(member, year, lat, lon) absolute JJA precipitation (mm/day)."""
    if key not in _PR_ABS:
        with xr.open_dataset(PR_DIR / f"{PR_STEM[key]}_jja_pr_1deg.nc") as ds:
            pr = ds.pr.load()
        _PR_ABS[key] = pr.expand_dims(member=[1]) if "member" not in pr.dims else pr
    return _PR_ABS[key]


def precip(key):
    """(member, year, lat, lon) JJA precipitation anomaly (mm/day) against 1991-2020."""
    if key not in _PR:
        pr = precip_abs(key)
        _PR[key] = pr - pr.sel(year=slice(*p2.CLIM_PERIOD)).mean("year")
    return _PR[key]


def sea_mask(like):
    """The 1 deg ocean mask of the SST box means on the precipitation grid (False outside it)."""
    with xr.open_dataset(p2.RESULT_DIR / "ocean_mask_1deg.nc") as ds:
        m = ds.ocean_mask.load()
    m = m.reindex(lat=like.lat, lon=like.lon, method="nearest", tolerance=1e-3)
    return m.fillna(False).astype(bool)


def box_masks(like):
    """Boolean (lat, lon) masks of the precipitation box means."""
    sea = sea_mask(like)
    return {"pr_nal": sea & p2.in_box(like, NAL), "pr_med": sea & p2.in_box(like, MED),
            "pr_eur": p2.in_box(like, EUR)}


def sst_key(key):
    """The dataset whose SST pairs with `key`'s precipitation (GPCP: ERA5)."""
    return "ERA5" if key == "GPCP" else key


_Z300 = {}


def z300(key):
    """
    (member, year, lat, lon) JJA Z300 anomaly (m) against 1991-2020
    (data/sst_anomaly/<ds>_jja_z300_anom_1deg.nc, pre_process/09-10, 12); GPCP
    takes ERA5's. ICON-EERIE r1 and MPI-ER r2 only, ICON-EPOC from 1991.
    """
    key = sst_key(key)
    if key not in _Z300:
        with xr.open_dataset(p2.DATA_DIR / f"{PR_STEM[key]}_jja_z300_anom_1deg.nc") as ds:
            z = ds.z300.load()
        if "time" in z.dims:
            z = z.squeeze(drop=True)
            z = z.assign_coords(year=z.time.dt.year).swap_dims(time="year").drop_vars("time")
        _Z300[key] = z.expand_dims(member=[1]) if "member" not in z.dims else z
    return _Z300[key]


def season_weights(g, members):
    """(member, year) weights: 1 on the seasons of the rows `g` whose member is in `members`."""
    g = g[g.member.isin(members)]
    w = pd.Series(1.0, index=pd.MultiIndex.from_arrays([g.member, g.year],
                                                       names=["member", "year"]))
    return w.to_xarray().fillna(0.0)


def season_mean(field, g):
    """Mean of a (member, year, ...) field over the seasons of `g` (members it lacks left out)."""
    w = season_weights(g, field.member.values)
    return (field.sel(member=w.member, year=w.year) * w).sum(["member", "year"]) / w.sum()


_SSTC = {}


def sst_clim(key):
    """(member, lat, lon) 1991-2020 JJA mean SST (degC) on the 0.25 deg anomaly grid
    (pre_process/16_sst_clim.sh); GPCP takes ERA5's."""
    key = sst_key(key)
    if key not in _SSTC:
        with xr.open_dataset(p2.DATA_DIR / f"{PR_STEM[key]}_jja_sst_clim_na025.nc") as ds:
            c = ds.sst_clim.load()
        c = c.expand_dims(member=[1]) if "member" not in c.dims else c
        _SSTC[key] = c.where(~p2.excluded_mask(c))
    return _SSTC[key]


def sst_season_mean(key, g):
    """
    Absolute JJA SST (degC) over the seasons of `g`: the 1991-2020 climatology
    plus the mean anomaly (the anomaly files hold JJA mean minus exactly that
    climatology), for the members with a climatology (ICON-EERIE r1 only).
    """
    clim = sst_clim(key)
    a = p2.load_anomaly(sst_key(key))
    a = a.expand_dims(member=[1]) if "member" not in a.dims else a
    w = season_weights(g, clim.member.values)
    a = a.sel(member=w.member, year=w.year).load()
    clim = clim.sel(member=w.member)
    out = ((clim * w.sum("year")).sum("member") + (a * w).sum(["member", "year"])) / w.sum()
    # the sums skip NaN, so put the land mask back
    return out.where(clim.notnull().all("member"))


def season_table():
    """One row per dataset, member and year with the SST and precipitation box means."""
    rows = []
    for key in KEYS + ["GPCP"]:
        s = sst_key(key)
        pa = precip(key)
        d = pd.DataFrame({"sst_nal": fig28.box_difference(f"{s}|nal"),
                          "sst_med": fig28.box_difference(f"{s}|med"),
                          "bd": fig28.box_difference(s),
                          **{c: p2.area_mean(pa, m).to_series()
                             for c, m in box_masks(pa).items()}})
        d = d.dropna().reset_index()
        if key not in ("ERA5", "GPCP"):
            keep = d.year.between(*PERIOD)
            if key == "MPI-GE":
                keep |= d.year.between(*LATE)
            d = d[keep]
        d.insert(0, "dataset", key)
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def subsets(t):
    """(label, key, rows) of every fit: ERA5 over its record and PERIOD, then GPCP, then the models."""
    out = []
    for key in KEYS:
        g = t[t.dataset == key]
        if key == "ERA5":
            out.append((f"ERA5 {g.year.min()}–{g.year.max()}", key, g))
            out.append((f"ERA5 {PERIOD[0]}–{PERIOD[1]}", key, g[g.year.between(*PERIOD)]))
            gg = t[t.dataset == "GPCP"]
            out.append((f"GPCP {gg.year.min()}–{gg.year.max()}", "GPCP", gg))
            continue
        out.append((NAMES[key], key, g[g.year.between(*PERIOD)]))
        if key == "MPI-GE":
            out.append((LATE_LABEL, key, g[g.year.between(*LATE)]))
    return out


# --------------------------------------------------------------------------
# bars
# --------------------------------------------------------------------------
def member_spread(t, years):
    """5th / 95th percentile of each pair's slope and r over MPI-GE members, `years`."""
    g = t[(t.dataset == "MPI-GE") & t.year.between(*years)]
    out = {}
    for xv, yv, _ in PAIRS:
        f = np.array([fig28.fit(m[xv], m[yv]) for _, m in g.groupby("member")])
        out[xv, yv] = {"slope": np.percentile(f[:, 0], [5, 95]), "r": np.percentile(f[:, 1], [5, 95])}
    return out


def results(t_raw, t_det):
    """Slope, r and p of every pair and fit, as is and detrended; MPI-GE member spread."""
    rows = []
    for version, t in (("as is", t_raw), ("detrended", t_det)):
        for label, key, g in subsets(t):
            for xv, yv, _ in PAIRS:
                slope, r, p = fig28.fit(g[xv], g[yv])
                rows.append(dict(version=version, label=label, key=key, pair=(xv, yv),
                                 slope=slope, r=r, p=p, n=len(g)))
    spread = {version: {NAMES["MPI-GE"]: member_spread(t, PERIOD), LATE_LABEL: member_spread(t, LATE)}
              for version, t in (("as is", t_raw), ("detrended", t_det))}
    return pd.DataFrame(rows), spread


def limits(res, spread):
    """Per pair one slope range for both versions; one r range for all panels."""
    lims = {}
    for xv, yv, _ in PAIRS:
        v = list(res[res.pair == (xv, yv)].slope) + [0.0]
        v += [b for s in spread.values() for m in s.values() for b in m[xv, yv]["slope"]]
        lo, hi = min(v), max(v)
        span = hi - lo
        # head room above the bars for the panel tag
        lims[xv, yv] = (lo - 0.08 * span if lo < 0 else 0, hi + 0.2 * span)
    r = list(res.r) + [b for s in spread.values() for m in s.values() for k in m for b in m[k]["r"]]
    lo = min(-0.2, np.floor(min(r) * 10) / 10)
    hi = max(0.2, np.ceil(max(r) * 10) / 10)
    lims["r"] = (lo, hi + 0.15 * (hi - lo))
    return lims


def bar_style(label, key):
    """Bar keyword arguments: fig 28's colours; GPCP the observational ink, hatched."""
    if key == "GPCP":
        return dict(color="white", edgecolor=vz.INK, hatch="//////", lw=0.6)
    color, alpha = fig28.bar_color(label, key)
    return dict(color=color, alpha=alpha, lw=0)


def common_caption():
    return (
        f"NAL ({NAL['detail']}) and MED ({MED['detail']}): JJA SST anomaly and JJA "
        "precipitation anomaly averaged over the same sea cells (the 1° ocean mask of the SST "
        f"index); EUR ({EUR['detail']}): precipitation over land and sea. {DL}: the SST box "
        "difference. Precipitation stands in for the latent heat released in the column. All "
        "anomalies against 1991–2020 of the same dataset and member. ERA5 over its whole record "
        f"black, over {PERIOD[0]}–{PERIOD[1]} grey; hatched: GPCP v2.3 precipitation on ERA5 "
        f"SST, the observational check on ERA5's model-based precipitation. MPI-GE: all 50 "
        f"members pooled over {PERIOD[0]}–{PERIOD[1]}; light blue the same in "
        f"{LATE[0]}–{LATE[1]} (SSP2-4.5, anomalies still against 1991–2020). Light orange: "
        "ICON-EPOC control, constant 1990 forcing, to 2024. ICON-EPOC hist + SSP5-8.5 to "
        f"{p2.REF_YEAR}, MPI-ER r2 hist + SSP5-8.5, ICON-EERIE r1–r3 pooled (hist + SSP2-4.5; "
        "SST of r2 to 2014, r3 to 2020); models over "
        f"{PERIOD[0]}–{PERIOD[1]}. GPCP's 2.5° cells take coastal land rain into the MED sea "
        "cells: its 1991–2020 JJA mean there is 0.6 mm/day against 0.2–0.3 in ERA5 and the "
        "models.")


def map_caption_common():
    """The index and datasets of the maps (no box outlines or bar colours there)."""
    return (
        f"{DL}: the JJA SST anomaly over the sea cells of {MED['detail']} minus that over "
        f"{NAL['detail']} (the 1° ocean mask). Precipitation stands in for the latent heat "
        "released in the column. All anomalies against 1991–2020 of the same dataset and member. "
        "GPCP v2.3: its precipitation on ERA5 SST, the observational check on ERA5's model-based "
        f"precipitation. MPI-GE: all 50 members pooled; {LATE[0]}–{LATE[1]} under SSP2-4.5, "
        "anomalies still against 1991–2020. ICON-EPOC control: constant 1990 forcing, to 2024. "
        f"ICON-EPOC hist + SSP5-8.5 to {p2.REF_YEAR}, MPI-ER r2 hist + SSP5-8.5, ICON-EERIE "
        "r1–r3 pooled (hist + SSP2-4.5; SST of r2 to 2014, r3 to 2020).")


def detrend_text(detrended):
    return (" Detrended: MPI-GE minus its 50-member mean year by year, every other record and "
            "member (GPCP included) minus its own linear trend over the seasons used, for SST "
            "and precipitation alike." if detrended else " As is, no trend removed.")


def bars(res, spread, version, lims, out):
    """Slope (top) and r (bottom) of the regressions per dataset, one version."""
    vz.use_style()
    fs = fig18.FS
    res = res[res.version == version]
    labels = list(dict.fromkeys(res.label))
    detrended = version == "detrended"
    caption = (
        f"Slope (top, {UNIT}) and Pearson r (bottom) of the least-squares regression of JJA "
        "precipitation on JJA SST per dataset. Dot at the end of a bar: p < 0.05 (seasons "
        "treated as independent); MPI-GE whisker: 5th–95th percentile of the same statistic "
        "fitted to each member alone over the same years. " + common_caption()
        + detrend_text(detrended)
        + " Same axes as the " + ("raw" if detrended else "detrended") + " version of this figure.")
    scale = len(PAIRS) / 3
    text = textwrap.fill(caption, int(fig22.CAPTION_WIDTH * scale))
    caption_in = fig22.CAPTION_HEAD_IN + fig22.LINE_IN * (text.count("\n") + 1)
    panel_in, top_in, tick_in = 1.75, 0.3, 0.85
    height = top_in + 2 * panel_in + 0.35 + tick_in + caption_in
    fig, axes = plt.subplots(2, len(PAIRS), figsize=(fig18.FIG_SIZE[0] * scale, height), sharex=True)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.07, right=0.99, top=1 - top_in / height,
                        bottom=(caption_in + tick_in) / height, hspace=0.18, wspace=0.38)
    x = np.arange(len(labels))
    for j, (xv, yv, name) in enumerate(PAIRS):
        sub = res[res.pair == (xv, yv)].set_index("label")
        for i, stat in enumerate(("slope", "r")):
            ax = axes[i, j]
            for xi, lab in enumerate(labels):
                row = sub.loc[lab]
                ax.bar(xi, row[stat], 0.62, **bar_style(lab, row.key))
                if row.key == "MPI-GE":
                    lo, hi = spread[version][lab][xv, yv][stat]
                    ax.errorbar(xi, row[stat], yerr=[[row[stat] - lo], [hi - row[stat]]],
                                fmt="none", ecolor=vz.INK, elinewidth=0.7, capsize=2)
                if row.p < 0.05:
                    ax.plot(xi, row[stat], "o", ms=2.6, color=vz.INK, mec="white", mew=0.4,
                            zorder=4)
            ax.axhline(0, color=vz.INK_SOFT, lw=0.6)
            if i == 0:
                ax.set_title(name, fontsize=fs, color=vz.INK, pad=3)
                ax.set_ylabel(f"Slope ({UNIT})", fontsize=fs - 0.5)
                ax.set_ylim(*lims[xv, yv])
            else:
                ax.set_ylabel("Correlation r", fontsize=fs - 0.5)
                ax.set_ylim(*lims["r"])
            ax.tick_params(labelsize=fs - 1.5)
            fig18.tag(ax, "abcdefgh"[i * len(PAIRS) + j])
    for ax in axes[-1]:
        ax.set_xticks(x, [TICK.get(l, l) for l in labels], fontsize=fs - 2, rotation=35,
                      ha="right", rotation_mode="anchor")
    fig18.style_axes(axes.ravel())
    fig.text(0.012, (caption_in - 0.04) / height,
             "Regression of JJA precipitation on JJA SST over the NAL, MED and EUR boxes"
             + (", detrended" if detrended else ""),
             ha="left", va="top", fontsize=fs, fontweight="bold", color=vz.INK)
    fig.text(0.012, (caption_in - fig22.CAPTION_HEAD_IN) / height, text, ha="left", va="top",
             fontsize=fs, color=vz.INK, linespacing=1.45)
    fig.savefig(out, dpi=300, facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), facecolor="white")
    print(f"wrote {out}")


# --------------------------------------------------------------------------
# maps
# --------------------------------------------------------------------------
def season_field(field, g):
    """
    A (member, year, ...) field over the seasons of the table rows `g`, members
    it lacks left out, seasons it lacks NaN (ICON-EERIE Z300: r1 only).
    """
    parts = [field.sel(member=[m]).reindex(year=np.sort(gm.year.values))
             for m, gm in g.groupby("member") if m in field.member.values]
    return xr.concat(parts, "member", join="outer")


def detrended_field(field, g):
    """
    `field` (precipitation or Z300 anomaly) over the seasons (member, year) of
    the table rows `g`, with the forced part removed as fig28.detrend does for
    the box means: MPI-GE minus its ensemble mean, every other record per
    member minus its own linear trend over those seasons.
    """
    f = season_field(field, g)
    if g.member.nunique() >= p2.ENSEMBLE_MEAN_MIN_MEMBERS:
        return f - f.mean("member")
    res = []
    for m in f.member.values:
        fm = f.sel(member=m).dropna("year", how="all")
        y = fm.values.reshape(fm.sizes["year"], -1)
        b = np.polyfit(fm.year.values, y, 1)
        trend = np.outer(fm.year.values, b[0]) + b[1]
        res.append(fm.copy(data=(y - trend).reshape(fm.shape)))
    return xr.concat(res, "member", join="outer")


def raw_field(field, g):
    return season_field(field, g)


def map_stats(t, detrended):
    """
    Per subset label: pooled regression of precipitation on MED − NAL (with the
    sign agreement of MPI-GE's members), and of Z300 on the same index over the
    same seasons where it exists, the two fields detrended alike.
    """
    out = {}
    fields = {}
    make = detrended_field if detrended else raw_field
    for label, key, g in subsets(t):
        whole = t[t.dataset == key]
        if key not in fields:
            fields[key] = (make(precip(key), whole), make(z300(key), whole))
        pf, zf = fields[key]
        idx = g.set_index(["member", "year"]).bd.to_xarray()
        f = pf.sel(member=idx.member, year=idx.year)
        st = p2.regression_map(f, idx, ("member", "year"))
        st["sig"] = st.p < 0.05
        if key == "MPI-GE":
            per = p2.regression_map(f, idx, ("year",)).slope
            st["sig"] = (np.sign(per) == np.sign(st.slope)).mean("member") >= 0.9
        z = zf.reindex(member=idx.member, year=idx.year)
        out[label] = dict(key=key, st=st, n=len(g), years=(g.year.min(), g.year.max()),
                          z=p2.regression_map(z, idx, ("member", "year")))
    return out


#: per mapped field: candidate colour limits, colourbar tick step and format,
#: colourbar label, the opening of the caption, the figure heading
MAP_FIELDS = {
    "slope": dict(
        limits=(0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0), fmt="%.2f",
        cbar=f"Precipitation on {DL} SST ({UNIT})", unit=UNIT, stem="slope",
        caption=(f"Slope of the least-squares regression of JJA precipitation on the JJA {DL} "
                 f"SST index at every 1° grid point ({UNIT}; green: wetter when the Mediterranean "
                 "is warm relative to the North Atlantic)"),
        heading=f"JJA precipitation regressed on the {DL} SST contrast"),
    "r": dict(
        limits=(0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0), fmt="%.1f",
        cbar=f"Correlation of precipitation with {DL} SST", unit="", stem="corr",
        caption=(f"Pearson correlation of JJA precipitation with the JJA {DL} SST index at every "
                 "1° grid point (green: wetter when the Mediterranean is warm relative to the "
                 "North Atlantic; pooled ensembles over all their member-seasons, as r in the bar "
                 "figure)"),
        heading=f"JJA precipitation correlated with the {DL} SST contrast"),
}


def nice_vmax(maps, field="slope"):
    """A round symmetric colour limit from the 98th percentile of |field| over the map extent."""
    lon0, lon1, lat0, lat1 = vz.MAP_EXTENT
    v = np.concatenate([np.abs(m["st"][field].sel(lat=slice(lat0, lat1), lon=slice(lon0, lon1)))
                        .values.ravel() for ms in maps for m in ms.values()])
    q = np.nanpercentile(v, 98)
    for c in MAP_FIELDS[field]["limits"]:
        if q <= c:
            return c
    return float(np.ceil(q))


def colour_levels(vmax, field):
    """Contour levels and colourbar ticks: slope 16 bins, ticks every 0.25 (0.5 above 1);
    r bins of 0.05 or 0.1, ticks every 0.1 or 0.2."""
    if field == "r":
        step = 0.05 if vmax <= 0.5 else 0.1
        return (np.linspace(-vmax, vmax, int(round(2 * vmax / step)) + 1),
                np.arange(-vmax, vmax + 1e-9, 2 * step))
    return np.linspace(-vmax, vmax, 17), np.arange(-vmax, vmax + 1e-9, 0.25 if vmax <= 1 else 0.5)


def map_title(label, m):
    """Panel title: the bar label, with the years where the label has none."""
    if any(ch.isdigit() for ch in label.replace("r1–r3", "").replace("r2", "")):
        return label
    return f"{label} {m['years'][0]}–{m['years'][1]}"


def map_canvas(n, caption):
    """
    A figure of n map panels in NCOL columns above a colourbar strip and the
    caption; returns the figure, the panel axes and the caption geometry.
    """
    vz.use_style()
    width = fig18.FIG_SIZE[0] * 4 / 3
    text = textwrap.fill(caption, int(fig22.CAPTION_WIDTH * 4 / 3))
    caption_in = fig22.CAPTION_HEAD_IN + fig22.LINE_IN * (text.count("\n") + 1)
    nrow = int(np.ceil(n / NCOL))
    panel_w = (width - 0.6) / NCOL
    row_in = panel_w / vz.panel_aspect() + 0.32
    cbar_in = 0.8
    top = 0.995
    height = (caption_in + cbar_in + nrow * row_in + 0.1) / top
    fig = plt.figure(figsize=(width, height))
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(nrow, NCOL, left=0.045, right=0.99, top=top,
                          bottom=(caption_in + cbar_in) / height, hspace=0.3, wspace=0.06)
    axes = [fig.add_subplot(gs[divmod(i, NCOL)], projection=vz.map_projection())
            for i in range(n)]
    return fig, axes, dict(text=text, caption_in=caption_in, height=height)


def map_labels(axes):
    """(labels_bottom, labels_left) of each panel: graticule labels on the outer panels only."""
    n = len(axes)
    return [(i + NCOL >= n, i % NCOL == 0) for i in range(n)]


def finish_map(fig, im, geo, heading, cbar_label, ticks, fmt, extend, out):
    """Colourbar, heading and caption under the panels; save as PNG and PDF."""
    fs = fig18.FS
    caption_in, height = geo["caption_in"], geo["height"]
    cax = fig.add_axes([0.3, (caption_in + 0.38) / height, 0.4, 0.1 / height])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend=extend, ticks=ticks,
                      # no "-0.0" at the centre tick
                      format=mticker.FuncFormatter(
                          lambda v, _: fmt % (0.0 if abs(v) < 1e-9 else v)))
    cb.set_label(cbar_label, fontsize=fs, color=vz.INK_SOFT)
    cb.ax.tick_params(labelsize=fs - 0.5)
    fig.text(0.012, (caption_in - 0.04) / height, heading,
             ha="left", va="top", fontsize=fs, fontweight="bold", color=vz.INK)
    fig.text(0.012, (caption_in - fig22.CAPTION_HEAD_IN) / height, geo["text"], ha="left",
             va="top", fontsize=fs, color=vz.INK, linespacing=1.45)
    fig.savefig(out, dpi=300, facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), facecolor="white")


def draw_labelled_contours(ax, field, levels, fmt, lw=0.8):
    """
    Black contours of `field`, labelled from the field trimmed inside the frame
    so no label is cut at the edge; a white box hides the line under each label.
    """
    fs = fig18.FS
    lon0, lon1, lat0, lat1 = vz.MAP_EXTENT
    pc = ccrs.PlateCarree()
    ax.contour(field.lon, field.lat, field.values, levels=levels, colors=vz.INK,
               linewidths=lw, linestyles=["--" if v < 0 else "-" for v in levels],
               transform=pc, zorder=5)
    inner = field.sel(lat=slice(lat0 + 3, lat1 - 3), lon=slice(lon0 + 5, lon1 - 5))
    ci = ax.contour(inner.lon, inner.lat, inner.values, levels=levels, colors="none",
                    transform=pc)
    for t in ax.clabel(ci, fmt=fmt, fontsize=fs - 2.5, inline=False, colors=vz.INK):
        t.set_bbox(dict(facecolor="white", alpha=0.75, edgecolor="none", pad=0.4))
        t.set_zorder(5.5)


def panel_title(ax, i, text):
    ax.set_title(f"({'abcdefghijkl'[i]}) {text}", loc="left", fontsize=fig18.FS + 0.5,
                 color=vz.INK, pad=3)


def z300_levels(maps, field):
    """Symmetric Z300 contour levels, zero left out, at most Z_MAX_LINES of one sign over the map."""
    zmax = max(float(np.abs(in_view(m["z"][field])).max()) for ms in maps for m in ms.values())
    step = next((s for s in Z_STEPS[field] if zmax / s <= Z_MAX_LINES), Z_STEPS[field][-1])
    n = int(np.floor(zmax / step))
    return np.array([k * step for k in range(-n, n + 1) if k != 0]), step


def in_view(x):
    lon0, lon1, lat0, lat1 = vz.MAP_EXTENT
    return x.sel(lon=slice(lon0, lon1), lat=slice(lat0, lat1))


def z300_caption(field, step):
    what = ("regressed on" if field == "slope" else "correlated with")
    unit = " m °C⁻¹" if field == "slope" else ""
    return (
        f"Black contours: the JJA 300 hPa geopotential height anomaly {what} the same index over "
        f"the same seasons and detrended the same way, every {step:g}{unit}, negative dashed, "
        "zero omitted; ICON-EERIE r1 only and MPI-ER r2 (the runs with upper-air output), "
        "ICON-EPOC from 1991, GPCP with ERA5's Z300; ICON-EPOC's control interpolated to 300 hPa "
        "from monthly model-level means. ")


def map_figure(maps, detrended, vmax, zlevels, zstep, out, field="slope"):
    spec = MAP_FIELDS[field]
    lon0, lon1, lat0, lat1 = vz.MAP_EXTENT
    box = dict(lat=slice(lat0, lat1), lon=slice(lon0, lon1))
    levels, ticks = colour_levels(vmax, field)
    cmap = plt.get_cmap("BrBG")
    caption = (
        spec["caption"] + ", one panel per bar of the bar figure, the same seasons. "
        "Dots (every second grid point): p < 0.05, seasons treated as independent; for MPI-GE, "
        "where the pooled p is small almost everywhere, where at least 90% of the single-member "
        "slopes share the sign of the pooled one. " + z300_caption(field, zstep)
        + map_caption_common() + detrend_text(detrended))
    fig, axes, geo = map_canvas(len(maps), caption)
    im = None
    for i, ((lab, m), ax, (bottom, left)) in enumerate(zip(maps.items(), axes, map_labels(axes))):
        st = m["st"]
        im = vz.draw_map(ax, st[field], levels, cmap, labels_bottom=bottom, labels_left=left,
                         land=False)
        sig = st.sig.isel(lat=slice(None, None, 2), lon=slice(None, None, 2)).sel(**box)
        lon2, lat2 = np.meshgrid(sig.lon, sig.lat)
        ax.scatter(lon2[sig.values], lat2[sig.values], s=1.1, color=vz.INK, alpha=0.7, lw=0,
                   transform=ccrs.PlateCarree(), zorder=4.5)
        draw_labelled_contours(ax, m["z"][field], zlevels, "%g")
        panel_title(ax, i, map_title(lab, m))
    finish_map(fig, im, geo, spec["heading"] + (", detrended" if detrended else ""),
               spec["cbar"], ticks, spec["fmt"],
               "neither" if field == "r" and vmax >= 1 else "both", out)
    print(f"wrote {out}  (colour limit ±{vmax} {spec['unit']})")


#: shading of the precipitation climatology (mm/day), finer where it is dry
PR_CLIM_LEVELS = [0, 0.25, 0.5, 0.75, 1, 1.5, 2, 2.5, 3, 4, 5, 6]
#: contours of the SST climatology (degC)
SST_LEVELS = np.arange(6, 31, 2)


def climatology_stats(t):
    """Per subset label: mean absolute JJA precipitation and SST over the seasons of its rows."""
    out = {}
    for label, key, g in subsets(t):
        # SST averaged from 0.25 to 1 deg (the precipitation grid): smooth contours
        # instead of a wiggle at every coast and the blocks of the coarse MPI-GE ocean
        sst = sst_season_mean(key, g).coarsen(lat=4, lon=4, boundary="trim").mean()
        out[label] = dict(key=key, years=(g.year.min(), g.year.max()),
                          pr=season_mean(precip_abs(key), g), sst=sst)
        print(f"  {label}: precip {float(out[label]['pr'].min()):.2f}.."
              f"{float(out[label]['pr'].max()):.2f} mm/day, SST "
              f"{float(out[label]['sst'].min()):.1f}..{float(out[label]['sst'].max()):.1f} degC")
    return out


def climatology_figure(maps, out):
    from matplotlib.colors import BoundaryNorm
    cmap = plt.get_cmap("GnBu")
    norm = BoundaryNorm(PR_CLIM_LEVELS, cmap.N, extend="max")
    step = SST_LEVELS[1] - SST_LEVELS[0]
    caption = (
        "Mean JJA precipitation (shading, mm/day) and SST (contours every "
        f"{step:.0f} °C, averaged from 0.25° to 1°) over the seasons of each panel of the "
        "regression maps. SST: the 1991–2020 JJA climatology of the run plus its mean anomaly "
        "over those seasons. GPCP v2.3 precipitation with ERA5's SST. MPI-GE: mean over all 50 "
        f"members; {LATE[0]}–{LATE[1]} under SSP2-4.5. ICON-EPOC control: constant 1990 "
        "forcing. ICON-EPOC and MPI-ER r2: hist + SSP5-8.5. ICON-EERIE: hist + SSP2-4.5, "
        "precipitation of r1–r3 pooled, SST of r1 only.")
    fig, axes, geo = map_canvas(len(maps), caption)
    im = None
    for i, ((lab, m), ax, (bottom, left)) in enumerate(zip(maps.items(), axes, map_labels(axes))):
        im = vz.draw_map(ax, m["pr"], PR_CLIM_LEVELS, cmap, labels_bottom=bottom,
                         labels_left=left, land=False, norm=norm, extend="max")
        draw_labelled_contours(ax, m["sst"], SST_LEVELS, "%d", lw=0.7)
        panel_title(ax, i, map_title(lab, m))
    finish_map(fig, im, geo, "JJA mean precipitation and SST", "Precipitation (mm/day)",
               PR_CLIM_LEVELS, "%g", "max", out)
    print(f"wrote {out}")


def check_consistency(maps, res, version):
    """The area mean of each map slope over the NAL sea cells equals the bar slope of pr_nal ~ bd."""
    worst = 0.0
    for lab, m in maps.items():
        mask = box_masks(m["st"].slope)["pr_nal"]
        a = float(p2.area_mean(m["st"].slope, mask))
        b = float(res[(res.version == version) & (res.label == lab)
                      & (res.pair == ("bd", "pr_nal"))].slope.iloc[0])
        worst = max(worst, abs(a - b))
    print(f"  {version}: max |area-mean map slope − bar slope| over NAL = {worst:.2e}")


def main():
    t = season_table()
    print(t.groupby("dataset").agg(n=("year", "size"), y0=("year", "min"), y1=("year", "max"),
                                   members=("member", "nunique")))
    t_det = fig28.detrend(t, COLS)
    res, spread = results(t, t_det)
    lims = limits(res, spread)
    base = p2.FIG_DIR / "fig31_sst_precip_regression"
    bars(res, spread, "as is", lims, base.parent / (base.name + "_bars.png"))
    bars(res, spread, "detrended", lims, base.parent / (base.name + "_bars_detrended.png"))

    maps = {False: map_stats(t, False), True: map_stats(t_det, True)}
    for detrended, ms in maps.items():
        check_consistency(ms, res, "detrended" if detrended else "as is")
    for field, spec in MAP_FIELDS.items():
        vmax = nice_vmax(maps.values(), field)
        zlevels, zstep = z300_levels(maps.values(), field)
        for detrended, ms in maps.items():
            name = (f"fig31_precip_on_sst_index_{spec['stem']}_map"
                    + ("_detrended" if detrended else ""))
            map_figure(ms, detrended, vmax, zlevels, zstep, p2.FIG_DIR / f"{name}.png", field)
    climatology_figure(climatology_stats(t),
                       p2.FIG_DIR / "fig31_precip_sst_climatology_map.png")

    out = res.copy()
    out["pair"] = out.pair.map(lambda p: f"{p[1]}~{p[0]}")
    out.to_csv(PR_DIR / "sst_precip_regression.csv", index=False)
    pd.set_option("display.width", 160)
    print(out.pivot_table(index=["pair", "label"], columns="version",
                          values=["slope", "r", "p"], sort=False).round(3))


if __name__ == "__main__":
    main()
