"""
Figure 34 -- JJA precipitation over the eastern North Atlantic and western
Europe against the MED - NAL SST
contrast, summer by summer, coloured by the summer's heatwave days: one
scatter panel per dataset.

  x    the box-difference SST index MED - NAL (data/sst_pattern_corr/box_difference.nc)
  y    JJA precipitation anomaly against 1991-2020, cos-lat mean over BOX
       (40-60N, 30W-0, land and sea; data/precip/<ds>_jja_pr_1deg.nc); with
       the argument `diff`, that mean minus the one over BOX_E (40-60N, 0-30E):
       positive when it is wetter over the eastern Atlantic than over Europe (output
       fig34_precip_boxdiff_sst_index_hwd*)
  hue  land-mean JJA heatwave days over src.heatwave.MEAN_BOX
       (data/heatwave_stats/season_table.csv)

Panels: ERA5 1940-2026, GPCP v2.3 precipitation on ERA5's index and heatwave
days (1979-2025), MPI-GE 1990-2026 and 2061-2100 (50 members pooled), the
ICON-EPOC control, ICON-EPOC, MPI-ER r2 and ICON-EERIE r1-r3 (pooled), models
over 1990-2026. Each with its least-squares line of y on x.

Two versions (file suffix _detrended), as fig 28: as is, and with the forced
part of all three removed (fig28.detrend: MPI-GE minus its 50-member mean year
by year, every other record and member minus its own linear trend); there the
hue is the heatwave-day anomaly.
"""
import importlib
import sys
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, TwoSlopeNorm
import numpy as np
import pandas as pd

sys.path.insert(0, "/work/mh0033/m300883/North_Atlantic_SST_pattern")
sys.path.insert(0, str(Path(__file__).resolve().parent))
fig18 = importlib.import_module("fig18_era5_return_period_mpige")
fig22 = importlib.import_module("fig22_era5_hwd_corr_mpige")
fig28 = importlib.import_module("fig28_hwd_sst_blocking_regression")
fig31 = importlib.import_module("fig31_sst_precip_regression")
import src.heatwave as hw
import src.pattern_2026 as p2
import src.viz2026 as vz

BOX = {"lon": (-30.0, 0.0), "lat": (40.0, 60.0)}
BOX_LABEL = "40–60°N, 30°W–0°"
BOX_E = {"lon": (0.0, 30.0), "lat": (40.0, 60.0)}
BOX_E_LABEL = "40–60°N, 0–30°E"
#: the y quantity (argument): output stem, axis label, heading, caption text
YVARS = {
    "box": dict(out="fig34_precip_box_sst_index_hwd",
                ylabel=f"Precipitation over\n{BOX_LABEL} (mm/day)",
                head=f"Precipitation over {BOX_LABEL}",
                desc=f"the precipitation anomaly averaged over {BOX_LABEL} (land and sea, mm/day)"),
    "diff": dict(out="fig34_precip_boxdiff_sst_index_hwd",
                 ylabel="Precipitation difference\nW − E (mm/day)",
                 head="Precipitation W − E (40–60°N, 30°W–0° minus 0–30°E)",
                 desc=(f"the precipitation anomaly averaged over {BOX_LABEL} (W) minus that over "
                       f"{BOX_E_LABEL} (E), land and sea, mm/day; positive: wetter over the "
                       "eastern Atlantic than over Europe")),
}
KEYS = fig28.KEYS + ["GPCP"]
PERIOD, LATE = fig28.PERIOD, fig28.LATE
DL = p2.DIPOLE_LABEL
NCOL = 4
#: the observed heatwave summers, labelled in the ERA5 and GPCP panels: label offset (points)
#: and alignment (1947 and 2026 lie close together in ERA5)
EVENTS = {1947: ((-4, -9), "right"), 2003: ((4, 3), "left"), p2.REF_YEAR: ((5, -3), "left")}


def precip_box(key, box):
    """(member, year) Series of the JJA precipitation anomaly averaged over `box`."""
    pr = fig31.precip(key)
    return p2.area_mean(pr, p2.in_box(pr, box)).to_series()


def precip_y(key, var):
    """The y quantity `var`: the BOX mean, or BOX minus BOX_E."""
    y = precip_box(key, BOX)
    return y - precip_box(key, BOX_E) if var == "diff" else y


def season_table(var):
    """One row per dataset, member and year: heatwave days, MED - NAL and the precipitation y."""
    h = pd.read_csv(fig18.DIR / "season_table.csv")
    rows = []
    for key in KEYS:
        s = fig31.sst_key(key)
        d = pd.DataFrame({"hwd": h[h.dataset == s].set_index(["member", "year"]).hwd,
                          "bd": fig28.box_difference(s),
                          "pr": precip_y(key, var)}).dropna().reset_index()
        if key not in ("ERA5", "GPCP"):
            d = d[d.year.between(*PERIOD) | (key == "MPI-GE") & d.year.between(*LATE)]
        d.insert(0, "dataset", key)
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def panels(t):
    """(title, key, rows) per panel."""
    out = []
    for key in ["ERA5", "GPCP", "MPI-GE", "ICON-EPOC-ctrl", "ICON-EPOC-hist", "MPI-ER", "EERIE"]:
        g = t[t.dataset == key]
        if key == "MPI-GE":
            out.append((f"MPI-GE {PERIOD[0]}–{PERIOD[1]}", key, g[g.year.between(*PERIOD)]))
            out.append((f"MPI-GE {LATE[0]}–{LATE[1]}", key, g[g.year.between(*LATE)]))
            continue
        name = fig28.NAMES.get(key, key)
        out.append((f"{name} {g.year.min()}–{g.year.max()}"
                    if key in ("ERA5", "GPCP") else name, key, g))
    return out


def figure(t, detrended, lims, out, var):
    yv = YVARS[var]
    vz.use_style()
    fs = fig18.FS
    pnl = panels(t)
    if detrended:
        vmax = float(np.ceil(np.nanpercentile(np.abs(t.hwd), 98)))
        cmap, norm = plt.get_cmap("RdBu_r"), TwoSlopeNorm(0, -vmax, vmax)
        cbar_label, extend = "Heatwave-day anomaly (days, detrended)", "both"
    else:
        top = float(np.nanpercentile(t.hwd, 98))
        bounds = [0, 1, 2, 4, 6, 8, 10, 15, 20, 30, 40]
        bounds = [b for b in bounds if b < top] + [next(b for b in bounds if b >= top)]
        cmap = plt.get_cmap("YlOrRd")
        norm = BoundaryNorm(bounds, cmap.N, extend="max")
        cbar_label, extend = "Heatwave days (JJA)", "max"

    caption = (
        f"Each JJA season: x the SST index {DL} (°C), y {yv['desc']}, anomalies against "
        "1991–2020 of the same dataset and member; "
        f"colour: heatwave days over land in {hw.MEAN_BOX_LABEL}"
        + (" (anomaly)" if detrended else "")
        + ", the hottest summers drawn on top. Line and tag: least-squares fit of y on x "
        "(slope in mm day⁻¹ °C⁻¹, Pearson r, n; seasons treated as independent). ERA5 over "
        "1940–2026; GPCP v2.3 precipitation on ERA5's index and heatwave days, 1979–2025; "
        f"MPI-GE: 50 members pooled, {PERIOD[0]}–{PERIOD[1]} and {LATE[0]}–{LATE[1]} (SSP2-4.5, "
        "heatwave days against the 1991–2020 threshold); ICON-EPOC control: constant 1990 "
        "forcing, to 2024, heatwave days from daily mean temperature; ICON-EPOC hist + SSP5-8.5, "
        "MPI-ESM1.2-ER r2 hist + SSP5-8.5, ICON-EERIE r1–r3 pooled (hist + SSP2-4.5; from 1991, "
        f"r2 to 2014, r3 to 2020); models over {PERIOD[0]}–{PERIOD[1]}. Labelled: the observed "
        "heatwave summers 1947, 2003 and 2026."
        + (" Detrended: the forced part of all three quantities removed (MPI-GE minus its "
           "50-member mean year by year, every other record and member minus its own linear "
           "trend)." if detrended else " As is, no trend removed."))
    text = textwrap.fill(caption, fig22.CAPTION_WIDTH)
    caption_in = fig22.CAPTION_HEAD_IN + fig22.LINE_IN * (text.count("\n") + 1)
    nrow = int(np.ceil(len(pnl) / NCOL))
    panel_in, top_in, cbar_in = 1.75, 0.1, 1.05
    height = top_in + nrow * (panel_in + 0.38) + cbar_in + caption_in
    fig, axes = plt.subplots(nrow, NCOL, figsize=(fig18.FIG_SIZE[0], height),
                             sharex=True, sharey=True)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.075, right=0.99, top=1 - top_in / height,
                        bottom=(caption_in + cbar_in) / height, hspace=0.32, wspace=0.08)
    axes = axes.ravel()
    sc = None
    for i, (ax, (title, key, g)) in enumerate(zip(axes, pnl)):
        g = g.sort_values("hwd")
        small = len(g) > 200
        sc = ax.scatter(g.bd, g.pr, c=g.hwd, cmap=cmap, norm=norm, s=5 if small else 16,
                        edgecolor=vz.INK_SOFT if not small else "none", lw=0.3, zorder=3)
        slope, r, p = fig28.fit(g.bd, g.pr)
        xs = np.array(lims["bd"])
        ax.plot(xs, g.pr.mean() + slope * (xs - g.bd.mean()), color=vz.INK, lw=1.0, zorder=4)
        ax.axhline(0, color=vz.INK_MUTED, lw=0.5, zorder=1)
        ax.axvline(0, color=vz.INK_MUTED, lw=0.5, zorder=1)
        star = "*" if p < 0.05 else ""
        # lower right: the emptiest corner under the positive slopes
        ax.text(0.97, 0.03, f"r = {r:+.2f}{star}\nslope {slope:+.2f}\nn = {len(g)}",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=fs - 1.5, color=vz.INK,
                linespacing=1.3, bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=1))
        if key in ("ERA5", "GPCP"):
            for y, (off, ha) in EVENTS.items():
                row = g[g.year == y]
                if len(row):
                    ax.annotate(str(y), (row.bd.iloc[0], row.pr.iloc[0]), xytext=off, ha=ha,
                                textcoords="offset points", fontsize=fs - 2, fontweight="bold",
                                color=vz.INK, zorder=6)
        ax.set_title(f"({'abcdefgh'[i]}) {title}", loc="left", fontsize=fs, color=vz.INK, pad=3)
        ax.tick_params(labelsize=fs - 1)
        if i % NCOL == 0:
            ax.set_ylabel(yv["ylabel"], fontsize=fs - 0.5)
        if i >= len(pnl) - NCOL:
            ax.set_xlabel(f"{DL} SST anomaly (°C)", fontsize=fs - 0.5)
            ax.tick_params(labelbottom=True)
    for ax in axes[len(pnl):]:
        ax.set_visible(False)
    axes[0].set_xlim(*lims["bd"])
    axes[0].set_ylim(*lims["pr"])
    fig18.style_axes(axes[:len(pnl)])

    cax = fig.add_axes([0.3, (caption_in + 0.38) / height, 0.4, 0.1 / height])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal", extend=extend)
    cb.set_label(cbar_label, fontsize=fs, color=vz.INK_SOFT)
    cb.ax.tick_params(labelsize=fs - 1)
    head = (f"{yv['head']} against {DL} SST, coloured by heatwave days"
            + (", detrended" if detrended else ""))
    fig.text(0.012, (caption_in - 0.04) / height, head, ha="left", va="top", fontsize=fs,
             fontweight="bold", color=vz.INK)
    fig.text(0.012, (caption_in - fig22.CAPTION_HEAD_IN) / height, text, ha="left", va="top",
             fontsize=fs, color=vz.INK, linespacing=1.45)
    fig.savefig(out, dpi=300, facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), facecolor="white")
    print(f"wrote {out}")
    for title, key, g in pnl:
        slope, r, p = fig28.fit(g.bd, g.pr)
        hot = g.hwd >= g.hwd.quantile(0.9)
        print(f"  {title:28s} slope {slope:+.3f}  r {r:+.2f}  p {p:.3f}  n {len(g):5d}   "
              f"top-decile hwd summers: mean x {g.bd[hot].mean():+.2f}, mean y {g.pr[hot].mean():+.2f}")


def main(var="box"):
    t = season_table(var)
    t_det = fig28.detrend(t, ("hwd", "bd", "pr"))
    lims = {}
    both = pd.concat([t, t_det])
    ge = both.dataset == "MPI-GE"
    for c in ("bd", "pr"):
        # every point of the single runs; MPI-GE's 3850 seasons without their 0.1% tails
        q = np.nanpercentile(both[ge][c], [0.1, 99.9])
        lo, hi = min(q[0], both[~ge][c].min()), max(q[1], both[~ge][c].max())
        pad = 0.06 * (hi - lo)
        lims[c] = (lo - pad, hi + pad)
    out = p2.FIG_DIR / YVARS[var]["out"]
    figure(t, False, lims, out.with_suffix(".png"), var)
    figure(t_det, True, lims, out.parent / f"{out.name}_detrended.png", var)


if __name__ == "__main__":
    main(*[a for a in sys.argv[1:] if a in YVARS][:1])
