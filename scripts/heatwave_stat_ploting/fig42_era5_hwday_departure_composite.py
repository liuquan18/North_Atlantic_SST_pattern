"""
Figure 42 -- ERA5: the regional heatwave days of the three heatwave summers
(1947, 2003, 2026), every field as its departure from the summer it falls in.

  (a) SST shading, Z300 contours   (b) latent + sensible heat flux   (c) precipitation

Heatwave days: those of fig 36 `events` (fig36.heatwave_days(years=EVENTS)),
66 days, of which 2026 has 43 -- the composite is a day-weighted mean, so it
is mostly 2026.

"Daily anomaly" here means the user's default: the anomaly against the
smoothed 1991-2020 calendar-day climatology (data/daily_anomaly/) minus the
JJA mean of those anomalies of the day's own summer (fig36.minus_jja_mean), so
each summer's interannual and trend signal is gone, averaged over the heatwave
days. (b) = fig 38 `flux` (a). A fourth panel with the 2-10 day band of the heat
flux (src/daily_anomaly.synoptic; ~0.2 of (b) in rms) was shown and dropped
(2026-12-01): fig 38 `flux` (b) has it.

Box mean kept everywhere, unlike fig 36 (b): once the summer mean is gone it is
small -- over 20-60N, 80W-40E SST +0.02 degC, Z300 +4 gpm, against patterns of
+-0.6 degC and +-100 gpm -- so removing it would not change the picture.

SST before September 2007 is monthly HadISST2 interpolated to days, so the
1947 and 2003 part of (a) is the month-to-month evolution of their summers,
not day-to-day SST.

LH + SH = SSHF + SLHF, ERA5 (pre_process/20_era5_daily_thf.sh), ECMWF sign:
positive downward (red: the surface gains heat or loses less). Wording as
fig 38: "latent + sensible", never "turbulent" (would read as band-passed).

Argument `all`: every JJA regional heatwave day of 1940-2026 instead of the
three summers (fig36.heatwave_days(years=None)); output suffix `_all`. The
SST colour range and the Z300 contour interval are then set from the data
(SST: ~90th percentile of |SST| over the map, as SST_VMAX was for the events;
Z300: about five lines on the high), since the many-summer mean is weaker.

Argument `onset`: the maps averaged over days hw.ONSET_MAP_LAGS (-2..+2) around the heatwave
onsets of fig 44 (each onset weighted equally) instead of over the heatwave days; suffix
`_onset` (`_all_onset` with `all`). These are the maps of figs 45/46.

Output: figures/regression_composite/fig42_era5_hwday_departure_composite[_all][_onset].png
"""
import importlib
import sys
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, "/work/mh0033/m300883/North_Atlantic_SST_pattern")
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plotting"))
fig18 = importlib.import_module("fig18_era5_return_period_mpige")
fig22 = importlib.import_module("fig22_era5_hwd_corr_mpige")
fig36 = importlib.import_module("fig36_era5_jja_vs_hwday_composite")
fig37 = importlib.import_module("fig37_era5_hwday_timeline")
import src.heatwave as hw
import src.pattern_2026 as p2
import src.viz2026 as vz

OUT = fig36.OUT_DIR / "fig42_era5_hwday_departure_composite.png"
#: Z300 contour interval (gpm): the departure reaches ~110 gpm, 20 keeps ~5 lines on the high
ZSTEP = 20
#: SST colour range (degC) of (a), fixed: the 98th percentile (0.57) is set by coastal hot spots
#: (North Sea, Biscay, Gulf of Lion) while half the open ocean is below 0.1, which left (a) pale;
#: 0.3 is ~ the 90th percentile, and the hot spots saturate (the colour bar is extended)
SST_VMAX = 0.3
FLUX_UNIT = "W m⁻², downward"
#: boxes outlined per panel (green, as fig 25, no labels): (a) NAL (SST) and EUR (Z300),
#: (b) the heat flux box p2.HF_BOX, (c) the precipitation box p2.PR_BOX (the boxes of fig 44)
BOXES = {"sst": [p2.DIPOLE_BOXES["nal"], p2.Z300_BOXES["eur"]],
         "thf": [p2.HF_BOX], "pr": [p2.PR_BOX]}
#: precipitation colour range of (c): the ~90th percentile of |pr| over the map, like SST. The 98th
#: percentile (fig36.sym_levels) is set by the drying over Europe and left the Atlantic in the
#: palest shades; Europe now saturates (the colour bar is extended)
PR_PCT = 90
#: (row, col) -> (title, colour-bar label, colour map, colour-scale rounding step)
PANELS = {
    "sst": ("SST and Z300", "SST anomaly (°C)", None, None),        # SST_VMAX
    "thf": ("latent + sensible heat flux", FLUX_UNIT, None, 5.0),
    "pr": ("precipitation", "mm day⁻¹", "BrBG", 0.25),
}


def composites(days):
    """{panel: field} of the heatwave-day composite, and the Z300 contours of (a)."""
    sst = fig36.minus_jja_mean("sst", days)
    sst = sst.where(~p2.excluded_mask(sst)).mean("time")
    z = fig36.minus_jja_mean("z300", days).mean("time")
    maps = {"sst": sst,
            "thf": fig36.minus_jja_mean("thf", days).mean("time"),
            "pr": fig36.minus_jja_mean("pr", days).mean("time")}
    return maps, z


def box_mean(x):
    """cos(lat)-weighted mean of `x` over the analysis box p2.REGION, NaN cells skipped."""
    return float(p2.area_mean(x.sel(lon=slice(*p2.REGION["lon"]), lat=slice(*p2.REGION["lat"]))))


def period_label(all_years):
    return (f"{fig36.YEARS[0]}–{fig36.YEARS[1]}" if all_years
            else ", ".join(map(str, fig36.EVENTS)))


def caption_text(days, fraction, means, all_years=False, sst_vmax=SST_VMAX, zstep=ZSTEP,
                 pr_vmax=None, onset=None):
    per = days.year.value_counts()
    if all_years:
        top = ", ".join(f"{y}: {n}" for y, n in per.sort_values(ascending=False).head(5).items())
        count = (f"{per.size} summers have at least one; most: {top}; each day counts once, so "
                 "long heatwave summers weigh most")
    else:
        count = (", ".join(f"{y}: {int(per.get(y, 0))}" for y in fig36.EVENTS)
                 + "; each day counts once, so 2026 dominates")
    lag0, lag1 = hw.ONSET_MAP_LAGS
    lead = (f"Mean over days {lag0:+d} to {lag1:+d} around the {len(onset)} onsets of the "
            f"regional heatwaves of JJA {period_label(all_years)} (onset: the first day of a run "
            "of regional heatwave days, runs found over May–September; each onset weighted "
            "equally, Fig. 44). Regional heatwave days: " if onset is not None else
            f"Mean over the {len(days)} regional heatwave days of JJA {period_label(all_years)} "
            f"({count}), ")
    return (
        lead + f"days on which at least {fraction:.0%} of "
        f"the land area of {hw.MEAN_BOX_LABEL} (dashed box) is inside a heatwave (≥ 3 days above "
        "the calendar-day 90th percentile of Tmax anomaly, 1991–2020, per grid point), as Fig. 36. "
        "(a–c) ERA5 daily anomalies against the "
        "1991–2020 calendar-day climatology (smoothed over 31 days by a local quadratic fit), minus "
        "the June–August mean of those anomalies of each day's own summer: the departure of the "
        "heatwave days from the summer they fall in, without its interannual and trend signal. "
        f"Area means are kept; over {p2.REGION_LABEL} they are small (SST {means['sst']:+.2f} °C, "
        f"Z300 {means['z300']:+.0f} gpm). "
        f"(a) Shading: SST (colour range ±{sst_vmax:g} °C, saturating at coastal hot spots); "
        f"contours: 300 hPa geopotential height, every {zstep:g} gpm, negative dashed, zero "
        "omitted. Before September 2007 ERA5 SST is monthly HadISST2 interpolated to days, so "
        + ("for most summers (a) is the month-to-month evolution of the summer, not day-to-day SST. "
           if all_years else
           "the 1947 and 2003 part of (a) is the month-to-month evolution of those summers. ")
        + "(b) Surface latent plus sensible heat flux, ECMWF sign, positive downward (red: the "
        "surface gains heat or loses less). (c) Precipitation (ERA5 forecast precipitation; green "
        f"wetter; colour range ±{pr_vmax:g} mm day⁻¹, saturating over Europe). Green boxes: in (a) NAL "
        f"({p2.DIPOLE_BOXES['nal']['detail']}) and EUR ({p2.Z300_BOXES['eur']['detail']}) of Fig. 25; "
        f"in (b) the heat flux box {p2.HF_BOX['detail']}; in (c) the precipitation box "
        f"{p2.PR_BOX['detail']} (the boxes of Fig. 44).")


def data_scales(sst, z):
    """(SST colour range, Z300 contour step) of the `all` figure, from the fields."""
    v = float(np.nanpercentile(np.abs(fig36.in_view(sst).values), 90))
    sst_vmax = max(0.05, 0.05 * np.round(v / 0.05))
    zmax = float(np.abs(fig36.in_view(z)).max())
    zstep = next(st for st in (5, 10, 20, 40) if zmax / st <= 6)
    return sst_vmax, zstep


def pr_range(pr, step):
    v = float(np.nanpercentile(np.abs(fig36.in_view(pr).values), PR_PCT))
    return max(step, step * np.round(v / step))


def draw_maps(fig, cells, maps, z, n_days, sst_vmax, zstep, height, letters="abc", zlabel="Z300",
              tag=None):
    """The three maps into the gridspec `cells` of `fig` (height in inches, for the colour bars);
    shared with fig 45."""
    fs = fig18.FS - 1
    for col, (key, (title, unit, cmap, step)) in enumerate(PANELS.items()):
        field = maps[key]
        ax = fig.add_subplot(cells[col], projection=vz.map_projection())
        sst = key == "sst"
        if sst:
            vmax, lv = sst_vmax, np.linspace(-sst_vmax, sst_vmax, 21)
        elif key == "pr":
            vmax = pr_range(field, step)
            lv = np.linspace(-vmax, vmax, 21)
        else:
            vmax, lv = fig36.sym_levels(field, step=step)
        im = vz.draw_map(ax, field, lv, plt.get_cmap(cmap) if cmap else vz.anomaly_cmap(),
                         land=sst, labels_bottom=True, labels_left=col == 0, lon_step=30)
        if sst:
            if z is not None:                      # models without Z300: SST only
                fig36.contours(ax, z, zstep)
        for b in BOXES[key]:                                          # green, no labels
            vz.draw_box(ax, b, lw=1.2, ls="-", color=fig36.fig25.BOX_COLOR, zorder=6)
        vz.draw_box(ax, hw.MEAN_BOX, lw=0.7, color=vz.INK_SOFT)
        vz.panel_tag(ax, tag or f"n = {n_days} days", loc="lower left")
        if key == "sst":                                  # fig 46: Z250 (MPI-GE) or no Z
            title = f"SST and {zlabel}" if (z is not None and zlabel) else "SST"
        ax.set_title(f"({letters[col]}) {title}", loc="left", fontsize=fig18.FS,
                     color=vz.INK, pad=2)
        ax.apply_aspect()
        pos = ax.get_position()
        cax = fig.add_axes([pos.x0 + 0.1 * pos.width, pos.y0 - 0.36 / height,
                            0.8 * pos.width, 0.07 / height])
        cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend="both",
                          ticks=np.linspace(-vmax, vmax, 5))
        cb.ax.tick_params(labelsize=fs - 1)
        cb.set_label(unit, fontsize=fs, color=vz.INK_SOFT, labelpad=1)


def figure(maps, z, days, fraction, out=OUT, all_years=False, onset=None):
    vz.use_style()
    means = {"sst": box_mean(maps["sst"]), "z300": box_mean(z)}
    sst_vmax, zstep = data_scales(maps["sst"], z) if all_years else (SST_VMAX, ZSTEP)
    pr_vmax = pr_range(maps["pr"], PANELS["pr"][3])
    text = textwrap.fill(caption_text(days, fraction, means, all_years, sst_vmax, zstep,
                                      pr_vmax, onset),
                         fig22.CAPTION_WIDTH)
    caption_in = fig22.CAPTION_HEAD_IN + fig22.LINE_IN * (text.count("\n") + 1)

    # size the figure from the panel width, so the maps fill it (the map aspect is fixed)
    width = fig18.FIG_SIZE[0]
    left, right, wspace = 0.045, 0.99, 0.06
    n = len(PANELS)
    panel_w = width * (right - left) / (n + (n - 1) * wspace)
    panel_h = panel_w / vz.panel_aspect()
    head_in = 0.15
    grid_in = panel_h
    bottom_in = caption_in + 0.8
    height = bottom_in + grid_in + head_in
    fig = plt.figure(figsize=(width, height))
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(1, n, left=left, right=right, top=1 - head_in / height,
                          bottom=bottom_in / height, wspace=wspace)
    tag = (f"n = {len(onset)} onsets, days {hw.ONSET_MAP_LAGS[0]:+d}…{hw.ONSET_MAP_LAGS[1]:+d}"
           if onset is not None else None)
    draw_maps(fig, [gs[0, c] for c in range(n)], maps, z, len(days), sst_vmax, zstep, height,
              tag=tag)

    head = (f"ERA5 around heatwave onset (days {hw.ONSET_MAP_LAGS[0]:+d} to "
            f"{hw.ONSET_MAP_LAGS[1]:+d}), JJA {period_label(all_years)}" if onset is not None else
            f"ERA5 heatwave days of JJA {period_label(all_years)}, departure from their own summer")
    fig.text(0.012, (caption_in - 0.04) / height, head, ha="left", va="top",
             fontsize=fig18.FS, fontweight="bold", color=vz.INK)
    fig.text(0.012, (caption_in - fig22.CAPTION_HEAD_IN) / height, text, ha="left",
             va="top", fontsize=fig18.FS, color=vz.INK, linespacing=1.45)
    fig36.OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), facecolor="white")
    print(f"wrote {out}  box means: SST "
          f"{means['sst']:+.3f} degC, Z300 {means['z300']:+.1f} gpm; SST range {sst_vmax:g}, "
          f"Z300 step {zstep:g}")


def onset_days(all_years):
    """Onsets (fig 44) and their days hw.ONSET_MAP_LAGS around them, repeats kept."""
    fig44 = importlib.import_module("fig44_era5_hw_onset_composite")
    on = fig44.onsets(years=None if all_years else fig36.EVENTS)
    return on, hw.onset_window_days(on)


def main(fraction=hw.BOX_FRACTION, all_years=False, onset=False):
    if onset:
        on, days = onset_days(all_years)
        print(f"{len(on)} onsets, {len(days)} onset-window days")
        maps, z = composites(days)
        out = OUT.with_name(OUT.stem + ("_all" if all_years else "") + "_onset.png")
        figure(maps, z, days, fraction, out, all_years, on)
        return
    days = fig36.heatwave_days(fraction, None if all_years else fig36.EVENTS)
    per = days.year.value_counts().sort_index()
    print(f"{len(days)} JJA heatwave days in {per.size} summers"
          + ("" if all_years else ": " + ", ".join(f"{y}: {n}" for y, n in per.items())))
    maps, z = composites(days)
    out = OUT.with_name(OUT.stem + "_all.png") if all_years else OUT
    figure(maps, z, days, fraction, out, all_years)


if __name__ == "__main__":
    main(all_years="all" in sys.argv[1:], onset="onset" in sys.argv[1:])
