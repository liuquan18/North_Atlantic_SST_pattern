"""
Figure 38 -- ERA5: precipitation and surface heat fluxes of the heatwave
summers, from the seasonal mean down to the synoptic (2-10 day) part of their
heatwave days.

           (1) JJA mean,          (2) heatwave days,        (3) heatwave days,
               box mean removed       minus own JJA mean        2-10 day band
  precip   (a)                    (b)  = fig 36 d `prseas`  (c)
  LH + SH  (d)                    (e)                       (f)
  LH       (g)                    (h)                       (i)

Wording: the figure says "latent + sensible", never "turbulent" -- here that
word would read as "band-passed". The data key stays `thf`.

Heatwave days: those of fig 36 (fig36.heatwave_days), by default the `events`
version, i.e. the JJA heatwave days of 1947, 2003 and 2026 (66 days).

All three columns from the daily anomalies (data/daily_anomaly/, against the
smoothed 1991-2020 calendar-day climatology):
(1) the JJA mean of the daily anomalies of each summer the heatwave days fall
    in, averaged over those summers (each weighted equally, as fig 36 a/c), minus
    its cos(lat)-weighted mean over the analysis box p2.REGION (fig25.minus_box_mean):
    the seasonal-mean pattern, without the basin-wide offset;
(2) each heatwave day's anomaly minus the JJA mean of its own summer
    (fig36.minus_jja_mean): the departure of the heatwave days from their summer;
(3) the same daily anomalies band-passed to 2-10 days, each summer's 1 May -
    30 Sep separately (src/daily_anomaly.synoptic: 61-weight Lanczos of
    src/eddy.py), averaged over the same days: the synoptic part of (2).
(2) - (3) is the part of the heatwave-day departure slower than ~10 days.

LH + SH = SSHF + SLHF, LH = SLHF, ERA5 (pre_process/20_era5_daily_thf.sh), ECMWF
sign: positive downward, into the surface (red: the surface gains heat or loses
less). The LH row is drawn on the colour scales of the LH + SH row, column by
column, so their difference is the sensible part.

Optional arguments, in any order:
  <NN>   the area fraction in percent (default 20), suffix `_frac<NN>`
  all    all JJA heatwave days of 1940-2026 instead of the three event summers;
         suffix `_all` instead of `_events`
  flux   the heat-flux part alone, 2x2: rows LH + SH and LH, columns (2) and (3)
         (panels e, f, h, i of the full figure, lettered a-d); suffix `_flux`

Output: figures/regression_composite/fig38_era5_hwday_synoptic_composite[_frac<NN>][_flux]_{events,all}.png
"""
import importlib
import sys
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

sys.path.insert(0, "/work/mh0033/m300883/North_Atlantic_SST_pattern")
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plotting"))
fig18 = importlib.import_module("fig18_era5_return_period_mpige")
fig22 = importlib.import_module("fig22_era5_hwd_corr_mpige")
fig25 = importlib.import_module("fig25_composite_maps")
fig36 = importlib.import_module("fig36_era5_jja_vs_hwday_composite")
fig37 = importlib.import_module("fig37_era5_hwday_timeline")
import src.daily_anomaly as dan
import src.heatwave as hw
import src.pattern_2026 as p2
import src.viz2026 as vz

#: (variable, row name, colour-bar unit, colour map, colour-scale rounding step)
ROWS = [
    ("pr", "precipitation", "mm day⁻¹", "BrBG", 0.25),
    ("thf", "latent + sensible heat flux", "W m⁻², downward", None, 5.0),
    ("slhf", "latent heat flux", "W m⁻², downward", None, 5.0),
]
COLUMNS = ["JJA mean, box mean removed", "heatwave days minus own JJA mean",
           "heatwave days, 2–10 day band"]
#: rows drawn on the colour scale of another row, column by column
SHARE_SCALE = {"slhf": "thf"}


def year_segments(var, years):
    """Daily anomaly of `var`, 1 May - 30 Sep of `years`."""
    with xr.open_dataset(fig36.daily_file(var)) as ds:
        return ds[var].sel(time=ds.time.dt.year.isin(list(years))).load()


def jja_mean_pattern(x):
    """JJA mean of each summer in `x`, averaged over the summers, minus its box mean."""
    jja = x.sel(time=x.time.dt.month.isin(fig36.JJA)).groupby("time.year").mean("time")
    return fig25.minus_box_mean(jja.mean("year"))


def composites(days, rows=ROWS):
    """{var: (JJA mean pattern, heatwave days minus own JJA mean, 2-10 day band)}."""
    out = {}
    for var, *_ in rows:
        x = year_segments(var, sorted(set(days.year)))
        band = dan.synoptic(x).sel(time=days)
        if bool(band.isnull().all("time").any()):
            raise ValueError(f"{var}: band-passed field incomplete on the heatwave days")
        out[var] = (jja_mean_pattern(x), fig36.minus_jja_mean(var, days).mean("time"),
                    band.mean("time"))
    return out


def rms_in_view(x):
    v = fig36.in_view(x)
    w = np.cos(np.deg2rad(v.lat))
    return float(np.sqrt((v ** 2).weighted(w).mean()))


def layout(flux):
    """(rows, column indices): all, or `flux` = the two heat-flux rows, columns 2-3."""
    if flux:
        return [r for r in ROWS if r[0] in ("thf", "slhf")], [1, 2]
    return ROWS, [0, 1, 2]


def out_file(fraction, all_years, flux=False):
    tag = "" if np.isclose(fraction, hw.BOX_FRACTION) else f"_frac{round(100 * fraction)}"
    tag += "_flux" if flux else ""
    return fig36.OUT_DIR / f"fig38_era5_hwday_synoptic_composite{tag}_{'all' if all_years else 'events'}.png"


def caption_text(n_days, n_years, period, count, fraction, ratio, flux):
    common = (
        f"Regional heatwave days: the {n_days} days of {period} {count} on which at least "
        f"{fraction:.0%} of the land area of {hw.MEAN_BOX_LABEL} (dashed box) is inside a heatwave "
        "(≥ 3 days above the calendar-day 90th percentile of Tmax anomaly, 1991–2020, per grid "
        "point), as Fig. 36. All panels from ERA5 daily anomalies against the 1991–2020 "
        "calendar-day climatology (smoothed over 31 days by a local quadratic fit). ")
    departure = (
        "each heatwave day's anomaly minus the June–August mean of its own summer, averaged over "
        "the heatwave days (as Fig. 36 d): their departure from the summer they fall in. ")
    band = (
        "the same daily anomalies band-passed to 2–10 days (61-weight Lanczos filter, Duchon 1979, "
        "over 1 May – 30 September of each summer separately, so June–August is free of edge "
        "effects), averaged over the same days: the synoptic part of the {prev} column; {prev} "
        "minus right is the part slower than about 10 days. ")
    sign = ("ECMWF sign, positive downward (red: the surface gains heat or loses less). Solid box: "
            f"{fig37.PR_BOX['detail']}, the box of Fig. 39. ")
    if flux:
        return (common + "Left: " + departure + "Right: " + band.format(prev="left")
                + "Top: surface latent plus sensible heat flux; bottom: latent heat flux alone, on "
                "the colour scales of the top row, so top minus bottom is the sensible part; " + sign
                + f"Area-weighted rms over the map, right/left: latent + sensible {ratio['thf']:.2f}, "
                f"latent {ratio['slhf']:.2f}.")
    return (common + f"Left: June–August mean of the {n_years} summers (each weighted equally), its "
            f"area-weighted mean over {p2.REGION_LABEL} removed. Middle: " + departure + "Right: "
            + band.format(prev="middle") + "Top: precipitation (ERA5 forecast precipitation; green "
            "wetter). Middle row: surface latent plus sensible heat flux; bottom: latent heat flux "
            "alone, on the colour scales of the row above; " + sign
            + f"Area-weighted rms over the map, right/middle: precipitation {ratio['pr']:.2f}, "
            f"latent + sensible {ratio['thf']:.2f}, latent {ratio['slhf']:.2f}.")


def figure(maps, days, fraction, all_years, out, flux=False):
    vz.use_style()
    rows, cols = layout(flux)
    n_days, n_years = len(days), len(np.unique(days.year))
    if all_years:
        period = f"JJA {fig36.YEARS[0]}–{fig36.YEARS[1]}"
        count = f"({n_years} summers have at least one)"
    else:
        per = days.year.value_counts()
        period = "JJA " + ", ".join(map(str, fig36.EVENTS))
        count = "(" + ", ".join(f"{y}: {int(per.get(y, 0))}" for y in fig36.EVENTS) + ")"
    ratio = {v: rms_in_view(maps[v][2]) / rms_in_view(maps[v][1]) for v, *_ in rows}
    text = textwrap.fill(caption_text(n_days, n_years, period, count, fraction, ratio, flux),
                         fig22.CAPTION_WIDTH)
    caption_in = fig22.CAPTION_HEAD_IN + fig22.LINE_IN * (text.count("\n") + 1)

    # size the figure from the panel width, so the maps fill it (the map aspect is fixed)
    width = fig18.FIG_SIZE[0]
    left, right, wspace = (0.06, 0.985, 0.08) if flux else (0.045, 0.99, 0.06)
    n_c, n_r = len(cols), len(rows)
    panel_w = width * (right - left) / (n_c + (n_c - 1) * wspace)
    panel_h = panel_w / vz.panel_aspect()
    gap_in = 0.92                              # panel title + colour bar below each row
    head_in = 0.4                              # column headings
    grid_in = n_r * panel_h + (n_r - 1) * gap_in
    bottom_in = caption_in + 0.75
    height = bottom_in + grid_in + head_in
    fig = plt.figure(figsize=(width, height))
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(n_r, n_c, left=left, right=right, top=1 - head_in / height,
                          bottom=bottom_in / height, hspace=gap_in / panel_h, wspace=wspace)
    tags = [f"n = {n_years} summers", f"n = {n_days} days", f"n = {n_days} days"]
    letters = iter("abcdefghi")
    scales = {}
    fs = fig18.FS - 1
    for row, (var, name, unit, cmap, step) in enumerate(rows):
        cmap = plt.get_cmap(cmap) if cmap else vz.anomaly_cmap()
        for k, c in enumerate(cols):
            field = maps[var][c]
            ax = fig.add_subplot(gs[row, k], projection=vz.map_projection())
            if var in SHARE_SCALE:
                vmax = scales[(SHARE_SCALE[var], c)]
                lv = np.linspace(-vmax, vmax, 21)
            else:
                vmax, lv = fig36.sym_levels(field, step=step)
            scales[(var, c)] = vmax
            im = vz.draw_map(ax, field, lv, cmap, land=False, labels_bottom=True,
                             labels_left=k == 0, lon_step=20 if flux else 30)
            vz.draw_box(ax, hw.MEAN_BOX, lw=0.7, color=vz.INK_SOFT)
            vz.draw_box(ax, fig37.PR_BOX, lw=0.7, ls="-", color=vz.INK_SOFT)
            vz.panel_tag(ax, tags[c], loc="lower left")
            ax.set_title(f"({next(letters)}) {name}", loc="left", fontsize=fig18.FS,
                         color=vz.INK, pad=2)
            if row == 0:
                ax.text(0.5, 1.0 + 0.2 / panel_h, COLUMNS[c], transform=ax.transAxes,
                        ha="center", va="bottom", fontsize=fig18.FS + 0.5, fontweight="bold",
                        color=vz.INK)
            ax.apply_aspect()
            pos = ax.get_position()
            cax = fig.add_axes([pos.x0 + 0.1 * pos.width, pos.y0 - 0.36 / height,
                                0.8 * pos.width, 0.07 / height])
            cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend="both",
                              ticks=np.linspace(-vmax, vmax, 5))
            cb.ax.tick_params(labelsize=fs - 1)
            cb.set_label(unit, fontsize=fs, color=vz.INK_SOFT, labelpad=1)

    # short enough for one line: a longer heading widens the tight bounding box past the maps
    head = (f"ERA5 surface heat fluxes on the heatwave days of {period}" if flux else
            f"ERA5 precipitation and surface heat fluxes, heatwave summers {period}")
    fig.text(0.012, (caption_in - 0.04) / height, head, ha="left", va="top",
             fontsize=fig18.FS, fontweight="bold", color=vz.INK)
    fig.text(0.012, (caption_in - fig22.CAPTION_HEAD_IN) / height, text, ha="left",
             va="top", fontsize=fig18.FS, color=vz.INK, linespacing=1.45)
    fig36.OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), facecolor="white")
    print(f"wrote {out}  rms band/departure: " + ", ".join(f"{k} {v:.2f}" for k, v in ratio.items()))


def main(fraction=hw.BOX_FRACTION, all_years=False, flux=False):
    days = fig36.heatwave_days(fraction, None if all_years else fig36.EVENTS)
    print(f"{len(days)} JJA heatwave days in {len(np.unique(days.year))} summers")
    rows, _ = layout(flux)
    figure(composites(days, rows), days, fraction, all_years, out_file(fraction, all_years, flux),
           flux)


if __name__ == "__main__":
    args = sys.argv[1:]
    nums = [float(a) / 100 for a in args if a.replace(".", "", 1).isdigit()]
    main(nums[0] if nums else hw.BOX_FRACTION, "all" in args, "flux" in args)
