"""
Figure 32 -- precipitation (a proxy for the latent heat released in the
column) and the upper-level jet in the observed heatwave summers of fig 25 (a):
ERA5 JJA 1947, 2003 and 2026, laid out as figs 29-31.

(a) the composite of the three summers, (b-d) each summer alone.

  Shading   JJA precipitation anomaly against 1991-2020 (mm/day;
            data/precip/era5_jja_pr_1deg.nc, pre_process/14_precip.sh)
  Contours  the jet: JJA mean u cos(lat) at 300 hPa of the summer (black) and
            of 1991-2020 (grey dashed), every 3 m/s from 6
            (data/circulation/era5_jja_ua300_1deg.nc, pre_process/15_ua300.sh)
  Dots (a)  all three summers have a precipitation anomaly of one sign

Also prints the box means of the precipitation anomaly per summer, and GPCP
v2.3 against ERA5 for the one heatwave summer GPCP covers (2003).
"""
import importlib
import sys
import textwrap
from pathlib import Path

import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plotting"))
fig18 = importlib.import_module("fig18_era5_return_period_mpige")
fig22 = importlib.import_module("fig22_era5_hwd_corr_mpige")
fig25 = importlib.import_module("fig25_composite_maps")
fig29 = importlib.import_module("fig29_era5_egr_eke_composite")
fig31 = importlib.import_module("fig31_sst_precip_regression")
import src.heatwave as hw
import src.pattern_2026 as p2
import src.viz2026 as vz

YEARS = fig25.ERA5_EVENTS
OUT = p2.FIG_DIR / "fig32_era5_precip_jet300_composite_hwd.png"
NCOL = 2
STIPPLE = 2
#: JJA zonal wind at 300 hPa (pre_process/15_ua300.sh)
UA_DIR = p2.PROJECT_ROOT / "data" / "circulation"
#: contours of u cos(lat) (m/s)
JET_LEVELS = np.arange(6, 31, 3)
CLIM_JET = "#8a8f98"
BOXES = fig29.BOXES


def fields():
    """ERA5 precipitation anomaly (year, lat, lon) of YEARS, u cos(lat) at 300 hPa of
    YEARS and of 1991-2020, and GPCP's precipitation anomaly."""
    with xr.open_dataset(fig31.PR_DIR / "era5_jja_pr_1deg.nc") as ds:
        pr = ds.pr.load()
    with xr.open_dataset(UA_DIR / "era5_jja_ua300_1deg.nc") as ds:
        u = ds.ua300.load() * np.cos(np.deg2rad(ds.lat))
    with xr.open_dataset(fig31.PR_DIR / "gpcp_jja_pr_1deg.nc") as ds:
        gp = ds.pr.load()
    clim = slice(*p2.CLIM_PERIOD)
    anom = (pr - pr.sel(year=clim).mean("year")).sel(year=YEARS)
    return (anom, u.sel(year=YEARS), u.sel(year=clim).mean("year"),
            gp - gp.sel(year=clim).mean("year"))


def figure(anom, jet, jet_clim):
    vz.use_style()
    panels = [("composite", anom.mean("year"), jet.mean("year"))]
    panels += [(y, anom.sel(year=y), jet.sel(year=y)) for y in YEARS]

    vmax = max(float(np.nanpercentile(np.abs(fig29.in_view(a).values), 98)) for _, a, _ in panels)
    vmax = 0.25 * np.ceil(vmax / 0.25)
    levels = np.linspace(-vmax, vmax, 21)
    cmap = plt.get_cmap("BrBG")
    agree = (np.sign(anom) == np.sign(anom.isel(year=0))).all("year") & (anom != 0).all("year")

    events = ", ".join(map(str, YEARS[:-1])) + f" and {YEARS[-1]}"
    step = JET_LEVELS[1] - JET_LEVELS[0]
    caption = (
        "Shading: JJA precipitation anomaly against 1991–2020 (ERA5, forecast-model "
        "precipitation; green wetter), the proxy for the latent heat released in the column. "
        "Contours: the jet, JJA mean u cos φ at 300 hPa, black for the summer(s) shown, grey "
        f"dashed for 1991–2020; every {step:g} m s⁻¹ from {JET_LEVELS[0]:g}. (a) Composite of "
        f"JJA {events}, the observed summers at or above 90% of the MPI-GE summers of their "
        "10-year window in heatwave days (Fig. 25 a); dots: all three summers have a "
        "precipitation anomaly of the same sign (by chance on a quarter of the map). (b–d) The "
        f"single summers. Dashed box: heatwave days, {hw.MEAN_BOX_LABEL}. ERA5 on a 1° grid; "
        "before the 1950s its upper air is constrained mainly by surface observations, and its "
        "precipitation is a model product throughout, so 1947 is the least certain.")
    text = textwrap.fill(caption, fig22.CAPTION_WIDTH)
    caption_in = fig22.CAPTION_HEAD_IN + fig22.LINE_IN * (text.count("\n") + 1)

    nrow = int(np.ceil(len(panels) / NCOL))
    width = fig18.FIG_SIZE[0]
    panel_w = (width - 0.75) / NCOL
    row_in = panel_w / vz.panel_aspect() + 0.3
    cbar_in = 0.85
    top = 0.995
    height = (caption_in + cbar_in + nrow * row_in + 0.1) / top
    fig = plt.figure(figsize=(width, height))
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(nrow, NCOL, left=0.06, right=0.985, top=top,
                          bottom=(caption_in + cbar_in) / height, hspace=0.3, wspace=0.08)
    pc = ccrs.PlateCarree()

    im = None
    for i, ((label, a, j), letter) in enumerate(zip(panels, "abcd")):
        r, c = divmod(i, NCOL)
        ax = fig.add_subplot(gs[r, c], projection=vz.map_projection())
        im = vz.draw_map(ax, a, levels, cmap, labels_bottom=r == nrow - 1,
                         labels_left=c == 0, land=False)
        ax.contour(jet_clim.lon, jet_clim.lat, jet_clim.values, levels=JET_LEVELS,
                   colors=CLIM_JET, linewidths=0.8, linestyles="--", transform=pc, zorder=4.8)
        fig31.draw_labelled_contours(ax, j, JET_LEVELS, "%d")
        if label == "composite":
            s = agree.isel(lat=slice(None, None, STIPPLE), lon=slice(None, None, STIPPLE))
            lon2, lat2 = np.meshgrid(s.lon, s.lat)
            ax.scatter(lon2[s.values], lat2[s.values], s=1.2, c=vz.INK, marker=".",
                       linewidths=0, transform=pc, zorder=4.5)
            title = "ERA5, heatwave summers of Fig. 1: composite"
            vz.panel_tag(ax, f"n = {len(YEARS)}: " + ", ".join(map(str, YEARS)), loc="lower left")
        else:
            title = f"ERA5 JJA {label}"
        vz.draw_box(ax, hw.MEAN_BOX, lw=0.9, color=vz.INK_SOFT)
        ax.set_title(f"({letter}) {title}", loc="left", fontsize=fig18.FS + 0.5, color=vz.INK,
                     pad=3)

    cax = fig.add_axes([0.3, (caption_in + 0.42) / height, 0.4, 0.1 / height])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend="both",
                      ticks=np.linspace(-vmax, vmax, 5))
    cb.set_label("Precipitation anomaly (mm/day)", fontsize=fig18.FS, color=vz.INK_SOFT)
    cb.ax.tick_params(labelsize=fig18.FS - 0.5)

    head = "Precipitation (shading) and the 300 hPa jet (contours) in the observed heatwave summers"
    fig.text(0.012, (caption_in - 0.04) / height, head, ha="left", va="top",
             fontsize=fig18.FS, fontweight="bold", color=vz.INK)
    fig.text(0.012, (caption_in - fig22.CAPTION_HEAD_IN) / height, text, ha="left",
             va="top", fontsize=fig18.FS, color=vz.INK, linespacing=1.45)
    fig.savefig(OUT, dpi=300, facecolor="white")
    fig.savefig(OUT.with_suffix(".pdf"), facecolor="white")
    print(f"wrote {OUT}  (precipitation ±{vmax:g} mm/day)")


def jet_axis(j, lon):
    """Latitude of the u cos(lat) maximum, 25-65N, at longitude band `lon` (mean over it)."""
    b = j.sel(lon=slice(*lon), lat=slice(25, 65)).mean("lon")
    return float(b.lat[b.argmax("lat")])


def main():
    anom, jet, jet_clim, gpcp = fields()
    figure(anom, jet, jet_clim)
    print("box means of the precipitation anomaly (mm/day):")
    for name, box in BOXES.items():
        a = fig29.box_mean(anom, box).values
        cells = "  ".join(f"{y}: {v:+.2f}" for y, v in zip(YEARS, a))
        print(f"  {name:4s} {cells}   composite: {a.mean():+.2f}")
    print("GPCP v2.3 vs ERA5, JJA 2003 (mm/day): "
          + "  ".join(f"{n} {float(fig29.box_mean(gpcp.sel(year=2003), b)):+.2f} / "
                      f"{float(fig29.box_mean(anom.sel(year=2003), b)):+.2f}"
                      for n, b in BOXES.items()))
    print("latitude of the jet maximum (deg N), 60-40W / 30-10W / 0-20E:")
    for label, j in [("1991-2020", jet_clim), *[(y, jet.sel(year=y)) for y in YEARS]]:
        print(f"  {label}: " + " / ".join(f"{jet_axis(j, b):.1f}"
                                          for b in ((-60, -40), (-30, -10), (0, 20))))


if __name__ == "__main__":
    main()
