"""
Figure 30 -- the EP flux of the synoptic eddies at 300 hPa in the observed
heatwave summers of fig 25 (a): ERA5 JJA 1947, 2003 and 2026.

(a) the composite of the three summers, (b-d) each summer alone, all as
anomalies against 1991-2020.

  Shading   divergence of the 3-D localized EP flux of the 2-10 day transient
            eddies at 300 hPa (Trenberth 1986; scripts/EP_flux/01_era5_epflux300.py),
            m s-1 day-1: > 0 the eddies accelerate the westerlies
  Arrows    its horizontal part (1/2 (v'^2 - u'^2), -u'v')
  Contours  JJA Z300 anomaly with its box mean removed, as fig 25 (a)
  Dots (a)  all three summers have a divergence anomaly of one sign

Also prints the box means of the divergence anomaly and of its zonal,
meridional and vertical terms per summer.
"""
import importlib
import sys
import textwrap
from pathlib import Path

import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plotting"))
fig18 = importlib.import_module("fig18_era5_return_period_mpige")
fig22 = importlib.import_module("fig22_era5_hwd_corr_mpige")
fig25 = importlib.import_module("fig25_composite_maps")
fig29 = importlib.import_module("fig29_era5_egr_eke_composite")
import src.heatwave as hw
import src.pattern_2026 as p2
import src.viz2026 as vz

YEARS = fig29.YEARS
OUT = p2.FIG_DIR / "fig30_era5_epflux300_composite_hwd.png"
NCOL = 2
VMAX_STEPS = [0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30]
Z_STEPS = [10, 20, 30, 40, 50]
#: an arrow every ARROW-th grid point (1 deg grid)
ARROW = 5
STIPPLE = 2
#: Gaussian smoothing of the plotted divergence and arrows, standard deviation in
#: grid points (1 deg): single-summer covariance derivatives are noisy at 1 deg
SMOOTH = 2
TERMS = ("div", "div_x", "div_y", "div_p")


def anomalies():
    """EP flux terms of YEARS against 1991-2020 (dim year)."""
    with xr.open_dataset(fig29.DIR / "era5_jja_epflux300_1deg.nc") as ds:
        ds = ds[["ex", "ey", *TERMS]].load()
    return (ds - ds.sel(year=slice(*p2.CLIM_PERIOD)).mean("year")).sel(year=YEARS)


def smooth(da):
    """Gaussian smoothing over lat/lon (SMOOTH grid points), for display only."""
    return xr.apply_ufunc(lambda x: gaussian_filter(x, SMOOTH, mode="nearest", axes=(-2, -1)),
                          da, input_core_dims=[["lat", "lon"]], output_core_dims=[["lat", "lon"]])


def figure(ep, z):
    vz.use_style()
    ep = ep.map(smooth)
    panels = [("composite", ep.mean("year"), z.mean("year"))]
    panels += [(y, ep.sel(year=y), z.sel(year=y)) for y in YEARS]

    v98 = max(float(np.nanpercentile(np.abs(fig29.in_view(e.div).values), 98)) for _, e, _ in panels)
    vmax = next(s for s in VMAX_STEPS if s >= v98)
    levels = np.linspace(-vmax, vmax, 21)
    cmap = vz.anomaly_cmap()
    zmax = max(float(np.abs(fig29.in_view(k)).max()) for _, _, k in panels)
    step = next(s for s in Z_STEPS if zmax / s <= 7)
    zl = [v for v in np.arange(-step * np.ceil(zmax / step), zmax + step, step) if v != 0]
    agree = (np.sign(ep.div) == np.sign(ep.div.isel(year=0))).all("year")
    amax = max(float(np.hypot(e.ex, e.ey).quantile(0.99)) for _, e, _ in panels)
    akey = next(s for s in [5, 10, 20, 30, 50] if s >= amax / 2)

    events = ", ".join(map(str, YEARS[:-1])) + f" and {YEARS[-1]}"
    caption = (
        "Shading: divergence of the Eliassen–Palm flux of the 2–10-day transient eddies at 300 hPa, "
        "in its 3-D localized form (Trenberth 1986), E = (½(v′² − u′²), −u′v′, f v′θ′ / ∂θ̄/∂p), "
        "∇·E = (a cos φ)⁻¹ ∂Eₓ/∂λ + (a cos²φ)⁻¹ ∂(cos²φ E_y)/∂φ + ∂E_p/∂p, an acceleration of the "
        "westerlies by the eddies where positive; JJA mean, anomaly against 1991–2020. Eddies: daily "
        "means band-passed by a 61-weight Lanczos filter over May–September; ∂θ̄/∂p of the summer "
        "mean, ∂E_p/∂p from 250, 300 and 400 hPa. Divergence and arrows smoothed for display by a "
        f"Gaussian filter of {SMOOTH}° standard deviation. Arrows: the horizontal flux (Eₓ, E_y), anomaly, "
        f"every {ARROW}°. Contours: JJA 300 hPa geopotential height anomaly, box mean removed (as "
        f"Fig. 25 a), every {step} gpm, negative dashed, zero omitted. (a) Composite of JJA {events}, "
        "the observed summers at or above 90% of the MPI-GE summers of their 10-year window in "
        "heatwave days; dots: all three summers have a divergence anomaly of the same sign (by chance "
        "on a quarter of the map). (b–d) The single summers. Dashed box: heatwave days, "
        f"{hw.MEAN_BOX_LABEL}. ERA5 daily means on a 1° grid; 1947 is less certain (upper air "
        "constrained mainly by surface observations).")
    text = textwrap.fill(caption, fig22.CAPTION_WIDTH)
    caption_in = fig22.CAPTION_HEAD_IN + fig22.LINE_IN * (text.count("\n") + 1)

    nrow = int(np.ceil(len(panels) / NCOL))
    width = fig18.FIG_SIZE[0]
    panel_w = (width - 0.75) / NCOL
    panel_h = panel_w / vz.panel_aspect()
    row_in = panel_h + 0.3
    cbar_in = 0.85
    top = 0.995
    height = (caption_in + cbar_in + nrow * row_in + 0.1) / top
    fig = plt.figure(figsize=(width, height))
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(nrow, NCOL, left=0.06, right=0.985, top=top,
                          bottom=(caption_in + cbar_in) / height, hspace=0.3, wspace=0.08)
    pc = ccrs.PlateCarree()

    im = None
    for i, ((label, e, k), letter) in enumerate(zip(panels, "abcd")):
        r, c = divmod(i, NCOL)
        ax = fig.add_subplot(gs[r, c], projection=vz.map_projection())
        im = vz.draw_map(ax, e.div, levels, cmap, labels_bottom=r == nrow - 1,
                         labels_left=c == 0, land=False)
        cs = ax.contour(k.lon, k.lat, k.values, levels=zl, colors=vz.INK, linewidths=0.8,
                        linestyles=["--" if v < 0 else "-" for v in zl], transform=pc, zorder=5)
        ax.clabel(cs, fmt="%d", fontsize=5.5, inline_spacing=1, zorder=5.5)
        a = fig29.in_view(e).isel(lat=slice(2, None, ARROW), lon=slice(2, None, ARROW))
        q = ax.quiver(a.lon.values, a.lat.values, a.ex.values, a.ey.values, transform=pc,
                      color="#3d3d3a", scale=akey * 22, width=0.0035, headwidth=3.5,
                      headlength=4, zorder=4.8)
        if i == 0:
            ax.quiverkey(q, 0.76, (caption_in + 0.47) / height, akey, f"arrows: {akey} m² s⁻²",
                          labelpos="E", coordinates="figure", fontproperties=dict(size=fig18.FS))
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
        ax.set_title(f"({letter}) {title}", loc="left", fontsize=fig18.FS + 0.5, color=vz.INK, pad=3)

    cax = fig.add_axes([0.25, (caption_in + 0.42) / height, 0.4, 0.1 / height])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend="both",
                      ticks=np.linspace(-vmax, vmax, 5))
    cb.set_label("EP flux divergence anomaly at 300 hPa (m s⁻¹ day⁻¹)", fontsize=fig18.FS,
                 color=vz.INK_SOFT)
    cb.ax.tick_params(labelsize=fig18.FS - 0.5)

    head = "Synoptic-eddy EP flux at 300 hPa in the observed heatwave summers"
    fig.text(0.012, (caption_in - 0.04) / height, head, ha="left", va="top",
             fontsize=fig18.FS, fontweight="bold", color=vz.INK)
    fig.text(0.012, (caption_in - fig22.CAPTION_HEAD_IN) / height, text, ha="left",
             va="top", fontsize=fig18.FS, color=vz.INK, linespacing=1.45)
    fig.savefig(OUT, dpi=300, facecolor="white")
    fig.savefig(OUT.with_suffix(".pdf"), facecolor="white")
    print(f"wrote {OUT}  (div ±{vmax:g} m/s/day, Z300 every {step} gpm, arrow key {akey} m2/s2)")


def main():
    ep = anomalies()
    z = fig25.zg_pattern("ERA5", None, YEARS)
    figure(ep, z)
    print("box means of the anomalies (m s-1 day-1): div = div_x + div_y + div_p")
    for name, box in fig29.BOXES.items():
        cells = []
        for y in YEARS:
            m = {t: float(fig29.box_mean(ep[t].sel(year=y), box)) for t in TERMS}
            cells.append(f"{y}: {m['div']:+5.2f} = {m['div_x']:+5.2f} {m['div_y']:+5.2f} {m['div_p']:+5.2f}")
        comp = float(fig29.box_mean(ep.div.mean("year"), box))
        print(f"  {name:4s} " + "   ".join(cells) + f"   composite {comp:+5.2f}")


if __name__ == "__main__":
    main()
