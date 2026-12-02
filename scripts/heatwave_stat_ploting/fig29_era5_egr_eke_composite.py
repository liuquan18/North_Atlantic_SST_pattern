"""
Figure 29 -- lower-level baroclinicity and synoptic eddy activity in the
observed heatwave summers of fig 25 (a): ERA5 JJA 1947, 2003 and 2026.

(a) the composite of the three summers, (b-d) each summer alone.

  Shading   JJA mean maximum Eady growth rate at 850 hPa (925-700 hPa layer,
            from daily means; scripts/baroclinicity/01_era5_egr850.py),
            anomaly against 1991-2020; grey where 925 hPa is below ground
  Contours  JJA mean 2-10 day eddy kinetic energy at 500 hPa
            (scripts/EKE/01_era5_eke500.py), anomaly against 1991-2020
  Dots (a)  all three summers have an Eady-rate anomaly of one sign

No box mean is removed (unlike the SST and Z300 of fig 25): neither field has
a uniform warming offset. Also prints the box means of both anomalies per
summer.
"""
import importlib
import sys
import textwrap
from pathlib import Path

import cartopy.crs as ccrs
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plotting"))
fig18 = importlib.import_module("fig18_era5_return_period_mpige")
fig22 = importlib.import_module("fig22_era5_hwd_corr_mpige")
fig25 = importlib.import_module("fig25_composite_maps")
import src.heatwave as hw
import src.pattern_2026 as p2
import src.viz2026 as vz

DIR = p2.PROJECT_ROOT / "data" / "circulation"
YEARS = fig25.ERA5_EVENTS
OUT = p2.FIG_DIR / "fig29_era5_egr850_eke500_composite_hwd.png"
NCOL = 2
#: candidate EKE contour intervals (m2 s-2)
EKE_STEPS = [1, 2, 2.5, 4, 5, 10, 20]
#: stipple every STIPPLE-th grid point (1 deg grid)
STIPPLE = 2
BOXES = {"NAL": p2.Z300_BOXES["nal"], "EUR": p2.Z300_BOXES["eur"], "HW": hw.MEAN_BOX}


def anomalies():
    """EGR850 (day-1) and EKE500 (m2 s-2) anomalies of YEARS, and the below-ground mask."""
    with xr.open_dataset(DIR / "era5_jja_egr850_1deg.nc") as ds:
        egr, mask = ds.egr850.load(), ds.below_ground_925.load()
    with xr.open_dataset(DIR / "era5_jja_eke500_1deg.nc") as ds:
        eke = ds.eke500.load()
    out = {}
    for name, x in (("egr", egr), ("eke", eke)):
        out[name] = (x - x.sel(year=slice(*p2.CLIM_PERIOD)).mean("year")).sel(year=YEARS)
    return out["egr"], out["eke"], mask


def box_mean(x, box):
    b = x.sel(lon=slice(*box["lon"]), lat=slice(*box["lat"]))
    w = np.cos(np.deg2rad(b.lat)) * xr.ones_like(b.lon)
    return (b * w).sum(("lat", "lon")) / (w * b.notnull()).sum(("lat", "lon"))


def in_view(x):
    lon0, lon1, lat0, lat1 = vz.MAP_EXTENT
    return x.sel(lon=slice(lon0, lon1), lat=slice(lat0, lat1))


def figure(egr, eke, mask):
    vz.use_style()
    panels = [("composite", egr.mean("year"), eke.mean("year"))]
    panels += [(y, egr.sel(year=y), eke.sel(year=y)) for y in YEARS]

    vmax = max(float(np.nanpercentile(np.abs(in_view(e).values), 98)) for _, e, _ in panels)
    vmax = 0.05 * np.ceil(vmax / 0.05)
    levels = np.linspace(-vmax, vmax, 21)
    cmap = vz.anomaly_cmap()
    emax = max(float(np.abs(in_view(k)).max()) for _, _, k in panels)
    step = next(s for s in EKE_STEPS if emax / s <= 7)
    agree = (np.sign(egr) == np.sign(egr.isel(year=0))).all("year") & egr.notnull().all("year")

    events = ", ".join(map(str, YEARS[:-1])) + f" and {YEARS[-1]}"
    caption = (
        "Shading: JJA mean maximum Eady growth rate at 850 hPa, the lower-level baroclinicity "
        "(0.3098 |f| |∂U/∂z| / N over the 925–700 hPa layer, computed from the daily means of each "
        "day and then averaged over June–August), anomaly against 1991–2020; grey: 925 hPa below "
        "ground (1991–2020 JJA surface pressure under 925 hPa), not computed. Contours: JJA mean "
        "2–10-day eddy kinetic energy at 500 hPa, ½(u′² + v′²) of the daily winds band-passed by a "
        "61-weight Lanczos filter over May–September, anomaly against 1991–2020, every "
        f"{step:g} m² s⁻², negative dashed, zero omitted. (a) Composite of JJA {events}, the observed "
        "summers at or above 90% of the MPI-GE summers of their 10-year window in heatwave days "
        "(Fig. 25 a); dots: all three summers have an Eady-rate anomaly of the same sign (by chance "
        "on a quarter of the map). (b–d) The single summers. Over land the 925–700 hPa rate also "
        "follows the static stability N of the boundary layer: a deep, hot mixed layer lowers N "
        "and raises the rate without any change in shear. Dashed box: heatwave days, "
        f"{hw.MEAN_BOX_LABEL}. ERA5 daily means on a 1° grid; before the 1950s its upper air is "
        "constrained mainly by surface observations, so 1947 is less certain.")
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
    zl = [v for v in np.arange(-step * np.ceil(emax / step), emax + step, step) if v != 0]

    im = None
    for i, ((label, e, k), letter) in enumerate(zip(panels, "abcd")):
        r, c = divmod(i, NCOL)
        ax = fig.add_subplot(gs[r, c], projection=vz.map_projection())
        im = vz.draw_map(ax, e, levels, cmap, labels_bottom=r == nrow - 1,
                         labels_left=c == 0, land=False)
        # cell by cell, so it covers exactly the NaN cells the shading leaves open
        ax.pcolormesh(mask.lon, mask.lat, np.where(mask.values == 1, 1.0, np.nan),
                      cmap=ListedColormap([vz.LAND]), shading="nearest", transform=pc,
                      zorder=2, rasterized=True)
        cs = ax.contour(k.lon, k.lat, k.values, levels=zl, colors=vz.INK, linewidths=0.8,
                        linestyles=["--" if v < 0 else "-" for v in zl], transform=pc, zorder=5)
        ax.clabel(cs, fmt="%g", fontsize=5.5, inline_spacing=1, zorder=5.5)
        if label == "composite":
            a = agree.isel(lat=slice(None, None, STIPPLE), lon=slice(None, None, STIPPLE))
            lon2, lat2 = np.meshgrid(a.lon, a.lat)
            ax.scatter(lon2[a.values], lat2[a.values], s=1.2, c=vz.INK, marker=".",
                       linewidths=0, transform=pc, zorder=4.5)
            title = "ERA5, heatwave summers of Fig. 1: composite"
            vz.panel_tag(ax, f"n = {len(YEARS)}: " + ", ".join(map(str, YEARS)), loc="lower left")
        else:
            title = f"ERA5 JJA {label}"
        vz.draw_box(ax, hw.MEAN_BOX, lw=0.9, color=vz.INK_SOFT)
        ax.set_title(f"({letter}) {title}", loc="left", fontsize=fig18.FS + 0.5, color=vz.INK, pad=3)

    cax = fig.add_axes([0.3, (caption_in + 0.42) / height, 0.4, 0.1 / height])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend="both",
                      ticks=np.linspace(-vmax, vmax, 5))
    cb.set_label("Eady growth rate anomaly at 850 hPa (day⁻¹)", fontsize=fig18.FS, color=vz.INK_SOFT)
    cb.ax.tick_params(labelsize=fig18.FS - 0.5)

    head = ("Lower-level baroclinicity (shading) and synoptic eddy kinetic energy (contours) "
            "in the observed heatwave summers")
    fig.text(0.012, (caption_in - 0.04) / height, head, ha="left", va="top",
             fontsize=fig18.FS, fontweight="bold", color=vz.INK)
    fig.text(0.012, (caption_in - fig22.CAPTION_HEAD_IN) / height, text, ha="left",
             va="top", fontsize=fig18.FS, color=vz.INK, linespacing=1.45)
    fig.savefig(OUT, dpi=300, facecolor="white")
    fig.savefig(OUT.with_suffix(".pdf"), facecolor="white")
    print(f"wrote {OUT}  (EGR ±{vmax:g} day-1, EKE every {step:g} m2 s-2, max |EKE anom| {emax:.1f})")


def decomposition():
    """
    Relative anomaly (%) of the box-mean EGR850 and of its two factors, |dU/dz|
    and N, per summer: tells shear-driven from stability-driven changes.
    """
    with xr.open_dataset(DIR / "era5_jja_egr850_1deg.nc") as ds:
        ds = ds[["egr850", "dudz850", "n850"]].load()
    clim = ds.sel(year=slice(*p2.CLIM_PERIOD)).mean("year")
    print("relative anomaly of the box means (%): EGR850 = |dU/dz| - N (to first order)")
    for name, box in BOXES.items():
        cells = []
        for y in YEARS:
            r = {v: 100 * (float(box_mean(ds[v].sel(year=y), box))
                           / float(box_mean(clim[v], box)) - 1) for v in ds.data_vars}
            cells.append(f"{y}: {r['egr850']:+5.1f} = {r['dudz850']:+5.1f} - {r['n850']:+5.1f}")
        print(f"  {name:4s} " + "   ".join(cells))


def main():
    egr, eke, mask = anomalies()
    figure(egr, eke, mask)
    decomposition()
    print("box means of the anomalies (EGR850 day-1 / EKE500 m2 s-2):")
    for name, box in BOXES.items():
        e = box_mean(egr, box).values
        k = box_mean(eke, box).values
        cells = "  ".join(f"{y}: {a:+.3f} / {b:+5.1f}" for y, a, b in zip(YEARS, e, k))
        print(f"  {name:4s} {cells}   composite: {e.mean():+.3f} / {k.mean():+5.1f}")


if __name__ == "__main__":
    main()
