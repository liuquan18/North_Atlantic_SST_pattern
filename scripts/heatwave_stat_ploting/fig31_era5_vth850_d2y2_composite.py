"""
Figure 31 -- second meridional derivative of the eddy heat flux at 850 hPa,
transient and stationary eddies, in the observed heatwave summers of fig 25
(a): ERA5 JJA 1947, 2003 and 2026.

Rows: the composite of the three summers, then each summer alone; columns:
transient (2-10 day) and stationary (zonal anomaly of the 30-day running
mean) eddies. All anomalies against 1991-2020.

  Shading   d2(v theta)/dy2 of the JJA mean flux (scripts/heat_flux/
            01_era5_vth850.py), 1-4-6-4-1 filtered in lat and lon for display
  Contours  the flux anomaly itself
  Grey      850 hPa below ground (1991-2020 JJA surface pressure) or next to it
  Dots      (composite) all three summers have a d2/dy2 anomaly of one sign

    python fig31_era5_vth850_d2y2_composite.py [theta|etheta]

`theta` (default) for the dry potential temperature, `etheta` for the
equivalent potential temperature (output suffix _etheta). Also prints the box
means of the four anomalies per summer.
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
fig29 = importlib.import_module("fig29_era5_egr_eke_composite")
import src.eddy as ed
import src.heatwave as hw
import src.pattern_2026 as p2
import src.viz2026 as vz

YEARS = fig29.YEARS
FILE = fig29.DIR / "era5_jja_vth850_1deg.nc"
TEMPS = {"theta": ("vth850", "θ", "potential temperature", ""),
         "etheta": ("vthe850", "θₑ", "equivalent potential temperature θ exp(L r / c_p T) "
                    "(r the mixing ratio)", "_etheta")}
KINDS = {"tr": "Transient eddies, 2–10 days", "st": f"Stationary eddies, {ed.RUN_WINDOW}-day zonal anomaly"}
#: d2/dy2 is shown in K m s-1 per (1000 km)^2
D2_SCALE = 1e12
#: display smoothing of d2/dy2: a 5-point binomial filter in lat and in lon (1 deg grid). Unlike a
#: 5-point running mean (the reference's postprocess, smooth_value=5) it removes the 2-grid-length
#: wave, which the three-point d2/dy2 amplifies most, and has no sign-reversing side lobe.
BINOMIAL = xr.DataArray([1.0, 4.0, 6.0, 4.0, 1.0], dims="w") / 16
FLUX_STEPS = [0.25, 0.5, 1, 2, 2.5, 4, 5, 10, 20]
STIPPLE = 2


def nice(x):
    """Smallest of 1, 1.5, 2, 3, 4, 5, 6, 8 x 10^k that is >= x."""
    k = np.floor(np.log10(x))
    return next(m * 10 ** k for m in (1, 1.5, 2, 3, 4, 5, 6, 8, 10) if m * 10 ** k >= x * (1 - 1e-9))


def _binomial(x, dim):
    """1-4-6-4-1 filter along `dim`, renormalised over missing cells (at least half the weight)."""
    win = x.rolling({dim: len(BINOMIAL)}, center=True).construct("w")
    wsum = (win.notnull() * BINOMIAL).sum("w")
    return (win.fillna(0) * BINOMIAL).sum("w") / wsum.where(wsum >= 0.5)


def smooth(x):
    """Binomial filter in lat, then lon; cells missing before stay missing."""
    return _binomial(_binomial(x, "lat"), "lon").where(x.notnull())


def anomalies(key):
    """{kind: (flux, d2y2)} anomalies of YEARS against 1991-2020, and the below-ground mask."""
    with xr.open_dataset(FILE) as ds:
        ds = ds.load()
    clim = ds.sel(year=slice(*p2.CLIM_PERIOD)).mean("year")
    out = {}
    for kind in KINDS:
        v = f"{key}_{kind}"
        flux = (ds[v] - clim[v]).sel(year=YEARS)
        d2 = (ds[f"d2y2_{v}"] - clim[f"d2y2_{v}"]).sel(year=YEARS) * D2_SCALE
        out[kind] = (flux, d2)
    # not computed: below ground, and the latitude rows next to it (no centred difference there)
    missing = out["tr"][1].isnull().all("year") | out["st"][1].isnull().all("year")
    return out, missing


def figure(an, mask, temp):
    key, sym, temp_long, suffix = TEMPS[temp]
    vz.use_style()
    rows = ["composite", *YEARS]
    cmap = vz.anomaly_cmap()
    pick = lambda x, label: x.mean("year") if label == "composite" else x.sel(year=label)

    scale = {}
    for kind, (flux, d2) in an.items():
        d2s = smooth(d2)
        v98 = max(float(np.nanpercentile(np.abs(fig29.in_view(pick(d2s, r)).values), 98)) for r in rows)
        vmax = nice(v98)
        fmax = max(float(np.abs(fig29.in_view(pick(flux, r))).max()) for r in rows)
        step = next(s for s in FLUX_STEPS if fmax / s <= 7)
        fl = [v for v in np.arange(-step * np.ceil(fmax / step), fmax + step, step) if v != 0]
        agree = (np.sign(d2s) == np.sign(d2s.isel(year=0))).all("year") & d2s.notnull().all("year")
        scale[kind] = dict(d2s=d2s, vmax=vmax, levels=np.linspace(-vmax, vmax, 21), step=step,
                           fl=fl, agree=agree)

    events = ", ".join(map(str, YEARS[:-1])) + f" and {YEARS[-1]}"
    st, tr = scale["st"], scale["tr"]
    if temp == "theta":
        reading = ("so by thermal wind red marks where the eddies sharpen the westerly shear, blue "
                   "where they relax it")
    else:
        reading = ("so red marks where the eddies sharpen the meridional θₑ (moist static energy) "
                   "gradient, blue where they relax it; only its dry part, θ, sets the westerly shear "
                   "by thermal wind")
    caption = (
        f"Shading: second meridional derivative ∂²(v{sym})/∂y² (y = aφ) of the JJA mean eddy heat "
        f"flux at 850 hPa, with {sym} the {temp_long}; anomaly against 1991–2020, in K m s⁻¹ per "
        "(1000 km)², smoothed for display by a 1-4-6-4-1 filter in latitude and longitude. "
        "Contours: the flux anomaly "
        f"itself, every {tr['step']:g} (transient) and {st['step']:g} K m s⁻¹ (stationary), negative "
        "dashed, zero omitted. Left: transient eddies, v′ and "
        f"{sym}′ the daily means band-passed to 2–10 days by a 61-weight Lanczos filter over "
        f"May–September. Right: stationary eddies, v* and {sym}* the departures of the "
        f"{ed.RUN_WINDOW}-day centred running mean from its zonal mean around the whole latitude "
        "circle; this includes zonally asymmetric flow that varies slower than a month within the "
        "summer. The flux convergence alone changes the meridional gradient by "
        f"∂/∂t (∂{sym}/∂y) = −∂²(v{sym})/∂y², {reading}. As "
        "liuquan18/NAO_eddy_mean_flow_feedback (7second_derivative_heat.py). Grey: 850 hPa below "
        "ground (1991–2020 JJA surface pressure under 850 hPa) or one row next to it, not "
        "computed. (a, b) Composite of "
        f"JJA {events}, the observed summers at or above 90% of the MPI-GE summers of their "
        "10-year window in heatwave days (Fig. 25 a); dots: all three summers have an anomaly of "
        "the same sign (by chance on a quarter of the map). (c–h) The single summers. Dashed box: "
        f"heatwave days, {hw.MEAN_BOX_LABEL}. ERA5 daily means on a 1° grid; 1947 is less "
        "certain (upper air constrained mainly by surface observations).")
    text = textwrap.fill(caption, fig22.CAPTION_WIDTH)
    caption_in = fig22.CAPTION_HEAD_IN + fig22.LINE_IN * (text.count("\n") + 1)

    nrow, ncol = len(rows), len(KINDS)
    width = fig18.FIG_SIZE[0]
    panel_w = (width - 0.75) / ncol
    panel_h = panel_w / vz.panel_aspect()
    row_in = panel_h + 0.3
    cbar_in = 0.85
    top = 0.995
    height = (caption_in + cbar_in + nrow * row_in + 0.1) / top
    fig = plt.figure(figsize=(width, height))
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(nrow, ncol, left=0.06, right=0.985, top=top,
                          bottom=(caption_in + cbar_in) / height, hspace=0.3, wspace=0.08)
    pc = ccrs.PlateCarree()

    letters = iter("abcdefgh")
    ims, bottom_axes = {}, {}
    for r, label in enumerate(rows):
        for c, (kind, kind_title) in enumerate(KINDS.items()):
            s = scale[kind]
            flux = pick(an[kind][0], label)
            d2 = pick(s["d2s"], label)
            ax = fig.add_subplot(gs[r, c], projection=vz.map_projection())
            ims[kind] = vz.draw_map(ax, d2, s["levels"], cmap, labels_bottom=r == nrow - 1,
                                    labels_left=c == 0, land=False)
            ax.pcolormesh(mask.lon, mask.lat, np.where(mask.values == 1, 1.0, np.nan),
                          cmap=ListedColormap([vz.LAND]), shading="nearest", transform=pc,
                          zorder=2, rasterized=True)
            cs = ax.contour(flux.lon, flux.lat, flux.values, levels=s["fl"], colors=vz.INK,
                            linewidths=0.7, linestyles=["--" if v < 0 else "-" for v in s["fl"]],
                            transform=pc, zorder=5)
            ax.clabel(cs, fmt="%g", fontsize=5.5, inline_spacing=1, zorder=5.5)
            if label == "composite":
                a = s["agree"].isel(lat=slice(None, None, STIPPLE), lon=slice(None, None, STIPPLE))
                lon2, lat2 = np.meshgrid(a.lon, a.lat)
                ax.scatter(lon2[a.values], lat2[a.values], s=1.2, c=vz.INK, marker=".",
                           linewidths=0, transform=pc, zorder=4.5)
                title = f"{kind_title}: composite"
                vz.panel_tag(ax, f"n = {len(YEARS)}: " + ", ".join(map(str, YEARS)), loc="lower left")
            else:
                title = f"{kind_title}: JJA {label}"
            vz.draw_box(ax, hw.MEAN_BOX, lw=0.9, color=vz.INK_SOFT)
            ax.set_title(f"({next(letters)}) {title}", loc="left", fontsize=fig18.FS,
                         color=vz.INK, pad=3)
            bottom_axes[kind] = ax

    for kind, ax in bottom_axes.items():
        box = ax.get_position()
        cax = fig.add_axes([box.x0 + 0.1 * box.width, (caption_in + 0.42) / height,
                            0.8 * box.width, 0.1 / height])
        vmax = scale[kind]["vmax"]
        cb = fig.colorbar(ims[kind], cax=cax, orientation="horizontal", extend="both",
                          ticks=np.linspace(-vmax, vmax, 5))
        cb.set_label(f"∂²(v{sym})/∂y² anomaly, {'transient' if kind == 'tr' else 'stationary'} "
                     "(K m s⁻¹ (1000 km)⁻²)", fontsize=fig18.FS - 0.5, color=vz.INK_SOFT)
        cb.ax.tick_params(labelsize=fig18.FS - 0.5)

    head = (f"Second meridional derivative of the 850 hPa eddy heat flux v{sym} (shading) and the "
            "flux (contours) in the observed heatwave summers")
    fig.text(0.012, (caption_in - 0.04) / height, head, ha="left", va="top",
             fontsize=fig18.FS, fontweight="bold", color=vz.INK)
    fig.text(0.012, (caption_in - fig22.CAPTION_HEAD_IN) / height, text, ha="left",
             va="top", fontsize=fig18.FS, color=vz.INK, linespacing=1.45)
    out = p2.FIG_DIR / f"fig31_era5_vth850_d2y2_composite_hwd{suffix}.png"
    fig.savefig(out, dpi=300, facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), facecolor="white")
    print(f"wrote {out}")
    for kind, s in scale.items():
        print(f"  {kind}: d2y2 ±{s['vmax']:g} K m/s (1000 km)-2, flux every {s['step']:g} K m/s")


def main():
    temp = sys.argv[1] if len(sys.argv) > 1 else "theta"
    if temp not in TEMPS:
        raise SystemExit(f"usage: {Path(__file__).name} [theta|etheta]")
    key = TEMPS[temp][0]
    an, mask = anomalies(key)
    figure(an, mask, temp)
    print(f"box means of the anomalies ({key}): flux K m/s / d2y2 K m/s (1000 km)-2, unsmoothed")
    for kind in KINDS:
        flux, d2 = an[kind]
        for name, box in fig29.BOXES.items():
            f = fig29.box_mean(flux, box).values
            d = fig29.box_mean(d2, box).values
            cells = "  ".join(f"{y}: {a:+6.2f} / {b:+6.2f}" for y, a, b in zip(YEARS, f, d))
            print(f"  {kind} {name:4s} {cells}   composite: {f.mean():+6.2f} / {d.mean():+6.2f}")


if __name__ == "__main__":
    main()
