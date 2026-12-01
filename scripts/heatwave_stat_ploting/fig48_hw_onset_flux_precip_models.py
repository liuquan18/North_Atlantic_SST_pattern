"""
Figure 48 -- panels (e) and (f) of figs 45/46 for ERA5 and all models on one
page: the composite-mean latent + sensible heat flux over the heat flux box (a)
and precipitation over the precipitation box (b), days -10..+10 around the
onsets of the regional heatwaves. Only the mean lines (no bootstrap bands: see
figs 45-47 for the uncertainty), all solid; the control runs carry open markers.

Composites exactly as in figs 44-47 (fig44.windows on fig44.series for ERA5;
fig46.pooled_windows on data/model_hw_composite/ for the models, members pooled).

Output: figures/regression_composite/fig48_hw_onset_flux_precip_models.png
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
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pre_process"))
fig18 = importlib.import_module("fig18_era5_return_period_mpige")
fig22 = importlib.import_module("fig22_era5_hwd_corr_mpige")
fig36 = importlib.import_module("fig36_era5_jja_vs_hwday_composite")
fig37 = importlib.import_module("fig37_era5_hwday_timeline")
fig44 = importlib.import_module("fig44_era5_hw_onset_composite")
fig46 = importlib.import_module("fig46_model_hw_days_onset")
fig47 = importlib.import_module("fig47_hw_onset_flux_precip_extremes")
mhc = importlib.import_module("model_hw_composite")
import src.heatwave as hw
import src.pattern_2026 as p2
import src.viz2026 as vz

OUT = fig36.OUT_DIR / "fig48_hw_onset_flux_precip_models.png"
LAGS = fig44.LAGS
PANELS = [("thf", "latent + sensible heat flux, heat flux box", "W m⁻²"),
          ("pr", "precipitation, precipitation box", "mm day⁻¹")]


def curves():
    """{name: (label, colour, control, n onsets, {thf, pr} mean curves)}"""
    out = {}
    on = fig44.onsets()
    w = fig44.windows(fig44.series(), on)
    out["era5"] = ("ERA5", vz.COLORS["ERA5"], False, len(on),
                   {k: np.nanmean(w[k], 0) for k, *_ in PANELS})
    for ds, (ckey, label, ctrl) in fig47.STYLE.items():
        with xr.open_dataset(mhc.out_file(ds)) as f:
            f = f.load()
        w, ons = fig46.pooled_windows(f, mhc.DATASETS[ds]["years"])
        out[ds] = (label, vz.COLORS[ckey], ctrl, sum(len(o) for o in ons),
                   {k: np.nanmean(w[k], 0) for k, *_ in PANELS})
    return out


def main():
    cv = curves()
    for k, (label, _, _, n, c) in cv.items():
        print(f"{label:18s} n={n:5d}  thf min {np.nanmin(c['thf']):+6.2f} (day "
              f"{LAGS[np.nanargmin(c['thf'])]:+d})  pr max {np.nanmax(c['pr']):+.3f} (day "
              f"{LAGS[np.nanargmax(c['pr'])]:+d})")
    vz.use_style()
    fs = fig18.FS
    caption = (
        "Composite means around the onsets of the regional heatwaves (≥ "
        f"{hw.BOX_FRACTION:.0%} of the land of {hw.MEAN_BOX_LABEL} in a heatwave, onset the first "
        "day of a run, June–August), ERA5 and the models of Fig. 46, daily anomalies minus each "
        "summer's June–August mean. (a) Surface latent plus sensible heat flux over "
        f"{p2.HF_BOX['detail']}, ECMWF sign (below zero: anomalous ocean heat loss); (b) "
        f"precipitation over {p2.PR_BOX['detail']}. Means only, no uncertainty bands (Figs. "
        "45–47). Open circles: control runs (constant forcing). Number of onsets in the legend. "
        "Models: 1° grid, own heatwave thresholds (climatology and threshold over 1991–2020; "
        "control runs over all their model years); the ICON-EPOC control's heatwaves from daily "
        "mean temperature.")
    text = textwrap.fill(caption, fig22.CAPTION_WIDTH)
    caption_in = fig22.CAPTION_HEAD_IN + fig22.LINE_IN * (text.count("\n") + 1)
    panel_in, top_in, bottom_in = 2.8, 0.75, 0.55              # top: legend above the panels
    height = top_in + panel_in + bottom_in + caption_in
    fig, axes = plt.subplots(1, 2, figsize=(fig18.FIG_SIZE[0], height))
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.09, right=0.985, top=1 - top_in / height, wspace=0.3,
                        bottom=(caption_in + bottom_in) / height)
    for i, (ax, (var, title, unit)) in enumerate(zip(axes, PANELS)):
        for k, (label, color, ctrl, n, c) in cv.items():
            era = k == "era5"
            ax.plot(LAGS, c[var], color=color, lw=2.2 if era else 1.3, zorder=4 if era else 3,
                    marker="o" if ctrl else None, ms=3, mfc="white", mec=color, mew=0.9,
                    label=f"{label} ({n})")
        ax.axhline(0, color=vz.INK_SOFT, lw=0.6, zorder=0.5)
        ax.axvline(0, color=fig37.HW_RED, lw=0.9, ls="--", zorder=0.5)
        ax.set_xlim(LAGS[0], LAGS[-1])
        ax.set_xticks(np.arange(LAGS[0], LAGS[-1] + 1, 2))
        ax.set_xlabel("Days from heatwave onset", fontsize=fs)
        ax.set_ylabel(f"ocean loss  ←  {unit}  →  ocean gain" if var == "thf" else unit,
                      fontsize=fs)
        ax.tick_params(labelsize=fs - 0.5)
        ax.set_title(f"({'ab'[i]}) {title}", loc="left", fontsize=fs + 0.5, color=vz.INK, pad=3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=fs - 1,
               bbox_to_anchor=(0.5, 1 - 0.02 / height), columnspacing=1.2, handlelength=2.2)
    fig18.style_axes(list(axes))
    head = "Heat flux and rain around heatwave onset: ERA5 and the models"
    fig.text(0.012, (caption_in - 0.04) / height, head, ha="left", va="top", fontsize=fs,
             fontweight="bold", color=vz.INK)
    fig.text(0.012, (caption_in - fig22.CAPTION_HEAD_IN) / height, text, ha="left", va="top",
             fontsize=fs, color=vz.INK, linespacing=1.45)
    fig36.OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300, facecolor="white")
    fig.savefig(OUT.with_suffix(".pdf"), facecolor="white")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
