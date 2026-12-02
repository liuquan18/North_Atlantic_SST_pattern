"""
Figure 47 -- ERA5 and the models of fig 46 in two scatters, each value the
composite mean averaged over days -2..+2 around the onsets of the regional
heatwaves (hw.ONSET_MAP_LAGS, the window of the maps of figs 45/46):

  (a) x  Z300 over EUR (p2.Z300_BOXES eur; MPI-GE Z250, EERIE r1 only, none for the
         EPOC control and sap0006)            y  SST over NAL (sea cells)
  (b) x  latent + sensible heat flux over p2.HF_BOX (ECMWF sign: more negative = more
         anomalous ocean heat loss)          y  precipitation over p2.PR_BOX

(Until 2026-12-01 the values were extremes of the curves over days -10..+10.)

Composites exactly as in figs 44-46: daily departures (anomaly minus each
summer's JJA mean), box means, onsets of the regional heatwaves (fig44.onsets_from),
members pooled. Error bars: 5-95% range of the extreme over N_BOOT bootstrap
resamples of the onsets (the extreme of each resampled mean curve). MPI-GE also as
its 50 single members (each from its own onsets, light cloud): the spread one
realisation of a run of that length can show. The lag of each extreme is printed
next to the point.

Data: ERA5 data/daily_anomaly/ (fig44.series), the models data/model_hw_composite/
(pre_process/21_model_daily_maps.sh).

Output: figures/regression_composite/fig47_hw_onset_flux_precip_extremes.png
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
fig44 = importlib.import_module("fig44_era5_hw_onset_composite")
fig46 = importlib.import_module("fig46_model_hw_days_onset")
mhc = importlib.import_module("model_hw_composite")
import src.heatwave as hw
import src.pattern_2026 as p2
import src.viz2026 as vz

OUT = fig36.OUT_DIR / "fig47_hw_onset_flux_precip_extremes.png"
N_BOOT = 1000
#: label offsets (points) and alignment where the default would overlap a neighbour
LABEL_OFFSET = {"sap0006": (-8, -22, "right"), "mpige": (8, -18, "left"),
                # (dataset, x quantity of the panel): where the default would overlap
                ("eerie", "z"): (8, -14, "left"), ("eeriectrl", "z"): (-8, 6, "right"),
                ("sap0006", "thf"): (8, 6, "left"),
                ("eerie", "thf"): (10, -8, "left"), ("eeriectrl", "thf"): (8, 4, "left"),
                ("epocctrl", "thf"): (-8, 4, "right")}
LAGS = fig44.LAGS
#: fig 46 dataset -> (viz2026 colour key, short label, control run)
STYLE = {
    "mpige": ("MPI-GE", "MPI-GE", False),
    "epoc": ("ICON-EPOC-hist", "ICON-EPOC hist", False),
    "epocctrl": ("ICON-EPOC-ctrl", "ICON-EPOC ctrl", True),
    "eerie": ("EERIE", "EERIE r1–r3", False),
    "eeriectrl": ("EERIE-ctrl", "EERIE ctrl", True),
    "sap0006": ("ICON-sap-ctrl", "ICON sap0006 ctrl", True),
}


#: days around onset averaged for every quantity (as the maps of figs 45/46)
MEAN_LAGS = hw.ONSET_MAP_LAGS
#: quantity -> (window key of fig 44, "min"/"max"/"mean", lag window) of the composite-mean curve
def metrics(lags=MEAN_LAGS):
    """quantity -> (window key, kind, lag window), all means over `lags`."""
    return {
        "z": ("z300", "mean", lags),       # Z300 over EUR: the European high
        "sst": ("sst", "mean", lags),      # SST over NAL
        "thf": ("thf", "mean", lags),      # heat flux over HF_BOX: ocean heat loss
        "pr": ("pr", "mean", lags),        # precipitation over PR_BOX
    }


METRICS = metrics()
#: (panel x, panel y) pairs, left to right
PANELS = [("z", "sst"), ("thf", "pr")]


def extremes(win, rng=None):
    """Per METRICS quantity the extreme of the mean curve within its lag window and the
    lag of it; with rng also the 5-95% range of the extreme over bootstrap resamples of
    the onsets. A quantity whose window key is missing or all NaN (no Z300) is skipped."""
    out = dict(n=len(win["thf"]))
    idx = rng.integers(0, out["n"], size=(N_BOOT, out["n"])) if rng is not None else None
    for q, (key, kind, (l0, l1)) in METRICS.items():
        if key not in win or np.all(np.isnan(win[key])):
            continue
        sel = (LAGS >= l0) & (LAGS <= l1)
        w = win[key][:, sel]
        f = {"min": np.nanmin, "max": np.nanmax, "mean": np.nanmean}[kind]
        m = np.nanmean(w, 0)
        out[q] = float(f(m))
        if kind != "mean":
            arg = np.nanargmin if kind == "min" else np.nanargmax
            out[f"{q}_lag"] = int(LAGS[sel][arg(m)])
        if idx is not None:
            out[f"{q}_ci"] = np.nanpercentile(f(np.nanmean(w[idx], 1), 1), [5, 95])
    return out


def model_windows(ds):
    with xr.open_dataset(mhc.out_file(ds)) as f:
        f = f.load()
    win, ons = fig46.pooled_windows(f, mhc.DATASETS[ds]["years"])
    members = []
    if f.sizes["member"] > 1:
        for m in f.member.values:
            w, _ = fig46.pooled_windows(f.sel(member=[m]), mhc.DATASETS[ds]["years"])
            members.append(extremes(w))
    return win, members


AXIS = {
    "z": "Z300 over EUR, mean of days {w} (gpm)",
    "sst": "SST over NAL, mean of days {w} (°C)",
    "thf": "heat flux, mean of days {w} (W m⁻²)\n← more ocean heat loss",
    "pr": "precipitation, mean of days {w} (mm day⁻¹)",
}
TITLE = {("z", "sst"): "(a) European high and SST over NAL",
         ("thf", "pr"): "(b) ocean heat loss and rain"}


def scatter_panel(ax, res, clouds, xq, yq, fs, lags=MEAN_LAGS):
    for m in clouds.get("mpige", []):
        if xq in m and yq in m:
            ax.scatter(m[xq], m[yq], s=9, color=vz.COLORS["MPI-GE"], alpha=0.25, lw=0, zorder=1)
    entries = [("era5", vz.COLORS["ERA5"], "ERA5", False)] + \
        [(ds, vz.COLORS[c], lab, ctrl) for ds, (c, lab, ctrl) in STYLE.items()]
    for k, color, label, ctrl in entries:
        r = res[k]
        if xq not in r or yq not in r:
            continue
        if k == "mpige" and xq == "z":
            label = "MPI-GE (Z250)"
        if k == "eerie" and xq == "z":
            label = "EERIE r1–r3 (Z300: r1)"
        ax.errorbar(r[xq], r[yq],
                    xerr=[[r[xq] - r[f"{xq}_ci"][0]], [r[f"{xq}_ci"][1] - r[xq]]],
                    yerr=[[r[yq] - r[f"{yq}_ci"][0]], [r[f"{yq}_ci"][1] - r[yq]]],
                    fmt="none", ecolor=color, elinewidth=0.9, alpha=0.7, zorder=2)
        ax.scatter(r[xq], r[yq], s=70 if k == "era5" else 48, zorder=4,
                   marker="*" if k == "era5" else "o",
                   facecolor="white" if ctrl else color, edgecolor=color, lw=1.4)
        dx, dy, ha = LABEL_OFFSET.get((k, xq), LABEL_OFFSET.get(k, (6, 4, "left")))
        when = (f"\n({r[f'{xq}_lag']:+d} d, {r[f'{yq}_lag']:+d} d)"
                if f"{xq}_lag" in r and f"{yq}_lag" in r else "")
        ax.annotate(f"{label}{when}", (r[xq], r[yq]),
                    xytext=(dx, dy), textcoords="offset points", fontsize=fs - 1.5, color=color,
                    ha=ha, zorder=5,
                    bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.8))
    ax.axhline(0, color=vz.INK_SOFT, lw=0.5, zorder=0)
    ax.axvline(0, color=vz.INK_SOFT, lw=0.5, zorder=0)
    ax.set_xlabel(AXIS[xq].format(w=lag_text(lags)), fontsize=fs)
    ax.set_ylabel(AXIS[yq].format(w=lag_text(lags)), fontsize=fs)
    ax.tick_params(labelsize=fs - 0.5)
    ax.set_title(TITLE[(xq, yq)], loc="left", fontsize=fs + 0.5, color=vz.INK, pad=3)


def lag_text(lags, sep="…"):
    return f"{lags[0]:+d}{sep}{lags[1]:+d}".replace("+0", "0").replace("-", "−")


def main(lags=MEAN_LAGS):
    global METRICS
    METRICS = metrics(lags)
    out = OUT if tuple(lags) == tuple(MEAN_LAGS) else \
        OUT.with_name(f"{OUT.stem}_days{lags[0]}_{lags[1]}.png")
    rng = np.random.default_rng(0)
    on = fig44.onsets()
    res = {"era5": extremes(fig44.windows(fig44.series(), on), rng)}
    clouds = {}
    for ds in STYLE:
        win, members = model_windows(ds)
        res[ds] = extremes(win, rng)
        if ds == "mpige":
            clouds[ds] = members
    for k, r in res.items():
        print(f"{k:10s} n={r['n']:5d}  " + "  ".join(
            f"{q} {r[q]:+.3g} ({r[q + '_ci'][0]:+.3g}..{r[q + '_ci'][1]:+.3g})"
            for q in METRICS if q in r))

    vz.use_style()
    fs = fig18.FS
    caption = (
        "Each point: one dataset's composite around the onsets of its regional heatwaves (≥ "
        f"{hw.BOX_FRACTION:.0%} of the land of {hw.MEAN_BOX_LABEL} in a heatwave, onset the first "
        "day of a run, June–August; Figs. 44–46), daily anomalies minus each summer's June–August "
        f"mean; each value is the composite mean averaged over days {lag_text(lags, ' to ')} around "
        "onset" + (" (as the maps of Figs. 45–46)." if tuple(lags) == tuple(MEAN_LAGS) else ".") + " (a) x: 300 hPa geopotential height over EUR "
        f"({p2.Z300_BOXES['eur']['detail']}), the European high; y: SST over NAL "
        f"({p2.DIPOLE_BOXES['nal']['detail']}, sea cells). MPI-GE: 250 hPa height (no daily 300 "
        "hPa); EERIE r1–r3: Z300 from r1 only; the ICON-EPOC control and sap0006 have no Z300 and "
        "are not in (a). (b) x: surface latent plus sensible heat flux over "
        f"{p2.HF_BOX['detail']} (ECMWF sign: further left, more anomalous ocean heat loss); y: "
        f"precipitation over {p2.PR_BOX['detail']}. Error bars: 5–95% range over {N_BOOT} "
        "bootstrap resamples of the onsets. Light dots: the 50 MPI-GE members, each from its own onsets, the spread a "
        "single realisation shows. Filled: observations and forced runs; open: control runs "
        "(constant forcing). Models: 1° grid, own heatwave thresholds (climatology and threshold "
        "over 1991–2020; control runs over all their model years); the ICON-EPOC control's "
        "heatwaves from daily mean temperature.")
    text = textwrap.fill(caption, fig22.CAPTION_WIDTH)
    caption_in = fig22.CAPTION_HEAD_IN + fig22.LINE_IN * (text.count("\n") + 1)
    panel_in, top_in, bottom_in = 3.4, 0.3, 0.7
    height = top_in + panel_in + bottom_in + caption_in
    fig, axes = plt.subplots(1, 2, figsize=(fig18.FIG_SIZE[0] * 1.25, height))
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.08, right=0.98, top=1 - top_in / height, wspace=0.3,
                        bottom=(caption_in + bottom_in) / height)
    for ax, (xq, yq) in zip(axes, PANELS):
        scatter_panel(ax, res, clouds, xq, yq, fs, lags)
    fig18.style_axes(list(axes))

    head = "Circulation, SST, heat loss and rain around heatwave onset: ERA5 and the models"
    fig.text(0.012, (caption_in - 0.04) / height, head, ha="left", va="top", fontsize=fs,
             fontweight="bold", color=vz.INK)
    fig.text(0.012, (caption_in - fig22.CAPTION_HEAD_IN) / height, text, ha="left", va="top",
             fontsize=fs, color=vz.INK, linespacing=1.45)
    fig36.OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), facecolor="white")
    print(f"wrote {out}")


if __name__ == "__main__":
    # optional window, e.g. "-2,0" (default hw.ONSET_MAP_LAGS, -2..+2); output suffix _days-2_0
    arg = next((a for a in sys.argv[1:] if "," in a), None)
    main(tuple(int(v) for v in arg.split(",")) if arg else MEAN_LAGS)
