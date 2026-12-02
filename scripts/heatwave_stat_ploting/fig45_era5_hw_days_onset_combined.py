"""
Figure 45 -- fig 42 `all` and fig 44 `all znal` on one page: what the regional
heatwave days look like (top, maps) and how the box means evolve around the
heatwave onsets (bottom, lines), ERA5 1940-2026. Columns pair up:

           SST, Z300                    LH + SH heat flux          precipitation
  top      (a) fig 42 (a)               (b) fig 42 (b)             (c) fig 42 (c)
  bottom   (d) fig 44 (a), Z300 NAL too (e) fig 44 (b)             (f) fig 44 (c)

Nothing is recomputed differently: the panels are drawn by fig42.draw_maps and
fig44.draw_lines, from fig42.composites and fig44.series/windows, so this page
and the two single figures stay identical panel by panel. The line panels are
twice as tall as the maps (LINE_RATIO), so the curves are readable next to them.

Output: figures/regression_composite/fig45_era5_hw_days_onset_combined.png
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
fig42 = importlib.import_module("fig42_era5_hwday_departure_composite")
fig44 = importlib.import_module("fig44_era5_hw_onset_composite")
import src.heatwave as hw
import src.pattern_2026 as p2
import src.viz2026 as vz

OUT = fig36.OUT_DIR / "fig45_era5_hw_days_onset_combined.png"
#: height of the line panels relative to the maps (map height ~0.9 in)
LINE_RATIO = 2.0


def caption(n_days, n_years, n_on, n_on_years, sst_vmax, zstep, pr_vmax):
    return (
        f"ERA5, JJA {fig36.YEARS[0]}–{fig36.YEARS[1]}. Regional heatwave days: days on which at "
        f"least {hw.BOX_FRACTION:.0%} of the land of {hw.MEAN_BOX_LABEL} (dashed box) is inside a "
        "heatwave (≥ 3 days above the calendar-day 90th percentile of Tmax anomaly, 1991–2020, per "
        "grid point). All fields are daily anomalies against the smoothed 1991–2020 calendar-day "
        "climatology minus the June–August mean of those anomalies of their own summer "
        "(unfiltered), so each summer's interannual and trend signal is gone. Top (a–c): mean over "
        f"days {hw.ONSET_MAP_LAGS[0]:+d} to {hw.ONSET_MAP_LAGS[1]:+d} around the {n_on} heatwave "
        "onsets of the bottom row (each onset weighted equally). (a) SST shading "
        f"(±{sst_vmax:g} °C, saturating at coastal hot spots), 300 hPa geopotential height contours "
        f"every {zstep:g} gpm, negative dashed, zero omitted; (b) surface latent plus sensible heat "
        "flux, ECMWF sign, positive downward (red: the ocean gains heat or loses less); (c) "
        f"precipitation (ERA5 forecast precipitation; ±{pr_vmax:g} mm day⁻¹, saturating over "
        f"Europe). Green boxes: (a) NAL ({p2.DIPOLE_BOXES['nal']['detail']}) and EUR "
        f"({p2.Z300_BOXES['eur']['detail']}); (b) the heat flux box {p2.HF_BOX['detail']}; (c) "
        f"the precipitation box {p2.PR_BOX['detail']}. Bottom (d–f): box means over the green "
        f"boxes above, composited on the {n_on} heatwave onsets of June–August ({n_on_years} "
        "summers; onset: the first day of a run of heatwave days, runs found over May–September), "
        "days −10 to +10 (red dashed: onset). (d) SST over NAL (sea cells, left axis), Z300 over "
        "EUR and over NAL (right axis); (e) latent plus sensible heat flux over the heat flux box; "
        "(f) precipitation over the precipitation box. Thick lines: mean over the onsets; shading: "
        f"5–95% range of {fig44.N_BOOT} bootstrap resamples of the onsets. Before September 2007 "
        "ERA5 SST is monthly HadISST2 interpolated to days.")


def draw_page(maps, z, n_days, sst_vmax, zstep, win, on, text, head, out, zlabel="Z300",
              tag=None):
    """The page: maps (fig42.draw_maps) on top, lines (fig44.draw_lines, with the Z300 over
    NAL curve) below at LINE_RATIO times the map height, caption `text` (already wrapped).
    Shared with fig 46 (models: z None and zlabel None without Z300, zlabel Z250 for MPI-GE)."""
    vz.use_style()
    caption_in = fig22.CAPTION_HEAD_IN + fig22.LINE_IN * (text.count("\n") + 1)
    width = fig18.FIG_SIZE[0]
    # top row: maps sized from the panel width (fixed map aspect), as fig 42
    m_left, m_right, m_wspace = 0.045, 0.99, 0.06
    panel_w = width * (m_right - m_left) / (3 + 2 * m_wspace)
    map_in = panel_w / vz.panel_aspect()
    line_in = LINE_RATIO * map_in
    head_in, mid_in, bottom_in = 0.15, 0.95, caption_in + 0.6  # mid: colour bars + line titles
    height = head_in + map_in + mid_in + line_in + bottom_in
    fig = plt.figure(figsize=(width, height))
    fig.patch.set_facecolor("white")

    top = 1 - head_in / height
    gs_map = fig.add_gridspec(1, 3, left=m_left, right=m_right, top=top,
                              bottom=top - map_in / height, wspace=m_wspace)
    fig42.draw_maps(fig, [gs_map[0, c] for c in range(3)], maps, z, n_days, sst_vmax, zstep,
                    height, letters="abc", zlabel=zlabel, tag=tag)
    gs_line = fig.add_gridspec(1, 3, left=0.07, right=0.97, top=(bottom_in + line_in) / height,
                               bottom=bottom_in / height, wspace=0.85)
    axes = [fig.add_subplot(gs_line[0, c]) for c in range(3)]
    fig44.draw_lines(axes, win, on, True, znal=True, letters="def", zlabel=zlabel)

    fig.text(0.012, (caption_in - 0.04) / height, head, ha="left", va="top",
             fontsize=fig18.FS, fontweight="bold", color=vz.INK)
    fig.text(0.012, (caption_in - fig22.CAPTION_HEAD_IN) / height, text, ha="left", va="top",
             fontsize=fig18.FS, color=vz.INK, linespacing=1.45)
    fig36.OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)
    print(f"wrote {out}")


def main(fraction=hw.BOX_FRACTION):
    on = fig44.onsets()
    days = hw.onset_window_days(on)                    # maps: days -2..+2 around each onset
    maps, z = fig42.composites(days)
    sst_vmax, zstep = fig42.data_scales(maps["sst"], z)
    pr_vmax = fig42.pr_range(maps["pr"], fig42.PANELS["pr"][3])
    win = fig44.windows(fig44.series(), on)
    print(f"{len(days)} heatwave days, {len(on)} onsets")
    text = textwrap.fill(caption(len(days), days.year.nunique(), len(on), on.year.nunique(),
                                 sst_vmax, zstep, pr_vmax), fig22.CAPTION_WIDTH)
    head = (f"ERA5 regional heatwaves {fig36.YEARS[0]}–{fig36.YEARS[1]}: maps and evolution "
            "around heatwave onset")
    draw_page(maps, z, len(days), sst_vmax, zstep, win, on, text, head, OUT,
              tag=f"n = {len(on)} onsets, days {hw.ONSET_MAP_LAGS[0]:+d}…{hw.ONSET_MAP_LAGS[1]:+d}")


if __name__ == "__main__":
    main()
