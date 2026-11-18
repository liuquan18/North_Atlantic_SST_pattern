# heatwave_statistics

How extreme and how rare the European heatwave summers of 2003 and 2026 were,
in ERA5 (1940–2026) and in the simulations. Methods and results:
[doc/heatwave_2026_stats.md](../../doc/heatwave_2026_stats.md). Extreme-value
code: `src/extremes.py` (tests `test/test_extremes.py`).

Needs `data/heatwave/` (from `european_heatwave/`, ERA5 from 1940) and
`data/sst_anomaly/*_jja_gmsst.nc` (from `pre_process/`); figs 22–23 also
`data/sst_pattern_corr/` (from `sst_pattern_correlation/`).

| script | output |
|---|---|
| `01_season_table.py` | `data/heatwave_stats/season_table.csv`: land-mean metrics + warming covariate per dataset/member/season |
| `02_statistics.py` | A: ERA5 nonstationary GEV variants (`era5_*.csv`); B: anomalies from the forced mean (`anomaly_exceedance.csv`, `season_anomalies.csv`); C: return periods in the simulations (`model_*.csv`, `reference_1991_2020.csv`) |
| `03_mpige_window_rp.py` | stationary GEV across the 50 MPI-GE members in a 10-year window around each ERA5 year (500 seasons); return period of each ERA5 summer in that climate (`mpige_window_gev.csv`, `era5_rp_in_mpige.csv`) |
| `04_txx_table.py` | `txx_table.csv`: TXx, the hottest day of JJA in land-mean daily Tmax over the box, and its anomaly from the dataset's own 1991–2020 mean (ERA5 1940–2026, MPI-GE 50 × 1850–2100; reads daily Tmax on scratch). `03_mpige_window_rp.py txx` then writes `*_txx.csv` |
| `05_mpige_window_rank.py` | as 03 without a fitted distribution or return periods: percentile rank (0–100%) of each ERA5 value among the 500 window summers, and the window's 50th / 90th / 99th percentiles (`mpige_window_rank*.csv`, `era5_rank_in_mpige*.csv`); argument `hwd` / `txx` |
| `fig13_era5_heatwave_extremes.py` | ERA5 record with fitted return levels; robustness matrix of 2003/2026 |
| `fig14_anomaly_distributions.py` | simulated vs observed anomalies, absolute and standardised |
| `fig15_return_levels.py` | return-level curves: ERA5 in three climates; simulations |
| `fig16_return_period_summary.py` | every return-period estimate of 2003 and 2026 |
| `fig18_era5_return_period_mpige.py` | (a) MPI-GE window return levels with ERA5 on top; (b) return period of each ERA5 summer vs year |
| `fig19_era5_txx_return_period_mpige.py` | the same three panels for TXx |
| `fig20_…_rank.py`, `fig21_…_rank.py` | figs 18 / 19 from the ranks (05) instead of the GEV, in two panels: (a) ERA5 on the window percentiles, (b) percentile rank of each ERA5 summer (50% line = MPI-GE median) |
| `fig22_era5_hwd_corr_mpige.py` | (a) as fig 20 (a); (b) the same for the SST pattern: ERA5 pattern correlation with JJA 2026 on the MPI-GE window percentiles and mean (reads `data/sst_pattern_corr/`); right column: box plots of both quantities for ERA5 (1991–2026) and ICON-EPOC, ICON-EERIE and MPI-ER (historical + scenario 1991–2030 where available); argument `eur`: row (c) is the EUR-box Z300 mean alone, output `_eur` |
| `fig22_boxdiff_mpige.py` | (a) the box-difference index MED − NAL (`box_difference.nc`, from `sst_pattern_correlation/03`; fig 22's former panel c) on the MPI-GE window percentiles and mean; (b) the Mediterranean and (c) the North Atlantic box mean alone, on one y axis, where the warming that cancels in (a) shows; right column as fig 22 |
| `fig22_circ_boxdiff_mpige.py` | as `fig22_boxdiff_mpige.py` for circulation (`z300` default, or `slp`): EUR − NAL and the two box means; Z300: the high and low centres `p2.Z300_BOXES` (35–55°N, 10°W–20°E minus 35–55°N, 50–20°W), also row (c) of fig 22; SLP: the heatwave box minus the North Atlantic box of the SST index |
| `fig23_epoc_hwd_corr_mpige.py` | as fig 22 (a, b), 1991–2030, with one line per higher-resolution run in place of ERA5: ICON-EPOC, ICON-EERIE r1–r3, MPI-ER r2–r3; MPI-GE windows computed from `season_table.csv`; no marked summers |
| `fig23_boxdiff_mpige.py` | as `fig22_boxdiff_mpige.py` with the same runs as fig 23: MED − NAL, Mediterranean and North Atlantic box means, 1991–2030 |
| `fig24_med_nal_correlation.py` | co-variability of the MED and NAL JJA SST box means, 1991–2030 (ERA5 also 1940–2026), linearly detrended: (a) correlation, (b) standard deviations, (c) var(MED − NAL) = σ²_MED + σ²_NAL − 2 cov; bars for ERA5 and the fig 23 runs, MPI-GE members as box plots / member means |
| `fig25_composite_maps.py` | SST pattern (box mean removed) + Z300 composite (with the argument `slp`: SLP, output `fig25_composite_maps_<index>_slp`) of the summers at or above the MPI-GE window 90th percentile, 1991–2030: (a) the ERA5 heatwave summers 1947, 2003 and 2026, (b) MPI-GE, then one map per fig 23 model, its realisations pooled; argument `hwd` (heatwave days) or `boxdiff` (MED − NAL; panel (a) marks the MED, NAL and EUR boxes), both without; needs `pre_process/10_model_zg.sh` |
| `fig29_era5_egr_eke_composite.py` | the ERA5 heatwave summers of fig 25 (a) (1947, 2003, 2026): (a) composite, (b–d) each summer; shading the JJA Eady growth rate anomaly at 850 hPa, contours the 2–10 day EKE anomaly at 500 hPa, both against 1991–2020; dots in (a) where all three summers agree in sign; prints NAL / EUR / heatwave-box means. Needs `EKE/01` and `baroclinicity/01` |
| `fig30_era5_epflux_composite.py` | as fig 29 for the EP flux of the 2–10-day eddies at 300 hPa: shading its divergence, arrows the horizontal flux, contours Z300 (box mean removed), all anomalies against 1991–2020; prints the zonal / meridional / vertical terms per box. Needs `EP_flux/01` |
| `fig31_era5_vth850_d2y2_composite.py [theta\|etheta]` | as fig 29 for the eddy heat flux at 850 hPa, 4 rows (composite, 1947, 2003, 2026) × 2 columns (transient 2–10-day \| stationary 30-day zonal-anomaly eddies): shading ∂²(vθ)/∂y² (1-4-6-4-1 filtered in lat and lon for display), contours the flux, both anomalies against 1991–2020; `etheta` for θₑ (output suffix `_etheta`); prints NAL / EUR / heatwave-box means. Needs `heat_flux/01` |
| `fig28_hwd_sst_blocking_regression.py` | pairwise regressions of heatwave days, MED − NAL and a blocking proxy: argument `slp` (default; heatwave-box mean, `data/circulation/`, `pre_process/11_slp.sh`) `z300` (box difference EUR − NAL, `p2.Z300_BOXES`, `pre_process/09/10`) or `z300eur` (EUR box alone), outputs `fig28_hwd_sst_<index>_regression*`, ERA5 / MPI-GE / MPI-ER r2 / ICON-EPOC / its control (`pre_process/12`) / ICON-EERIE, 1990–2026 (ERA5 also 1940–2026): scatter as is and `_detrended`, and `_bars` / `_bars_detrended` with the slopes and r (raw and detrended, same axes; the middle pair reversed, the blocking index on MED − NAL, as fig 31), also of MED − NAL on the SLP box difference EUR − NAL (`p2.Z300_BOXES`), with an extra MPI-GE 2061–2100 bar (`LATE`) |
| `fig31_sst_precip_regression.py` | JJA precipitation (proxy for latent heat release) on JJA SST: `_bars` / `_bars_detrended`, slope and r of NAL precip on NAL SST, MED precip on MED SST (both over the sea cells of the SST boxes), NAL and EUR precip on MED − NAL, per dataset as fig 28 plus GPCP v2.3 on ERA5 SST (1979–2025); `fig31_precip_on_sst_index_{slope,corr}_map{,_detrended}`, the slope and the correlation of precipitation with MED − NAL per grid point, one panel per bar, with Z300 regressed on (correlated with) the same index over the same seasons, detrended alike, as contours; `fig31_precip_sst_climatology_map`, mean JJA precipitation (shading) and SST (contours) over the same seasons; writes `data/precip/sst_precip_regression.csv`. Needs `pre_process/14_precip.sh`, `16_sst_clim.sh` and the Z300 of `10_model_zg.sh` / `12_epoc_ctrl_circ.sh` |
| `fig32_era5_precip_jet_composite.py` | as fig 29 for precipitation and the jet: the ERA5 heatwave summers of fig 25 (a) (1947, 2003, 2026), (a) composite, (b–d) each summer; shading the JJA precipitation anomaly against 1991–2020, contours u cos φ at 300 hPa of the summer (black) and of 1991–2020 (grey dashed); prints box means, GPCP vs ERA5 for 2003 and the jet latitude. Needs `pre_process/14_precip.sh` and `15_ua300.sh` |
| `run_statistics.sh` | all of the above; `sbatch run_statistics.sh` (~35 min on one node; the two 03 runs take most of it) |

`HWS_N_BOOT=20 python3 02_statistics.py` gives a quick test run.
