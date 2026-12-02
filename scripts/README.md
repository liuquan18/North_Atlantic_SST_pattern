# scripts

Pipeline for the JJA 2026 North Atlantic + Mediterranean SST pattern study.
Methodology, data traps and results: [doc/pattern_2026.md](../doc/pattern_2026.md).

```
scripts/
├── config.sh          shared settings (region, climatology, paths, common grid, conda env)
├── run_analysis.sh    runs sst_pattern_correlation/ then plotting/ in order
├── european_heatwave/ daily Tmax -> JJA heatwave metrics -> data/heatwave/ (see its README)
├── pre_process/       cdo stages, submitted with sbatch; raw model/obs data -> data/sst_anomaly/
├── sst_pattern_correlation/  pattern correlation and region means -> data/sst_pattern_corr/
├── circulation/   summer NAO / EA from EOFs of JJA SLP -> data/circulation/
├── EKE/           2-10 day eddy kinetic energy at 500 hPa (ERA5) -> data/circulation/
├── baroclinicity/ Eady growth rate at 850 hPa (ERA5) -> data/circulation/
├── EP_flux/       EP flux divergence of the 2-10 day eddies at 300 hPa (ERA5) -> data/circulation/
├── heat_flux/     transient and stationary eddy heat flux at 850 hPa and d2/dy2 (ERA5) -> data/circulation/
└── plotting/          one script per figure -> figures/pattern_2026/
```

## pre_process/

Each stage reduces one dataset to `<ds>_jja_anom_na025.nc` and `<ds>_jja_gmsst.nc`
in `data/sst_anomaly/`. Stages 01–05 are independent and idempotent.

| script | dataset |
|---|---|
| `01_era5.sh` | ERA5 + ERA5T, 1940–2026 |
| `02_mpige.sh` | MPI-ESM1-2-LR grand ensemble, 50 members (calls `stack_mpige.py`) |
| `03_epoc_icon.sh` | km-scale ICON (EPOC), control + transient |
| `07_sap0006.sh` | ICON Sapphire 100-yr control sap0006 from its HEALPix zarr (SST + daily Tmax; `extract_sap0006.py`) |
| `04_eerie.sh` | EERIE ICON-ESM-ER, control + hist/ssp245 (3 members, stacked by `stack_eerie.py`) |
| `05_mpi_er.sh` | MPI-ESM1.2-ER, 3 realizations (calls `stack_mpi_er.py`) |
| `06_kmscale_zoom.sh` | native-resolution zoom fields for figure 5 (needs 01 and 03) |
| `10_model_zg.sh` | JJA Z300 anomalies of MPI-GE, ICON-EPOC, EERIE r1 and MPI-ER r2, 1991–2030, on the ERA5 Z300 1° grid (needs `ZLEVEL=300 09_era5_zg.sh`; `stack_zg.py`), for fig 25 |
| `12_epoc_ctrl_circ.sh` | JJA Z300 (from model levels, `zg_ml2pl.py`, checked against the transient's pressure-level output) and SLP of the EPOC control, 1990–2024, for fig 28 (needs `10`, `11`) |
| `11_slp.sh` | JJA mean SLP of ERA5 (1940–2026) and the 50 MPI-GE members (1935–2030), 2.5°, 20–80°N 90°W–40°E → `data/circulation/` (`stack_slp.py`), for `circulation/` |
| `13_era5_daily_pl.sh [eddy\|ep\|heat]` | `heat`: v, t and q at 850 hPa, May–Sep, 0–90°N on all longitudes (lon −180…179), to `era5_daily_pl_heat/`, and the 1991–2020 JJA surface pressure on that grid (`data/circulation/era5_jja_sp_clim_1deg_nh.nc`), for `heat_flux/`. `ep`: u 300, v 250/300/400 and t 200–500 hPa, May–Sep, to `era5_daily_pl_ep/`, for `EP_flux/`. Default `eddy`: ERA5 daily-mean u (500/700/850/925 hPa, May–Sep), v (500 hPa, May–Sep), t and z (700/850/925 hPa, JJA), 1940–2026, 1°, 100°W–60°E 10–80°N, on scratch (`era5_daily_pl/`); Sep 2026 from ERA5T; and the 1991–2020 JJA surface pressure (`data/circulation/era5_jja_sp_clim_1deg.nc`), for `EKE/` and `baroclinicity/` |
| `14_precip.sh` | JJA mean precipitation (mm/day) on a 1° grid (89.5°W–44.5°E, 15.5–69.5°N, cells on the 1° ocean mask of the SST box means) → `data/precip/<ds>_jja_pr_1deg.nc` (`stack_jja.py pr`): ERA5 1940–2026 (code 228), GPCP v2.3 1979–2025, MPI-GE 50 × 1940–2100, ICON-EPOC 1990–2026 and its control 1990–2024, ICON-EERIE r1–r3 1975–2030, MPI-ER r2 1950–2099 (ECHAM codes 142 + 143), for fig 31 |
| `15_ua300.sh` | JJA mean zonal wind at 300 hPa (m/s) on the grid of `14` → `data/circulation/<ds>_jja_ua300_1deg.nc` (`stack_jja.py ua300`): ERA5 1940–2026 (monthly code 131), MPI-GE 50 × 1940–2100 (`Amon/ua`, bilinear), ICON-EPOC 1990–2026 and its control 1990–2024 (monthly model-level `ua`, `pfull`, levels 50–66, log-pressure interpolation with `zg_ml2pl.py`), ICON-EERIE r1 1975–2030, MPI-ER r2 1950–2099 (ECHAM `Amon3d` code 131), for the jet contours of fig 31 |
| `16_sst_clim.sh` | 1991–2020 JJA mean SST (°C) on the 0.25° grid of the anomaly files, remapped as each anomaly pipeline does → `data/sst_anomaly/<ds>_jja_sst_clim_na025.nc`: ERA5, MPI-GE 50 members, ICON-EPOC and its control, ICON-EERIE r1, MPI-ER r2; absolute SST = this + the anomaly, for the climatology map of fig 31 |
| `17_era5_daily_indices.sh` | ERA5 daily indices, April–October 1940–2026 (2026-09/10 from ERA5T) → `data/precip/era5_daily_sst_precip_indices.nc` (`daily_indices.py`): the MED and NAL SST box means and MED − NAL (daily SST, code 034, on the route of `03_box_difference.py`) and precipitation over 30°W–0° and 0°–30°E, 40–60°N, with their difference east − west (daily total, code 228), for fig 34 |
| `18_model_daily_indices.sh <ds>` | the indices of 17 for the models with daily SST and precipitation, one SLURM job per dataset (`mpige`, `epoc`, `epocctrl`, `eerie`, `eeriectrl`, `sap0006`) → `data/precip/<stem>_daily_sst_precip_indices.nc`, dims (member, time), reduced by `model_daily_indices.py` with `daily_indices.py`'s functions: MPI-GE `Oday/tos` + `day/pr` (50 members, 1940–2026 and 2061–2100), ICON-EPOC `oce_2d_1d_mean` `to` + `atm_2d_1d_mean` `pr` (1990–2026; control 1990–2024), ICON-EERIE r1 and control CMOR `Oday`/`day` (1950–2050), r2/r3 DKRZ 0.25° daily remap (1975–2030), ICON Sapphire from the zarr store (`extract_sap0006.py daily`, 1961–2049); MPI-ER has no daily ocean output. For fig 35 |
| `19_era5_daily_anom.sh` | ERA5 daily anomaly **maps**, May–September 1940–2026, against the smoothed 1991–2020 calendar-day climatology (`src/daily_anomaly.py`: calendar-day mean, smoothed by a 31-day local quadratic fit — a running mean cuts the summer peak by ~3 gpm; only the seasonal cycle removed) → `data/daily_anomaly/`: `era5_sst_daily_anom_na025.nc` (SST, code 034; anomaly on the native N320 subset, then remapcon to `GRID_NA025`, because the daily land mask varies), `era5_z300_daily_anom_1deg.nc` and `era5_pr_daily_anom_1deg.nc` (code 129 at 300 hPa / g, code 228 ×1000; 1°, 10–80°N, 100°W–60°E, remapped first: fixed weights, no missing values, so remap and anomaly commute); each with `<var>_clim` (doy). Worker `daily_anom.py`. For fig 36 and lagged heatwave composites |
| `20_era5_daily_thf.sh` | ERA5 daily surface latent + sensible heat flux anomaly maps, the fourth variable of 19 on its recipe (May–September 1940–2026, 2026-09/10 ERA5T, smoothed 1991–2020 calendar-day climatology, 1° `GRID_D1`) → `data/daily_anomaly/era5_{thf,slhf}_daily_anom_1deg.nc`: `thf` = (SSHF 146 + SLHF 147) / 86400 W m⁻², `slhf` = SLHF 147 / 86400 alone, forecast stream daily totals, ECMWF sign (positive downward), remapped with 19's conservative weights before the anomaly (`daily_anom.py anom thf slhf`; each variable skipped once its output exists). A stage of its own so that it cannot trigger 19's SST rebuild; ~10 min on one node. Used, band-passed to 2–10 days (`src/daily_anomaly.synoptic`), by figs 38–39 |
| `21_model_daily_maps.sh <ds>` | daily model maps on ERA5's 1° `GRID_D1` (10–80°N, 100°W–60°E), May–Sep, for fig 46, one dataset per job (`mpige` 50 members 1940–2026, `epoc` 1990–2026, `epocctrl` 1990–2024, `eerie` r1–r3 1975–2020, `eeriectrl` 1950–2050, `sap0006` 1961–2049): SST, precipitation, latent + sensible heat flux (ECMWF sign: CMIP/CMOR fluxes ×−1, raw ICON already downward; asserted), Z300 (MPI-GE: Z250; none for `epocctrl`, `sap0006`; EERIE r1 only, control 2000–2025 only), into `${WORK_BASE}/model_maps/` (scratch); then `model_hw_composite.py` reduces each member to its sums over the heatwave days and over days −2…+2 around the onsets (`hw.onsets`) and its box-mean departure series → `data/model_hw_composite/<stem>.nc`. Needs `european_heatwave/10_heatwave_boxmean_models.sh` first for the reduction (`SKIP_REDUCE=1` extracts only). Sources and stamps as `18` |

## sst_pattern_correlation/

| script | output |
|---|---|
| `01_pattern_corr.py` | correlations (whole box and Atlantic / Mediterranean halves), best analogues, bootstrap → `sst_pattern_corr/` |
| `02_region_means.py` | area-mean JJA anomalies per region → `sst_pattern_corr/region_means.nc` |
| `03_box_difference.py` | box-difference index MED − NAL (30–45°N 0–30°E minus 35–55°N 50–20°W) → `sst_pattern_corr/box_difference.nc` |

## circulation/

| script | output |
|---|---|
| `01_nao_ea_eof.py` | EOFs of JJA SLP (ERA5 linearly detrended; MPI-GE ensemble mean removed, members pooled), 1940–2026: NAO = EOF1, EA = EOF2, standardised PCs, regression patterns, sign fixed by a box per mode → `data/circulation/nao_ea.nc` |
| `fig26_nao_ea_patterns.py` | NAO and EA patterns of ERA5 and MPI-GE, with the method box |
| `fig27_nao_ea_index_mpige.py` | as fig 22: ERA5 NAO and EA indices on the 1st–99th percentiles of the MPI-GE window, with the method box |

## EKE/ and baroclinicity/

Need `pre_process/13_era5_daily_pl.sh`. Physics in `src/eddy.py` (tests `test/test_eddy.py`).

| script | output |
|---|---|
| `EKE/01_era5_eke500.py` | JJA mean ½(u′² + v′²) at 500 hPa, u′ v′ band-passed 2–10 days (61-weight Lanczos over May–Sep) → `data/circulation/era5_jja_eke500_1deg.nc` |
| `baroclinicity/01_era5_egr850.py` | JJA mean of the daily maximum Eady growth rate 0.3098 \|f\| \|∂U/∂z\| / N at 850 hPa over the 925–700 hPa layer (as easyclimate `calc_eady_growth_rate`, used in liuquan18/NAO_eddy_mean_flow_feedback), with \|∂U/∂z\|, N and the share of days with N² ≤ 0; masked where 925 hPa is below ground → `data/circulation/era5_jja_egr850_1deg.nc` |

The figure is `heatwave_stat_ploting/fig29_era5_egr_eke_composite.py`. `EKE/run_eke_egr.sh` runs both scripts and the figure on a compute node: `jid=$(sbatch --parsable pre_process/13_era5_daily_pl.sh); sbatch --dependency=afterok:$jid EKE/run_eke_egr.sh`.

## EP_flux/

Needs `pre_process/13_era5_daily_pl.sh ep`. `run_epflux.sh` runs both steps on a compute node:
`jid=$(sbatch --parsable pre_process/13_era5_daily_pl.sh ep); sbatch --dependency=afterok:$jid EP_flux/run_epflux.sh`.

| script | output |
|---|---|
| `01_era5_epflux300.py` | JJA 3-D localized EP flux of the 2–10-day eddies at 300 hPa (Trenberth 1986), E = (½(v′² − u′²), −u′v′, f v′θ′/∂θ̄/∂p), and its divergence (m s⁻¹ day⁻¹) with the zonal, meridional and vertical terms kept apart (`div_x`, `div_y`, `div_p`; the last two are the `EP_flux()` of liuquan18/NAO_eddy_mean_flow_feedback) → `data/circulation/era5_jja_epflux300_1deg.nc` |

The figure is `heatwave_stat_ploting/fig30_era5_epflux_composite.py`.

## heat_flux/

Needs `pre_process/13_era5_daily_pl.sh heat`. As `script/1large_scale_flow/7second_derivative_heat.py` of liuquan18/NAO_eddy_mean_flow_feedback, for ERA5 summers. Physics in `src/eddy.py` (`running_mean`, `zonal_anomaly`, `d2dy2`, `equivalent_potential_temperature`). `run_heat_flux.sh` runs the calculation and both versions of the figure on a compute node:
`jid=$(sbatch --parsable pre_process/13_era5_daily_pl.sh heat); sbatch --dependency=afterok:$jid heat_flux/run_heat_flux.sh`.

| script | output |
|---|---|
| `01_era5_vth850.py` | JJA mean eddy heat flux at 850 hPa with θ and with θₑ = θ exp(L r / c_p T) (`vth850_*`, `vthe850_*`, K m s⁻¹) and its second meridional derivative ∂²/∂y², y = aφ (`d2y2_*`, K m⁻¹ s⁻¹), for transient eddies (`*_tr`: 2–10-day Lanczos band-pass over May–Sep) and stationary eddies (`*_st`: departure of the 30-day centred running mean from its zonal mean around the whole latitude circle). ∂²/∂y² is taken of the JJA-mean flux (linear, so equal to the reference's daily order; checked in the log). Masked, and left out of the zonal mean, where the 1991–2020 JJA surface pressure is under 850 hPa → `data/circulation/era5_jja_vth850_1deg.nc` |

The figure is `heatwave_stat_ploting/fig31_era5_vth850_d2y2_composite.py [theta|etheta]`.

## plotting/

`fig1_patterns_era5.py`, `fig1_patterns_simulations.py` … `fig7_event_composite.py`, one per figure. Figures 1–4 and 7 need
`sst_pattern_correlation/01`; figure 1 also needs `european_heatwave/` (its top row), figure 5 needs `pre_process/06`, figure 6 needs `sst_pattern_correlation/02`.

`fig1_sst_patterns.py` is the publication version of figure 1: SST patterns only, 2×2
(ERA5 JJA 2026 and the best analogue of MPI-ESM1.2-ER, EPOC and MPI-GE), panel letters
and no titles; it prints the caption lines for the panels.

`fig1_patterns_era5.py`, `fig1_patterns_simulations.py`, `fig1_sst_patterns.py`,
`fig1_heatwave_analogues.py` and `fig8_hwd_vs_corr.py` take an optional `atl` / `med` argument: the same figure with r scored
over that half of the box only (output suffix `_atl` / `_med`).

The 0.25° grid file, remap weights and cached regional remaps on scratch are
named after the latitude band (`NA025_ID` in `config.sh`), so changing
`LAT_S`/`LAT_N` forces them to be rebuilt; rerun stages 01–05 and 07 after such a change.

SLURM logs go to `logs/` at the project root.
