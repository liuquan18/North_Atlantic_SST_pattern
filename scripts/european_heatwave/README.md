# european_heatwave

European summer (JJA) heatwaves for the seasons shown in figure 1, using the
definition of Xu et al. (2026, *Nature Climate Change*,
doi:10.1038/s41558-026-02762-2, `.reference/s41558-026-02762-2.pdf`):

> at least three consecutive days on which the daily maximum temperature
> anomaly, relative to the multi-year mean for each calendar day, exceeds the
> calendar-day 90th-percentile threshold computed with a 15-day moving window.

| | paper | here |
|---|---|---|
| reference period (climatology and threshold) | 1979–2023 | **1991–2020**, each dataset its own |
| Tmax | daily max of hourly ERA5 2 m T | same for ERA5; model daily-max output |
| detection window | May–Sep (NH) | May–Sep; JJA metrics from the JJA days of those events |
| domain | global land | European land, 30–72°N, 15°W–45°E, 0.25° (ERA5 land-sea mask > 0.5); MPI-GE on its native T63 grid (land fraction > 50 %) |

The algorithm is in `src/heatwave.py` (tests: `test/test_heatwave.py`).

## Stages

| script | what |
|---|---|
| `hw_config.sh` | shared settings, common grid, land mask (sources `../config.sh`) |
| `01_era5_tmax.sh` | ERA5 hourly 2 m T (`E5/sf/an/1H/167`, ERA5T after 2026-07) → daily max, 1991–2026 |
| `02_epoc_tmax.sh` | EPOC `epoc2_020` `atm_2d_1d_max` `tas` (R02B08) → 0.25°, 1990–2026 |
| `06_eerie_ctrl_tmax.sh` | EERIE control `day/tasmax`, 1950–2050 |
| `07_epoc_tmean.sh` | EPOC daily MEAN T (control: Tmax only on tape; transient: for comparison) |
| `03_eerie_tmax.sh` | EERIE ICON-ESM-ER: r1 `day/tasmax` (`gr`) 1991–2050; r2, r3 raw `atm_2d_1d_max_remap025` 1991–2020 |
| `04_mpige_tmax.sh` | MPI-GE (MPI-ESM1-2-LR) CMIP6 `day/tasmax`, 50 members, historical + ssp245, 1850–2100, native grid |
| `08_mpi_er_tmax.sh` | MPI-ESM1.2-ER daily `t2max` (ECHAM `g3bid` stream, code 201) recalled from the tape archive (`atlas`), r2 and r3 (ER3, ER5), hist + ssp585, 1950–2099 → 0.25° |
| `05_heatwave_metrics.py` | heatwave detection → `data/heatwave/<ds>_heatwave_<eu025\|native>.nc`; takes dataset keys as arguments (default: all) |
| `09_heatwave_boxmean.py [key]` | daily **regional** heatwave days over `MEAN_BOX` (35–60°N, 10°W–30°E): share of its land area inside a grid-point heatwave (`frac`), `hw_day` = `frac` ≥ `hw.BOX_FRACTION` (20%), area-mean Tmax anomaly, May–Sep → `data/heatwave_boxmean/<ds>_heatwave_boxmean.nc`; events checked against 05's `hwd`. ERA5 only so far; needs 01's daily Tmax on scratch; any dataset key now: member datasets (EERIE r1–r3, MPI-GE r1–50 on the native T63 grid) get a `member` dimension; the models use every complete season of their Tmax (EERIE r2/r3 back to 1975), the hwd cross-check where the metrics file has the season |
| `10_heatwave_boxmean_models.sh <key…>` | runs `09` for several datasets in parallel on one compute node, e.g. `EERIE EERIE-ctrl MPI-GE ICON-sap-ctrl ICON-EPOC-hist ICON-EPOC-ctrl` for fig 46 |
| `run_heatwave.sh` | submits 01–04, then 05 once they finish |

01–04 are SLURM jobs, independent and idempotent. They write daily Tmax for
April–October to scratch (`/scratch/m/m300883/nalt2026/heatwave/<ds>/tmax_<year>.nc`;
MPI-GE: `mpige/tmax_r<member>.nc`).
April and October are only there so the 15-day window around 1 May and 30 Sep
is complete. If scratch has been purged, rerun them.

MPI-GE is kept on its native ~1.9° grid, cropped to Europe. Regridding
50 members × 251 years of daily fields to 0.25° would take ~440 GB of scratch
and would only interpolate a ~200 km model. Its metrics file therefore has
dims (member, year, lat, lon) on the T63 grid, with the model's own land mask
(`landmask_mpige_native.nc`). Each member is referenced to its own 1991–2020.

Output variables, per year: `hwd` (JJA heatwave days), `hwn` (events touching
JJA), `hwcum` (cumulative JJA heatwave anomaly, °C·day), `hwmax` (longest event
touching JJA), `hwpeak` (anomaly of the hottest JJA heatwave day), `hwexcess`
(excess heat above the threshold, °C·day, the Perkins-Kirkpatrick & Lewis 2020
cumulative-heat definition), `onset` (first heatwave day, May–Sep). Each file also stores
`threshold` and `climatology` per calendar day.

## Not covered

- **MPI-ESM1.2-ER r1 (ER)**: its daily atmosphere output was archived only
  from 2014 (1950–2013 as monthly means), so it has no 1991–2020 reference
  and is left out (`MEMBERS["MPI-ER"] = [2, 3]` in `src/heatwave.py`). r2 and
  r3 come from tape via `08_mpi_er_tmax.sh`; on disk
  (`/work/uo0122/u241089/MPIESM/*/outdata/echam6/`) there are monthly means only.
- **ERA5 2026-09-27**: missing from the ERA5T pool. It is treated as "not hot";
  this does not affect JJA.
