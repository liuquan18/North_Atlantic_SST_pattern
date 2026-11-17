#!/bin/bash
#SBATCH --job-name=na2026_sstc
#SBATCH --output=/work/mh0033/m300883/North_Atlantic_SST_pattern/logs/sst_clim.%j.out
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=0
#SBATCH --time=01:30:00
#SBATCH --account=mh0033
#
# The CLIM_START-CLIM_END (1991-2020) JJA mean SST (degC) of every dataset of
# fig 31, on the 0.25 deg grid of the anomaly files (GRID_NA025). The anomaly
# files of 01-05 hold JJA mean minus exactly this climatology, so the absolute
# JJA SST over any seasons is this field plus the mean anomaly over them; the
# climatology map of fig31_sst_precip_regression.py builds it that way. Each
# dataset is remapped as its anomaly pipeline does (same masks and gencon
# weights; conservative remapping with a static mask is linear in the data).
#
#   ERA5    monthly var34 (K -> degC), 1991-2020
#   MPI-GE  Omon/tos, all 50 members (historical 1991-2014 + ssp245 2015-2020)
#   ICON-EPOC epoc2_020 and the control epoc2_010: `to`, top level, static
#           land mask (land written as 0.0), grid 0045 attached; months picked
#           by their END stamp (_<YYYY(MM+1)>01T000000Z = month MM). The
#           regional monthly fields of 03_epoc_icon.sh are reused where still
#           on scratch.
#   EERIE   r1 only: CMOR Omon/tos (0.25 deg). r2 / r3 need the raw-run
#           extraction of 04_eerie.sh, and r1 suffices for the contours.
#   MPI-ER  r2 only (ER3, the member of the fig 31 panels): mpiom `tos`.
#
# Output: ${OUT_BASE}/<dataset>_jja_sst_clim_na025.nc, variable sst_clim (degC),
# ERA5 (lat, lon), the models (member, lat, lon).

set -euo pipefail
SCRIPTS=${NA2026_SCRIPTS:-/work/mh0033/m300883/North_Atlantic_SST_pattern/scripts}
source "${SCRIPTS}/config.sh"
module load cdo/2.5.0-gcc-11.2.0 parallel 2>/dev/null || true

export WORK=${WORK_BASE}/sst_clim
mkdir -p "${WORK}"/{mpige,epoc,mpier} "${PROJECT_ROOT}/logs"
JOBS=${JOBS:-24}
YEARS=$(seq "$CLIM_START" "$CLIM_END")

echo "=== 1/6 ERA5 ==="
if [ ! -s "${WORK}/era5.nc" ]; then
    files=$(for y in $YEARS; do echo /pool/data/ERA5/E5/sf/an/1M/034/E5sf00_1M_${y}_034.grb; done)
    cdo -s -O -f nc -subc,273.15 -timmean -setgridtype,regular -selmon,6/8 -mergetime $files \
        "${WORK}/era5_native.nc"
    cdo -s gencon,"$GRID_NA025" "${WORK}/era5_native.nc" "${WORK}/wgt_era5.nc"
    cdo -s -O -remap,"$GRID_NA025","${WORK}/wgt_era5.nc" "${WORK}/era5_native.nc" "${WORK}/era5.nc"
fi

echo "=== 2/6 MPI-GE, 50 members ==="
export WGT_GE=${WORK}/wgt_mpige.nc
GE_HIST=/pool/data/CMIP6/data/CMIP/MPI-M/MPI-ESM1-2-LR/historical
[ -s "$WGT_GE" ] || cdo -s gencon,"$GRID_NA025" -seltimestep,1 \
    $(ls ${GE_HIST}/r1i1p1f1/Omon/tos/gn/v*/tos_*_185001-186912.nc) "$WGT_GE"
mpige_member() {
    mem=r$1i1p1f1
    out=${WORK}/mpige/r$1.nc
    [ -s "$out" ] && return 0
    files=$(ls /pool/data/CMIP6/data/CMIP/MPI-M/MPI-ESM1-2-LR/historical/${mem}/Omon/tos/gn/v*/tos_*_{199001-200912,201001-201412}.nc \
               /pool/data/CMIP6/data/ScenarioMIP/MPI-M/MPI-ESM1-2-LR/ssp245/${mem}/Omon/tos/gn/v*/tos_*_201501-203412.nc)
    cdo -s -O -remap,"$GRID_NA025","$WGT_GE" -timmean -selyear,${CLIM_START}/${CLIM_END} \
        -selmon,6/8 -mergetime $files "$out"
}
export -f mpige_member
parallel -j 25 mpige_member ::: $(seq 1 50)

echo "=== 3/6 ICON-EPOC, transient and control ==="
export ICON_OCE_GRID=/pool/data/ICON/grids/public/mpim/0045/icon_grid_0045_R02B09_O.nc
export EPOC_WORK=${WORK_BASE}/epoc    # masks, weights and monthly fields of 03_epoc_icon.sh
mkdir -p "$EPOC_WORK"
declare -A EXP_DIR=(
  [epoc2_010]=/work/bm1313/b383127/epoc-icon-2024.10/experiments/epoc2_010/work
  [epoc2_020]=/work/bm1313/b383127/epoc-icon-2024.10_aerosols/experiments/epoc2_020/work
)
epoc_month() {
    exp=$1; src=$2; ym=$3
    cached=${EPOC_WORK}/reg_${NA025_ID}/${exp}_${ym}.nc
    out=${WORK}/epoc/${exp}_${ym}.nc
    [ -s "$cached" ] || [ -s "$out" ] && return 0
    # the month's mean is stamped with the first day of the next month
    stamp=$(date -u -d "${ym:0:4}-${ym:4:2}-01 +1 month" +%Y%m%d)
    f=$(ls ${src}/run_*/${exp}_oce_2d_1mth_mean_${stamp}T000000Z.nc)
    cdo -s -O -remap,"$GRID_NA025","${EPOC_WORK}/wgt_${exp}_to_na025_${NA025_ID}.nc" \
        -setgrid,"$ICON_OCE_GRID" -ifthen "${EPOC_WORK}/landmask_${exp}.nc" \
        -sellevidx,1 -selname,to "$f" "$out"
}
export -f epoc_month
for exp in epoc2_020 epoc2_010; do
    [ -s "${WORK}/${exp}.nc" ] && continue
    src=${EXP_DIR[$exp]}
    MASK=${EPOC_WORK}/landmask_${exp}.nc
    WGT=${EPOC_WORK}/wgt_${exp}_to_na025_${NA025_ID}.nc
    ref=$(ls ${src}/run_*/${exp}_oce_2d_1mth_mean_20000701T000000Z.nc)
    [ -s "$MASK" ] || cdo -s -O -gtc,-100 -setctomiss,0 -sellevidx,1 -selname,to "$ref" "$MASK"
    [ -s "$WGT" ] || cdo -s gencon,"$GRID_NA025" -setgrid,"$ICON_OCE_GRID" -ifthen "$MASK" \
        -sellevidx,1 -selname,to "$ref" "$WGT"
    months=$(for y in $YEARS; do echo ${y}06 ${y}07 ${y}08; done)
    parallel -j "$JOBS" epoc_month "$exp" "$src" {} ::: $months
    files=$(for ym in $months; do
        c=${EPOC_WORK}/reg_${NA025_ID}/${exp}_${ym}.nc
        [ -s "$c" ] && echo "$c" || echo "${WORK}/epoc/${exp}_${ym}.nc"
    done)
    [ "$(echo "$files" | wc -w)" -eq 90 ] || { echo "ERROR: ${exp} lacks months" >&2; exit 1; }
    # single-step files with differing time axes: ensmean, not mergetime + timmean
    cdo -s -O ensmean $files "${WORK}/${exp}.nc"
done

echo "=== 4/6 EERIE r1 ==="
if [ ! -s "${WORK}/eerie_r1.nc" ]; then
    CMOR=/work/bm1344/DKRZ/CMOR/EERIE/HighResMIP/MPI-M/ICON-ESM-ER
    files=$(for y in $YEARS; do
        ls ${CMOR}/{hist-1950,highres-future-ssp245}/r1i1p1f1/Omon/tos/gr/v20240618/tos_*_${y}01-${y}12.nc 2>/dev/null || true
    done)
    [ "$(echo "$files" | wc -w)" -eq 30 ] || { echo "ERROR: EERIE r1 tos incomplete" >&2; exit 1; }
    cdo -s -O -timmean -selmon,6/8 -mergetime $files "${WORK}/eerie_r1_native.nc"
    cdo -s gencon,"$GRID_NA025" "${WORK}/eerie_r1_native.nc" "${WORK}/wgt_eerie.nc"
    cdo -s -O -remap,"$GRID_NA025","${WORK}/wgt_eerie.nc" "${WORK}/eerie_r1_native.nc" \
        "${WORK}/eerie_r1.nc"
fi

echo "=== 5/6 MPI-ER r2 (ER3) ==="
if [ ! -s "${WORK}/mpier_r2.nc" ]; then
    ER=/work/uo0122/u241089/MPIESM
    export WGT_ER=${WORK}/wgt_mpier.nc
    [ -s "$WGT_ER" ] || cdo -s gencon,"$GRID_NA025" -seltimestep,1 -selname,tos \
        ${ER}/ER-hist/outdata/mpiom/ER-hist_mpiom_data_2d_mm_19500101_19501231.nc "$WGT_ER"
    files=$(for y in $YEARS; do
        ls ${ER}/ER3-{hist,ssp585}/outdata/mpiom/ER3-*_mpiom_data_2d_mm_${y}0101_${y}1231.nc 2>/dev/null || true
    done)
    [ "$(echo "$files" | wc -w)" -eq 30 ] || { echo "ERROR: ER3 tos incomplete" >&2; exit 1; }
    er_year() {
        out=${WORK}/mpier/$(basename "$1")
        [ -s "$out" ] || cdo -s -O -remap,"$GRID_NA025","$WGT_ER" -timmean -selmon,6/8 \
            -selname,tos "$1" "$out"
    }
    export -f er_year
    parallel -j 15 er_year ::: $files
    # 30 JJA means of 3 months each: their mean is the mean of the 90 months
    cdo -s -O ensmean ${WORK}/mpier/ER3-*.nc "${WORK}/mpier_r2.nc"
fi

echo "=== 6/6 write ==="
activate_python
WORK=$WORK OUT=$OUT_BASE python3 - <<'PYEOF'
import os
import xarray as xr

work, out = os.environ["WORK"], os.environ["OUT"]


def field(f):
    with xr.open_dataset(f) as ds:
        # the SST variable (var34 / tos / to), not time_bnds or lat_bnds
        name = [v for v in ds.data_vars if {"lat", "lon"} <= set(ds[v].dims)][0]
        return ds[name].squeeze(drop=True).load().astype("float32")


def write(da, stem):
    da = da.rename("sst_clim").assign_attrs(units="degC",
                                            long_name="JJA mean SST, 1991-2020")
    da.to_dataset().to_netcdf(f"{out}/{stem}_jja_sst_clim_na025.nc")
    print(f"  {stem} {dict(da.sizes)} {float(da.min()):.1f}..{float(da.max()):.1f} degC")


write(field(f"{work}/era5.nc"), "era5")
write(xr.concat([field(f"{work}/mpige/r{m}.nc") for m in range(1, 51)], "member")
      .assign_coords(member=range(1, 51)), "mpige")
for exp in ("epoc2_020", "epoc2_010"):
    write(field(f"{work}/{exp}.nc").expand_dims(member=[1]), exp)
write(field(f"{work}/eerie_r1.nc").expand_dims(member=[1]), "eerie_hist_ssp245")
write(field(f"{work}/mpier_r2.nc").expand_dims(member=[2]), "mpier")
PYEOF
echo "=== done ==="
