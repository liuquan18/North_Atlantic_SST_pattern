#!/bin/bash
#SBATCH --job-name=na2026_ua
#SBATCH --output=/work/mh0033/m300883/North_Atlantic_SST_pattern/logs/ua300.%j.out
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --account=mh0033
#
# JJA mean zonal wind at 300 hPa (m/s) on the 1 deg grid of the precipitation
# (14_precip.sh: 89.5W-44.5E, 15.5-69.5N), for the jet contours (climatology of
# u cos(lat)) on the maps of
# scripts/heatwave_stat_ploting/fig31_sst_precip_regression.py. Absolute JJA
# means per year and member; the climatology over the seasons of each panel is
# formed in the figure script.
#
#   ERA5    monthly u on pressure levels (code 131, E5/pl/an/1M, reduced
#           Gaussian), 1940-2026; a year whose archived file lacks JJA falls
#           back to the ERA5T file (ET/pl/an/1M).
#   MPI-GE  CMIP6 Amon/ua, 50 members, historical + ssp245, 1940-2100.
#           Bilinear: the T63 grid (1.9 deg) is coarser than the target, and
#           conservative remapping would leave blocks in the contours.
#   ICON-EPOC epoc2_020 (1990-2026) and the control epoc2_010 (1990-2024): the
#           control has no pressure-level output, so both runs take `ua` and
#           `pfull` from the monthly model-level stream atm_ml_1mth_mean on the
#           levels MLEVS around 300 hPa, interpolated in log pressure
#           (zg_ml2pl.py), as 12_epoc_ctrl_circ.sh does for Z300. Months picked
#           by their run_<YYYYMM> directory (files stamped at the month's end).
#   EERIE   r1 only: CMOR Amon/ua (0.25 deg), 1975-2030. r2 / r3 have no
#           upper-air output on /work after 1993 (see 10_model_zg.sh).
#   MPI-ER  r2 (ER3, hist + ssp585, 1950-2099): ECHAM Amon3d code 131.
#
# Output: data/circulation/<dataset>_jja_ua300_1deg.nc, variable ua300 (m/s):
# ERA5 (year, lat, lon), the models (member, year, lat, lon), from stack_jja.py.
# ~5 GB per cdo process while the ICON grid is attached: JOBS sets the parallelism.

set -euo pipefail
SCRIPTS=${NA2026_SCRIPTS:-/work/mh0033/m300883/North_Atlantic_SST_pattern/scripts}
source "${SCRIPTS}/config.sh"
module load cdo/2.5.0-gcc-11.2.0 parallel 2>/dev/null || true
activate_python

export LEV=300 V=ua300 MLEVS=50/66 SCRIPTS  # 21.4-31.3 kPa globally, July 2000
export WORK=${WORK_BASE}/${V}
export OUT_UA=${PROJECT_ROOT}/data/circulation
JOBS=${JOBS:-24}
mkdir -p "${WORK}"/{era5,mpige,epoc,epocctrl,eerie,mpier,ml} "$OUT_UA" "${PROJECT_ROOT}/logs"

# the grid of 14_precip.sh (PR_GRID), so the contours sit on the shaded field
export GRID=${WORK}/grid_1deg.txt
cat > "$GRID" <<GRIDEOF
gridtype  = lonlat
xsize     = 135
ysize     = 55
xfirst    = -89.5
xinc      = 1
yfirst    = 15.5
yinc      = 1
GRIDEOF
export ATTR="${V}@units=m/s"

echo "=== 1/6 ERA5 JJA u${LEV}, 1940-${REF_YEAR} ==="
era5_year() {
    year=$1
    out=${WORK}/era5/${V}_jja_${year}.nc
    [ -s "$out" ] && return 0
    src=/pool/data/ERA5/E5/pl/an/1M/131/E5pl00_1M_${year}_131.grb
    if [ ! -s "$src" ] || [ "$(cdo -s ntime -selmon,6/8 -sellevel,$((LEV * 100)) "$src")" -ne 3 ]; then
        src=/pool/data/ERA5/ET/pl/an/1M/131/ETpl00_1M_${year}_131.grb
    fi
    [ "$(cdo -s ntime -selmon,6/8 -sellevel,$((LEV * 100)) "$src")" -eq 3 ] \
        || { echo "ERROR: ${src} lacks JJA" >&2; return 1; }
    cdo -s -O -f nc -setattribute,${ATTR} -setname,${V} -timmean -remapcon,"$GRID" \
        -setgridtype,regular -sellevel,$((LEV * 100)) -selmon,6/8 "$src" "$out"
}
export -f era5_year
parallel -j 16 era5_year ::: $(seq 1940 "$REF_YEAR")
cdo -s -O -mergetime ${WORK}/era5/${V}_jja_*.nc "${WORK}/era5_jja_${V}.nc"

echo "=== 2/6 MPI-GE, 50 members, 1940-2100 ==="
mpige_member() {
    mem=r$1i1p1f1
    out=${WORK}/mpige/${V}_jja_r$1.nc
    [ -s "$out" ] && return 0
    files=""
    for exp in CMIP/MPI-M/MPI-ESM1-2-LR/historical ScenarioMIP/MPI-M/MPI-ESM1-2-LR/ssp245; do
        for f in /pool/data/CMIP6/data/${exp}/${mem}/Amon/ua/gn/v*/ua_*.nc; do
            span=${f##*_}; a=${span:0:4}; b=${span:7:4}
            [ "$b" -ge 1940 ] && [ "$a" -le 2100 ] && files="$files $f"
        done
    done
    cdo -s -O -setattribute,${ATTR} -setname,${V} -yearmean -remapbil,"$GRID" \
        -sellevel,$((LEV * 100)) -selyear,1940/2100 -selmon,6/8 -mergetime $files "$out"
}
export -f mpige_member
parallel -j 25 mpige_member ::: $(seq 1 50)

echo "=== 3/6 ICON-EPOC from model levels: transient 1990-${REF_YEAR}, control 1990-2024 ==="
export GRID_EPOC=/pool/data/ICON/grids/public/mpim/0054/icon_grid_0054_R02B08_G.nc
export WGT_EPOC=${WORK}/wgt_epoc_1deg.nc
EPOC=/work/bm1313/b383127/epoc-icon-2024.10_aerosols/experiments/epoc2_020/work
CTRL=/work/bm1313/b383127/epoc-icon-2024.10/experiments/epoc2_010/work
[ -s "$WGT_EPOC" ] || cdo -s gencon,"$GRID" -setgrid,"$GRID_EPOC" -sellevidx,57 -selname,ua \
    $(ls ${CTRL}/run_20000601T*/epoc2_010_atm_ml_1mth_mean_*.nc) "$WGT_EPOC"
ml_month() {
    exp=$1; src=$2; ym=$3
    out=${WORK}/ml/${exp}_${ym}.nc
    [ -s "$out" ] && return 0
    files=$(ls ${src}/run_${ym}01T*/${exp}_atm_ml_1mth_mean_*.nc)
    [ "$(echo "$files" | wc -w)" -eq 1 ] || { echo "ERROR: ${exp} ${ym}: $files" >&2; return 1; }
    cdo -s -O -remap,"$GRID","$WGT_EPOC" -setgrid,"$GRID_EPOC" -sellevidx,"$MLEVS" \
        -selname,ua,pfull "$files" "${out}.tmp"
    python3 "${SCRIPTS}/pre_process/zg_ml2pl.py" "${out}.tmp" "$out" "$LEV" ua
    rm -f "${out}.tmp"
}
export -f ml_month
months() { for y in $(seq "$1" "$2"); do echo ${y}06 ${y}07 ${y}08; done; }
parallel -j "$JOBS" ml_month epoc2_020 "$EPOC" {} ::: $(months 1990 "$REF_YEAR")
parallel -j "$JOBS" ml_month epoc2_010 "$CTRL" {} ::: $(months 1990 2024)
# only Jun/Jul/Aug in the merge, so yearmean == JJA mean
cdo -s -O -setattribute,${ATTR} -yearmean -mergetime ${WORK}/ml/epoc2_020_*.nc \
    "${WORK}/epoc/${V}_jja_r1.nc"
cdo -s -O -setattribute,${ATTR} -yearmean -mergetime ${WORK}/ml/epoc2_010_*.nc \
    "${WORK}/epocctrl/${V}_jja_r1.nc"

echo "=== 4/6 EERIE r1, 1975-2030 ==="
CMOR=/work/bm1344/DKRZ/CMOR/EERIE/HighResMIP/MPI-M/ICON-ESM-ER
if [ ! -s "${WORK}/eerie/${V}_jja_r1.nc" ]; then
    files=$(for y in $(seq 1975 2030); do
        ls ${CMOR}/{hist-1950,highres-future-ssp245}/r1i1p1f1/Amon/ua/gr/v20240618/ua_*_${y}01-${y}12.nc 2>/dev/null || true
    done)
    [ "$(echo "$files" | wc -w)" -eq 56 ] || { echo "ERROR: EERIE r1 Amon/ua incomplete" >&2; exit 1; }
    eerie_year() {
        cdo -s -O -timmean -remapcon,"$GRID" -sellevel,$((LEV * 100)) -selname,ua -selmon,6/8 \
            "$1" "${WORK}/eerie/tmp_$(basename "$1")"
    }
    export -f eerie_year
    parallel -j 20 eerie_year ::: $files
    cdo -s -O -setattribute,${ATTR} -setname,${V} -mergetime ${WORK}/eerie/tmp_*.nc \
        "${WORK}/eerie/${V}_jja_r1.nc"
    rm -f ${WORK}/eerie/tmp_*.nc
fi

echo "=== 5/6 MPI-ER r2 (ER3), 1950-2099 ==="
if [ ! -s "${WORK}/mpier/${V}_jja_r2.nc" ]; then
    ER=/work/uo0122/u241089/MPIESM
    files=$(for y in $(seq 1950 2099); do for m in 06 07 08; do
        ls ${ER}/ER3-{hist,ssp585}/outdata/echam6/Amon3d_ER3-hist_${y}${m}.grb 2>/dev/null || true
    done; done)
    [ "$(echo "$files" | wc -w)" -eq 450 ] || { echo "ERROR: ER3 Amon3d JJA incomplete" >&2; exit 1; }
    # -r: ECHAM's absolute time axis is not decoded by xarray
    cdo -s -O -r -f nc -setattribute,${ATTR} -setname,${V} -yearmean -remapcon,"$GRID" \
        -sellevel,$((LEV * 100)) -selcode,131 -mergetime $files "${WORK}/mpier/${V}_jja_r2.nc"
fi

echo "=== 6/6 stack ==="
python3 "${SCRIPTS}/pre_process/stack_jja.py" ${V}
echo "=== done ==="
