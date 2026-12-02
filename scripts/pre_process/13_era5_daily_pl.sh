#!/bin/bash
#SBATCH --job-name=na2026_dpl
#SBATCH --output=/work/mh0033/m300883/North_Atlantic_SST_pattern/logs/era5_daily_pl.%j.out
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=0
#SBATCH --time=01:30:00
#SBATCH --account=mh0033
#
# ERA5 daily-mean pressure-level fields on a 1 deg grid over 100W-60E, 10-80N
# (heat: 0-90N, all longitudes), 1940-2026, in three sets (first argument,
# default `eddy`):
#
# eddy -> ${WORK_BASE}/era5_daily_pl/, for the synoptic EKE at 500 hPa
#         (scripts/EKE/) and the Eady growth rate at 850 hPa (scripts/baroclinicity/)
#   u (131)  500, 700, 850, 925 hPa   May-Sep  (May and Sep: buffer of the
#   v (132)  500 hPa                  May-Sep   2-10 day Lanczos filter)
#   t (130)  700, 850, 925 hPa        Jun-Aug
#   z (129)  700, 850, 925 hPa        Jun-Aug  (divided by g: gpm)
#   925 and 700 hPa are the levels either side of 850 hPa in CMIP6 plev19, on
#   which the reference Eady calculation (easyclimate calc_eady_growth_rate, a
#   centred difference over the level index) was run; taking them, and not
#   ERA5's 825 / 875 hPa, keeps the same 925-700 hPa layer.
#   Also the 1991-2020 JJA mean surface pressure (monthly, sf code 134) on the
#   same grid, data/circulation/era5_jja_sp_clim_1deg.nc, for masking where 925
#   hPa lies below ground.
#
# ep   -> ${WORK_BASE}/era5_daily_pl_ep/, for the EP flux divergence at 300 hPa
#         (scripts/EP_flux/)
#   u (131)  300 hPa                       May-Sep
#   v (132)  250, 300, 400 hPa             May-Sep
#   t (130)  200, 250, 300, 400, 500 hPa   May-Sep
#   250 and 400 hPa are the plev19 neighbours of 300 hPa (the vertical term);
#   200 and 500 hPa give the static stability at 250 and 400 hPa.
#
# heat -> ${WORK_BASE}/era5_daily_pl_heat/, for the transient and stationary
#         eddy heat flux at 850 hPa and its second meridional derivative
#         (scripts/heat_flux/)
#   v (132), t (130), q (133)  850 hPa  May-Sep, 0-90N, all longitudes
#   All longitudes because the stationary eddies are departures from the
#   zonal mean over the whole latitude circle. Also the 1991-2020 JJA mean
#   surface pressure on the same grid, data/circulation/
#   era5_jja_sp_clim_1deg_nh.nc, for masking where 850 hPa lies below ground.
#
# Source: the daily ERA5 stream /pool/data/ERA5/E5/pl/an/1D (reduced Gaussian
# N320, 37 levels, one ~1.2 GB GRIB file per variable and month, daily means
# stamped 11:30). It ends at 2026-08; September 2026, needed only as filter
# buffer for August, comes from the ERA5T daily stream (ET/pl/an/1D).
#
# Output: one netCDF per variable and month in the set's directory (scratch;
# rebuildable). Idempotent: existing files are kept.

set -euo pipefail
SCRIPTS=${NA2026_SCRIPTS:-/work/mh0033/m300883/North_Atlantic_SST_pattern/scripts}
source "${SCRIPTS}/config.sh"
module load cdo/2.5.0-gcc-11.2.0 2>/dev/null || true
module load parallel 2>/dev/null || true

SET=${1:-eddy}
case $SET in
    eddy) WORK=${WORK_BASE}/era5_daily_pl; VARS="u v t z"; BOX=-100,60,10,80 ;;
    ep)   WORK=${WORK_BASE}/era5_daily_pl_ep; VARS="u v t"; BOX=-100,60,10,80 ;;
    heat) WORK=${WORK_BASE}/era5_daily_pl_heat; VARS="v t q"; BOX=-180,180,0,90 ;;
    *) echo "unknown set '$SET' (eddy, ep or heat)" >&2; exit 1 ;;
esac
E5=/pool/data/ERA5/E5/pl/an/1D
ET=/pool/data/ERA5/ET/pl/an/1D
FIRST_YEAR=1940
for v in $VARS; do mkdir -p "${WORK}/${v}"; done
mkdir -p "${WORK_BASE}/era5_daily_pl" "${PROJECT_ROOT}/data/circulation"

echo "=== 1/4 remap weights N320 -> r360x180 (shared by both sets) ==="
W=${WORK_BASE}/era5_daily_pl/weights_n320_r360x180.nc
if [ ! -s "$W" ]; then
    cdo -s -O gencon,r360x180 -setgridtype,regular -seltimestep,1 -sellevel,50000 \
        "${E5}/131/E5pl00_1D_2000-01_131.grb" "$W"
fi

echo "=== 2/4 daily fields (${SET}), ${FIRST_YEAR}-${REF_YEAR} ==="
extract() {
    var=$1; code=$2; levs=$3; year=$4; mon=$5
    out="${WORK}/${var}/${var}_${year}-${mon}.nc"
    [ -s "$out" ] && return 0
    src="${E5}/${code}/E5pl00_1D_${year}-${mon}_${code}.grb"
    [ -f "$src" ] || src="${ET}/${code}/ETpl00_1D_${year}-${mon}_${code}.grb"
    scale=""
    [ "$var" = z ] && scale="-divc,9.80665"
    # -r: relative time axis; without it cdo writes some months (most from 1959
    # on) with an absolute "day as %Y%m%d.%f" axis that xarray does not decode
    cdo -s -r -O -f nc4 -z zip_1 -setname,${var} ${scale} -sellonlatbox,${BOX} \
        -remap,r360x180,"$W" -setgridtype,regular -sellevel,${levs} "$src" "${out}.tmp"
    mv "${out}.tmp" "$out"
}
# one line per file: variable, GRIB code, levels (Pa), year, month
specs() {
    for y in $(seq $FIRST_YEAR $REF_YEAR); do
        for m in 05 06 07 08 09; do
            if [ "$SET" = eddy ]; then
                echo "u 131 50000,70000,85000,92500 $y $m"
                echo "v 132 50000 $y $m"
            elif [ "$SET" = heat ]; then
                echo "v 132 85000 $y $m"
                echo "t 130 85000 $y $m"
                echo "q 133 85000 $y $m"
            else
                echo "u 131 30000 $y $m"
                echo "v 132 25000,30000,40000 $y $m"
                echo "t 130 20000,25000,30000,40000,50000 $y $m"
            fi
        done
        if [ "$SET" = eddy ]; then
            for m in 06 07 08; do
                echo "t 130 70000,85000,92500 $y $m"
                echo "z 129 70000,85000,92500 $y $m"
            done
        fi
    done
}
export -f extract
export WORK E5 ET BOX W
specs | parallel -j 24 --colsep ' ' --halt soon,fail=1 extract {1} {2} {3} {4} {5}

if [ "$SET" = eddy ]; then
    echo "=== 3/4 1991-2020 JJA mean surface pressure ==="
    SP=${PROJECT_ROOT}/data/circulation/era5_jja_sp_clim_1deg.nc
    if [ ! -s "$SP" ]; then
        files=$(for y in $(seq $CLIM_START $CLIM_END); do
            echo /pool/data/ERA5/E5/sf/an/1M/134/E5sf00_1M_${y}_134.grb; done)
        cdo -s -O -f nc -setname,sp -sellonlatbox,${BOX} -remapcon,r360x180 -setgridtype,regular \
            -timmean -selmon,6/8 -mergetime $files "$SP"
    fi
elif [ "$SET" = heat ]; then
    echo "=== 3/4 1991-2020 JJA mean surface pressure, 0-90N ==="
    SP=${PROJECT_ROOT}/data/circulation/era5_jja_sp_clim_1deg_nh.nc
    if [ ! -s "$SP" ]; then
        files=$(for y in $(seq $CLIM_START $CLIM_END); do
            echo /pool/data/ERA5/E5/sf/an/1M/134/E5sf00_1M_${y}_134.grb; done)
        cdo -s -O -f nc -setname,sp -sellonlatbox,${BOX} -remapcon,r360x180 -setgridtype,regular \
            -timmean -selmon,6/8 -mergetime $files "$SP"
    fi
fi

echo "=== 4/4 check ==="
bad=0
for y in $(seq $FIRST_YEAR $REF_YEAR); do
    for var in $VARS; do
        n=0
        for f in "${WORK}/${var}/${var}_${y}"-*.nc; do
            n=$((n + $(cdo -s ntime "$f")))
        done
        want=153; [ "$SET" = eddy ] && case $var in t|z) want=92;; esac
        [ "$n" -eq "$want" ] || { echo "ERROR: ${var} ${y}: ${n} days, want ${want}" >&2; bad=1; }
    done
done
[ "$bad" -eq 0 ] && echo "all years complete"
v0=${VARS%% *}
cdo -s sinfon "${WORK}/${v0}/${v0}_2026-09.nc" | head -12
