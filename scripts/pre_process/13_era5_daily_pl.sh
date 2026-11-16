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
# ERA5 daily-mean pressure-level u, v, t, z on a 1 deg grid over 100W-60E,
# 10-80N, 1940-2026, for the synoptic EKE at 500 hPa (scripts/EKE/) and the
# Eady growth rate at 850 hPa (scripts/baroclinicity/):
#
#   u (131)  500, 700, 850, 925 hPa   May-Sep  (May and Sep: buffer of the
#   v (132)  500 hPa                  May-Sep   2-10 day Lanczos filter)
#   t (130)  700, 850, 925 hPa        Jun-Aug
#   z (129)  700, 850, 925 hPa        Jun-Aug  (divided by g: gpm)
#
# 925 and 700 hPa are the levels either side of 850 hPa in CMIP6 plev19, on
# which the reference Eady calculation (easyclimate calc_eady_growth_rate, a
# centred difference over the level index) was run; taking them, and not
# ERA5's 825 / 875 hPa, keeps the same 925-700 hPa layer.
#
# Source: the daily ERA5 stream /pool/data/ERA5/E5/pl/an/1D (reduced Gaussian
# N320, 37 levels, one ~1.2 GB GRIB file per variable and month, daily means
# stamped 11:30). It ends at 2026-08; September 2026, needed only as filter
# buffer for August, comes from the ERA5T daily stream (ET/pl/an/1D).
#
# Also: the 1991-2020 JJA mean surface pressure (monthly, sf code 134) on the
# same grid, data/circulation/era5_jja_sp_clim_1deg.nc, for masking where 925
# hPa lies below ground.
#
# Output: one netCDF per variable and month in ${WORK_BASE}/era5_daily_pl/<var>/
# (scratch; rebuildable). Idempotent: existing files are kept.

set -euo pipefail
SCRIPTS=${NA2026_SCRIPTS:-/work/mh0033/m300883/North_Atlantic_SST_pattern/scripts}
source "${SCRIPTS}/config.sh"
module load cdo/2.5.0-gcc-11.2.0 2>/dev/null || true
module load parallel 2>/dev/null || true

WORK=${WORK_BASE}/era5_daily_pl
E5=/pool/data/ERA5/E5/pl/an/1D
ET=/pool/data/ERA5/ET/pl/an/1D
BOX=-100,60,10,80
FIRST_YEAR=1940
mkdir -p "$WORK"/{u,v,t,z} "${PROJECT_ROOT}/data/circulation"

echo "=== 1/4 remap weights N320 -> r360x180 ==="
W=${WORK}/weights_n320_r360x180.nc
if [ ! -s "$W" ]; then
    cdo -s -O gencon,r360x180 -setgridtype,regular -seltimestep,1 -sellevel,50000 \
        "${E5}/131/E5pl00_1D_2000-01_131.grb" "$W"
fi

echo "=== 2/4 daily fields, ${FIRST_YEAR}-${REF_YEAR} ==="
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
export -f extract
export WORK E5 ET BOX W
YEARS=$(seq $FIRST_YEAR $REF_YEAR)
{
    for y in $YEARS; do
        for m in 05 06 07 08 09; do
            echo "u 131 50000,70000,85000,92500 $y $m"
            echo "v 132 50000 $y $m"
        done
        for m in 06 07 08; do
            echo "t 130 70000,85000,92500 $y $m"
            echo "z 129 70000,85000,92500 $y $m"
        done
    done
} | parallel -j 24 --colsep ' ' --halt soon,fail=1 extract {1} {2} {3} {4} {5}

echo "=== 3/4 1991-2020 JJA mean surface pressure ==="
SP=${PROJECT_ROOT}/data/circulation/era5_jja_sp_clim_1deg.nc
if [ ! -s "$SP" ]; then
    files=$(for y in $(seq $CLIM_START $CLIM_END); do
        echo /pool/data/ERA5/E5/sf/an/1M/134/E5sf00_1M_${y}_134.grb; done)
    cdo -s -O -f nc -setname,sp -sellonlatbox,${BOX} -remapcon,r360x180 -setgridtype,regular \
        -timmean -selmon,6/8 -mergetime $files "$SP"
fi

echo "=== 4/4 check ==="
bad=0
for y in $YEARS; do
    for var in u v t z; do
        n=0
        for f in "${WORK}/${var}/${var}_${y}"-*.nc; do
            n=$((n + $(cdo -s ntime "$f")))
        done
        want=92; case $var in u|v) want=153;; esac
        [ "$n" -eq "$want" ] || { echo "ERROR: ${var} ${y}: ${n} days, want ${want}" >&2; bad=1; }
    done
done
[ "$bad" -eq 0 ] && echo "all years complete"
cdo -s sinfon "${WORK}/u/u_2026-09.nc" | head -12
