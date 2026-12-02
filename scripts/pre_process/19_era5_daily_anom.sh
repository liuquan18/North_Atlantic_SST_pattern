#!/bin/bash
#SBATCH --job-name=na2026_danom
#SBATCH --output=/work/mh0033/m300883/North_Atlantic_SST_pattern/logs/era5_daily_anom.%j.out
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=0
#SBATCH --time=03:00:00
#SBATCH --account=mh0033
#
# ERA5 daily anomaly maps of SST, Z300 and precipitation, May-September
# 1940-2026, against the smoothed 1991-2020 calendar-day climatology
# (src/daily_anomaly.py: calendar-day mean, 31-day local quadratic fit; nothing else
# removed, so interannual variability and the trend stay). Kept on /work in
# data/daily_anomaly/ for reuse (composites on heatwave days, lagged
# composites around them):
#
#   era5_sst_daily_anom_na025.nc   sst  (time, lat, lon)  degC  GRID_NA025 (0.25 deg, 20-60N, 80W-40E)
#   era5_z300_daily_anom_1deg.nc   z300 (time, lat, lon)  gpm   GRID_D1 (1 deg, 10-80N, 100W-60E)
#   era5_pr_daily_anom_1deg.nc     pr   (time, lat, lon)  mm/day GRID_D1
#   each with <var>_clim (doy, lat, lon), the smoothed climatology, doy 121-273
#
# Sources (all N320 reduced Gaussian, regularised with -setgridtype,regular):
#   SST     E5/sf/an/1D/034 daily mean, stamped 11:30
#   Z300    E5/pl/an/1D/129 daily mean geopotential, 300 hPa, / g
#   precip  E5/sf/fc/1D/228 daily total, stamped 12:30, m -> x1000 mm/day
#   2026-09/10 from ERA5T (ET/...). April and October are extracted only so
#   the 31-day window of the climatology is complete around 1 May / 30 Sep.
#
# Order of anomaly and remap (invariant 2: anomaly on the native grid, remap
# once):
#   SST is cut from the regular N320 grid without interpolation
#   (sellonlatbox), its anomaly formed there, and only the anomaly remapped
#   (remapcon). The daily SST land mask varies from day to day, so remapping
#   raw SST first would mix different coastlines into field and climatology.
#   Z300 and precip have no missing values, so a remap with one fixed set of
#   conservative weights is linear and commutes with subtracting the
#   climatology: they are remapped first (cheaper, and 1 deg is all a
#   circulation composite needs). GRID_D1 cell centres (x.5) coincide with
#   14_precip.sh's PR_GRID, but NOT with r360x180 of era5_jja_z300_anom_1deg.nc
#   (integer longitudes): compare with that file only after interpolating.
#   Checked: JJA 2026 mean of the daily Z300 anomaly vs that file r = 0.999,
#   rms 0.8 gpm; SST vs era5_jja_anom_na025.nc r = 1.000, mean diff 0.004 degC.
#
# Cost: extraction ~15 min (609 pl files of 1.2 GB each, sellevel first);
# anomalies ~10 min (SST: 65k native points x 18.6k days = 4.8 GB in memory);
# SST remap ~25 s per year; writing the 0.25 deg SST file ~5 min.
# Scratch: ~5 GB raw native SST. Output: ~3 GB SST, ~0.4 GB each 1 deg field.
# Idempotent: finished years and outputs are skipped.

set -euo pipefail
SCRIPTS=${NA2026_SCRIPTS:-/work/mh0033/m300883/North_Atlantic_SST_pattern/scripts}
source "${SCRIPTS}/config.sh"
module load parallel 2>/dev/null || true

export WORK=${WORK_BASE}/daily_anom
export OUT=${PROJECT_ROOT}/data/daily_anomaly
mkdir -p "${WORK}"/{raw/sst,raw/z300,raw/pr,anom/sst,anom025/sst} "$OUT" "${PROJECT_ROOT}/logs"
export MONTHS="04 05 06 07 08 09 10"
export FIRST_YEAR=1940
export GRID_NA025

# 1 deg cells over 10-80N, 100W-60E (wider than the SST box: room for the
# circulation around it)
export GRID_D1=${WORK}/grid_daily_1deg.txt
cat > "$GRID_D1" <<GRIDEOF
gridtype  = lonlat
xsize     = 160
ysize     = 70
xfirst    = -99.5
xinc      = 1
yfirst    = 10.5
yinc      = 1
GRIDEOF

src_file() {
    code=$1; ym=$2
    case $code in
        034) a=/pool/data/ERA5/E5/sf/an/1D/034/E5sf00_1D_${ym}_034.grb
             b=/pool/data/ERA5/ET/sf/an/1D/034/ETsf00_1D_${ym}_034.grb ;;
        228) a=/pool/data/ERA5/E5/sf/fc/1D/228/E5sf12_1D_${ym}_228.grb
             b=/pool/data/ERA5/ET/sf/fc/1D/228/ETsf12_1D_${ym}_228.grb ;;
        129) a=/pool/data/ERA5/E5/pl/an/1D/129/E5pl00_1D_${ym}_129.grb
             b=/pool/data/ERA5/ET/pl/an/1D/129/ETpl00_1D_${ym}_129.grb ;;
    esac
    if [ -s "$a" ]; then echo "$a"; elif [ -s "$b" ]; then echo "$b"; else
        echo "ERROR: no ${code} file for ${ym}" >&2; return 1; fi
}
export -f src_file

echo "=== 0/4 conservative weights N320 -> GRID_D1 (one per stream) ==="
export W_PL=${WORK}/wgt_pl_n320_to_d1.nc W_SF=${WORK}/wgt_sf_n320_to_d1.nc
[ -s "$W_PL" ] || cdo -s gencon,"$GRID_D1" -setgridtype,regular -seltimestep,1 -sellevel,30000 \
    "$(src_file 129 2000-07)" "$W_PL"
[ -s "$W_SF" ] || cdo -s gencon,"$GRID_D1" -setgridtype,regular -seltimestep,1 \
    "$(src_file 228 2000-07)" "$W_SF"

echo "=== 1/4 raw daily fields, April-October ${FIRST_YEAR}-${REF_YEAR} ==="
# -r: relative time axis (13_era5_daily_pl.sh: some months otherwise get an
# absolute axis xarray does not decode)
sst_year() {
    y=$1; out=${WORK}/raw/sst/sst_${y}.nc
    [ -s "$out" ] && return 0
    files=$(for m in $MONTHS; do src_file 034 "${y}-${m}"; done)
    # -81..41, 19..61: one native row/column beyond the box so remapcon has full cover
    cdo -s -r -O -f nc4 -z zip_1 -setname,sst -subc,273.15 -sellonlatbox,-81,41,19,61 \
        -setgridtype,regular -mergetime $files "${out}.tmp" && mv "${out}.tmp" "$out"
}
pr_year() {
    y=$1; out=${WORK}/raw/pr/pr_${y}.nc
    [ -s "$out" ] && return 0
    files=$(for m in $MONTHS; do src_file 228 "${y}-${m}"; done)
    cdo -s -r -O -f nc4 -z zip_1 -setname,pr -mulc,1000 -remap,"$GRID_D1","$W_SF" \
        -setgridtype,regular -mergetime $files "${out}.tmp" && mv "${out}.tmp" "$out"
}
z_month() {
    y=$1; m=$2; out=${WORK}/raw/z300/z300_${y}-${m}.nc
    [ -s "$out" ] && return 0
    [ -s "${WORK}/raw/z300/z300_${y}.nc" ] && return 0
    cdo -s -r -O -f nc4 -z zip_1 -setname,z300 -divc,9.80665 -remap,"$GRID_D1","$W_PL" \
        -setgridtype,regular -sellevel,30000 "$(src_file 129 "${y}-${m}")" "${out}.tmp" \
        && mv "${out}.tmp" "$out"
}
z_year() {
    y=$1; out=${WORK}/raw/z300/z300_${y}.nc
    [ -s "$out" ] && return 0
    cdo -s -r -O -f nc4 -z zip_1 --reduce_dim -mergetime ${WORK}/raw/z300/z300_${y}-??.nc "${out}.tmp" \
        && mv "${out}.tmp" "$out" && rm -f ${WORK}/raw/z300/z300_${y}-??.nc
}
export -f sst_year pr_year z_month z_year
years=$(seq "$FIRST_YEAR" "$REF_YEAR")
parallel -j 32 --halt soon,fail=1 sst_year ::: $years
parallel -j 32 --halt soon,fail=1 pr_year ::: $years
parallel -j 24 --halt soon,fail=1 z_month ::: $years ::: $MONTHS
parallel -j 32 --halt soon,fail=1 z_year ::: $years

echo "=== 2/4 anomalies (python) ==="
activate_python
python3 "${SCRIPTS}/pre_process/daily_anom.py" anom

echo "=== 3/4 SST anomaly: native -> GRID_NA025 (remapcon, mask varies by day) ==="
# setgrid restores the Gaussian grid description the xarray-written file lost
export REFGRID=${WORK}/raw/sst/sst_2000.nc
sst_remap() {
    f=$1; out=${WORK}/anom025/sst/$(basename "$f")
    [ -s "$out" ] && return 0
    cdo -s -O -f nc4 -remapcon,"$GRID_NA025" -setgrid,"$REFGRID" "$f" "${out}.tmp" \
        && mv "${out}.tmp" "$out"
}
export -f sst_remap
parallel -j 32 --halt soon,fail=1 sst_remap ::: ${WORK}/anom/sst/sst_*.nc

echo "=== 4/4 SST output file ==="
python3 "${SCRIPTS}/pre_process/daily_anom.py" finish
ls -l "$OUT"
echo "=== done ==="
