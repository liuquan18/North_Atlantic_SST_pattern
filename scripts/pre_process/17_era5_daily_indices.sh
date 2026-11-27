#!/bin/bash
#SBATCH --job-name=na2026_didx
#SBATCH --output=/work/mh0033/m300883/North_Atlantic_SST_pattern/logs/daily_indices.%j.out
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=0
#SBATCH --time=01:00:00
#SBATCH --account=mh0033
#
# Daily ERA5 indices of the SST contrast and of precipitation, April-October
# 1940-2026, for the lead-lag analysis of
# scripts/heatwave_stat_ploting/fig34_era5_sst_precip_leadlag.py.
#
#   SST   daily mean SST (code 034, E5/sf/an/1D, `E5sf00_1D_<YYYY-MM>_034.grb`,
#         stamped 11:30), remapped conservatively onto the 0.25 deg block of
#         the common grid that covers both boxes (GRID_BOX, 50W-30E, 30-55N,
#         the cells of GRID_NA025), then in daily_indices.py coarsened to 1 deg
#         and averaged over the MED and NAL boxes on the 1 deg ocean mask:
#         exactly the route of sst_pattern_correlation/03_box_difference.py.
#   precip  daily total precipitation (code 228, forecast stream E5/sf/fc/1D,
#         `E5sf12_1D_<YYYY-MM>_228.grb`, stamped 12:30, m -> x1000 mm/day),
#         remapped conservatively onto the 1 deg cells of 30W-30E, 40-60N (the
#         cells of 14_precip.sh's grid); daily_indices.py takes the box means
#         over 30W-0 (west, the North-East Atlantic) and 0-30E (east, Europe),
#         land and sea, and their difference east - west.
#   2026-09 and 2026-10 are from the ERA5T stream (ET/.../ETsf00_1D_..., ETsf12_1D_...).
#
# Both streams stamp the day they hold, so no time shift. The SST is remapped
# with remapcon on the fly: the daily land mask differs slightly from day to day,
# so cdo would not reuse stored weights anyway (~2 s per year).
#
# Output: data/precip/era5_daily_sst_precip_indices.nc (daily_indices.py).

set -euo pipefail
SCRIPTS=${NA2026_SCRIPTS:-/work/mh0033/m300883/North_Atlantic_SST_pattern/scripts}
source "${SCRIPTS}/config.sh"
module load parallel 2>/dev/null || true

export WORK=${WORK_BASE}/daily_idx
mkdir -p "${WORK}"/{sst,pr2} "${PROJECT_ROOT}/logs"
export MONTHS="04 05 06 07 08 09 10"

# the 0.25 deg cells of GRID_NA025 over both SST boxes
export GRID_BOX=${WORK}/grid_box025.txt
cat > "$GRID_BOX" <<GRIDEOF
gridtype  = lonlat
xsize     = 320
ysize     = 100
xfirst    = -49.875
xinc      = 0.25
yfirst    = 30.125
yinc      = 0.25
GRIDEOF
# the 1 deg cells of 30W-30E, 40-60N (both precipitation boxes)
export GRID_PRBOX=${WORK}/grid_prbox2.txt
cat > "$GRID_PRBOX" <<GRIDEOF
gridtype  = lonlat
xsize     = 60
ysize     = 20
xfirst    = -29.5
xinc      = 1
yfirst    = 40.5
yinc      = 1
GRIDEOF

# the archived file of a month, or the ERA5T one where the archive does not reach
src_file() {
    code=$1; ym=$2
    case $code in
        034) a=/pool/data/ERA5/E5/sf/an/1D/034/E5sf00_1D_${ym}_034.grb
             b=/pool/data/ERA5/ET/sf/an/1D/034/ETsf00_1D_${ym}_034.grb ;;
        228) a=/pool/data/ERA5/E5/sf/fc/1D/228/E5sf12_1D_${ym}_228.grb
             b=/pool/data/ERA5/ET/sf/fc/1D/228/ETsf12_1D_${ym}_228.grb ;;
    esac
    if [ -s "$a" ]; then echo "$a"; elif [ -s "$b" ]; then echo "$b"; else
        echo "ERROR: no ${code} file for ${ym}" >&2; return 1; fi
}
export -f src_file

year_files() {
    y=$1
    sst=${WORK}/sst/sst_${y}.nc
    pr=${WORK}/pr2/pr_${y}.nc
    if [ ! -s "$sst" ]; then
        files=$(for m in $MONTHS; do src_file 034 "${y}-${m}"; done)
        cdo -s -O -f nc -subc,273.15 -remapcon,"$GRID_BOX" -setgridtype,regular \
            -mergetime $files "$sst"
    fi
    if [ ! -s "$pr" ]; then
        files=$(for m in $MONTHS; do src_file 228 "${y}-${m}"; done)
        cdo -s -O -f nc -mulc,1000 -remapcon,"$GRID_PRBOX" -setgridtype,regular \
            -mergetime $files "$pr"
    fi
}
export -f year_files

echo "=== 1/2 daily SST block and precipitation field, 1940-${REF_YEAR} ==="
parallel -j 32 year_files ::: $(seq 1940 "$REF_YEAR")

echo "=== 2/2 indices ==="
activate_python
python3 "${SCRIPTS}/pre_process/daily_indices.py"
echo "=== done ==="
