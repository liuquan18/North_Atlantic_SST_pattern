#!/bin/bash
#SBATCH --job-name=na2026_dthf
#SBATCH --output=/work/mh0033/m300883/North_Atlantic_SST_pattern/logs/era5_daily_thf.%j.out
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=0
#SBATCH --time=01:00:00
#SBATCH --account=mh0033
#
# ERA5 daily surface heat flux anomaly maps -- latent + sensible
# (thf) and latent alone (slhf) -- May-September 1940-2026, against the smoothed 1991-2020 calendar-day
# climatology -- the fourth variable of 19_era5_daily_anom.sh, same recipe as
# its precipitation, kept a stage of its own so that running it can never
# rebuild 19's SST product:
#
#   era5_thf_daily_anom_1deg.nc   thf  (time, lat, lon)  W m-2  GRID_D1 (1 deg, 10-80N, 100W-60E)
#   era5_slhf_daily_anom_1deg.nc  slhf (time, lat, lon)  W m-2  GRID_D1
#   each with <var>_clim (doy, lat, lon), doy 121-273
#
# Sources (forecast stream, N320 reduced Gaussian, as precip 228):
#   SSHF  E5/sf/fc/1D/146/E5sf12_1D_<YYYY-MM>_146.grb  daily total J m-2, stamped 12:30
#   SLHF  E5/sf/fc/1D/147/E5sf12_1D_<YYYY-MM>_147.grb
#   2026-09/10 from ERA5T (ET/...). thf = (sshf + slhf) / 86400, slhf / 86400 W m-2, ECMWF
#   sign: positive DOWNWARD (into the surface); the ocean losing heat is
#   negative. Field means on 2000-07-01: sshf -18, slhf -88 W m-2.
#
# Order: no missing values, so remap with one fixed set of conservative
# weights (19's W_SF, sf stream N320 -> GRID_D1) is linear and commutes with
# the climatology; remapped first, anomaly on GRID_D1 (as precip in 19).
#
# Cost: ~1.5 min per variable on one node (extraction 87 years x 7 months,
# 32 at a time, then the anomaly). Scratch ~1 GB, output ~0.5 GB per
# variable. Idempotent per variable: one whose output exists is skipped.

set -euo pipefail
SCRIPTS=${NA2026_SCRIPTS:-/work/mh0033/m300883/North_Atlantic_SST_pattern/scripts}
source "${SCRIPTS}/config.sh"
module load parallel 2>/dev/null || true

export WORK=${WORK_BASE}/daily_anom
export OUT=${PROJECT_ROOT}/data/daily_anomaly
mkdir -p "${WORK}/raw/thf" "${WORK}/raw/slhf" "$OUT" "${PROJECT_ROOT}/logs"
export MONTHS="04 05 06 07 08 09 10"
export FIRST_YEAR=1940
VARS=""
for v in thf slhf; do
    if [ -s "${OUT}/era5_${v}_daily_anom_1deg.nc" ]; then echo "${v}: output exists, skipped"
    else VARS="$VARS $v"; fi
done
[ -n "$VARS" ] || { echo "nothing to do"; exit 0; }

# GRID_D1 exactly as in 19_era5_daily_anom.sh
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
    a=/pool/data/ERA5/E5/sf/fc/1D/${code}/E5sf12_1D_${ym}_${code}.grb
    b=/pool/data/ERA5/ET/sf/fc/1D/${code}/ETsf12_1D_${ym}_${code}.grb
    if [ -s "$a" ]; then echo "$a"; elif [ -s "$b" ]; then echo "$b"; else
        echo "ERROR: no ${code} file for ${ym}" >&2; return 1; fi
}
export -f src_file

echo "=== 0/2 conservative weights N320 -> GRID_D1 (sf stream, shared with 19) ==="
export W_SF=${WORK}/wgt_sf_n320_to_d1.nc
[ -s "$W_SF" ] || cdo -s gencon,"$GRID_D1" -setgridtype,regular -seltimestep,1 \
    "$(src_file 146 2000-07)" "$W_SF"

echo "=== 1/2 raw daily${VARS}, April-October ${FIRST_YEAR}-${REF_YEAR} ==="
# per month on the native grid (thf: sshf + slhf), then remap; -r: relative time axis
flux_month() {
    v=$1; y=$2; m=$3; out=${WORK}/raw/${v}/${v}_${y}-${m}.nc
    [ -s "$out" ] && return 0
    [ -s "${WORK}/raw/${v}/${v}_${y}.nc" ] && return 0
    case $v in
        thf)  src="-add $(src_file 146 "${y}-${m}") $(src_file 147 "${y}-${m}")" ;;
        slhf) src="$(src_file 147 "${y}-${m}")" ;;
    esac
    cdo -s -r -O -f nc4 -z zip_1 -setname,"$v" -divc,86400 -remap,"$GRID_D1","$W_SF" \
        -setgridtype,regular $src "${out}.tmp" && mv "${out}.tmp" "$out"
}
flux_year() {
    v=$1; y=$2; out=${WORK}/raw/${v}/${v}_${y}.nc
    [ -s "$out" ] && return 0
    cdo -s -r -O -f nc4 -z zip_1 -mergetime ${WORK}/raw/${v}/${v}_${y}-??.nc "${out}.tmp" \
        && mv "${out}.tmp" "$out" && rm -f ${WORK}/raw/${v}/${v}_${y}-??.nc
}
export -f flux_month flux_year
years=$(seq "$FIRST_YEAR" "$REF_YEAR")
parallel -j 32 --halt soon,fail=1 flux_month ::: $VARS ::: $years ::: $MONTHS
parallel -j 32 --halt soon,fail=1 flux_year ::: $VARS ::: $years

echo "=== 2/2 anomaly (python) ==="
activate_python
python3 "${SCRIPTS}/pre_process/daily_anom.py" anom $VARS
python3 - $VARS <<'PYEOF'
import sys
import xarray as xr
for v in sys.argv[1:]:
    ds = xr.open_dataset(f"/work/mh0033/m300883/North_Atlantic_SST_pattern/data/daily_anomaly/era5_{v}_daily_anom_1deg.nc")
    c = ds[f"{v}_clim"].sel(doy=slice(152, 243), lat=slice(30, 50), lon=slice(-40, -10)).mean()
    print(f"check {v}: JJA climatology over 30-50N, 40-10W {float(c):+.1f} W m-2 (negative: ocean loses heat); "
          f"last day {str(ds.time.values[-1])[:10]}, {ds.sizes['time']} days")
PYEOF
ls -l "$OUT"
echo "=== done ==="
