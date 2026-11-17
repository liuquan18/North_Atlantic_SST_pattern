#!/bin/bash
#SBATCH --job-name=na2026_pr
#SBATCH --output=/work/mh0033/m300883/North_Atlantic_SST_pattern/logs/precip.%j.out
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=0
#SBATCH --time=01:30:00
#SBATCH --account=mh0033
#
# JJA mean precipitation (mm/day) over the North Atlantic-European sector on a
# 1 deg grid (PR_GRID: 89.5W-44.5E, 15.5-69.5N, cells centred on x.5 deg so
# that they coincide with data/sst_pattern_corr/ocean_mask_1deg.nc), for the
# SST-precipitation regressions of
# scripts/heatwave_stat_ploting/fig31_sst_precip_regression.py, where
# precipitation stands in for the latent heat released in the column. Absolute
# JJA means, no anomalies: those are formed in the figure script against
# 1991-2020 of each dataset and member (as for SLP, 11_slp.sh).
#
#   ERA5    monthly total precipitation (code 228, forecast stream
#           E5/sf/fc/1M, `E5sf12_1M_<year>_228.grb`; mean daily total in m, so
#           x1000), 1940-2026. A year whose archived file lacks JJA falls back
#           to the ERA5T file (ET/sf/fc/1M).
#   GPCP    v2.3 monthly 2.5 deg (ICDC), mm/day, 1979-2025 (it ends 2026-06):
#           the observational check on ERA5's model-based precipitation.
#   MPI-GE  CMIP6 Amon/pr, 50 members, historical + ssp245, 1940-2100.
#   ICON-EPOC epoc2_020 (hist + SSP5-8.5, 1990-2026) and its control epoc2_010
#           (1990-2024): atm_2d_1mth_mean `pr` on the native R02B08 grid 0054
#           (attached with -setgrid); one set of gencon weights for both. Files
#           are stamped at the END of their month, so months are picked by
#           their run_<YYYYMM> directory.
#   EERIE   r1: CMOR Amon/pr (0.25 deg), hist-1950 + highres-future-ssp245;
#           r2 / r3 (erc2023 / erc2024): the DKRZ 0.25 deg remap of the monthly
#           atm_2d_1mth_mean stream, picked by run_<YYYYMM> directory; 1975-2030.
#   MPI-ER  r2 only (ER3, hist + ssp585, 1950-2099): ECHAM Amon2d codes 142
#           (large-scale) + 143 (convective), kg m-2 s-1. ER5 (r3) Amon2d ends
#           1989 and ER (r1) starts 2014, as for SLP.
#
# Model fluxes are kg m-2 s-1, x86400 to mm/day.
#
# Output: data/precip/<dataset>_jja_pr_1deg.nc, variable pr (mm/day):
# ERA5 / GPCP (year, lat, lon), the models (member, year, lat, lon), from
# stack_jja.py.

set -euo pipefail
SCRIPTS=${NA2026_SCRIPTS:-/work/mh0033/m300883/North_Atlantic_SST_pattern/scripts}
source "${SCRIPTS}/config.sh"
module load parallel 2>/dev/null || true

export MPIGE_Y0=1940 MPIGE_Y1=2100
export WORK=${WORK_BASE}/precip
export OUT_PR=${PROJECT_ROOT}/data/precip
JOBS=${JOBS:-24}
mkdir -p "${WORK}"/{era5,gpcp,mpige,epoc,epocctrl,eerie,mpier} "$OUT_PR" "${PROJECT_ROOT}/logs"

export PR_GRID=${WORK}/grid_pr_1deg.txt
cat > "$PR_GRID" <<GRIDEOF
gridtype  = lonlat
xsize     = 135
ysize     = 55
xfirst    = -89.5
xinc      = 1
yfirst    = 15.5
yinc      = 1
GRIDEOF
# the attributes every output carries (the stacker sets long_name)
export ATTR="pr@units=mm/day"

echo "=== 1/7 ERA5 JJA total precipitation, 1940-${REF_YEAR} ==="
era5_year() {
    year=$1
    out=${WORK}/era5/pr_jja_${year}.nc
    [ -s "$out" ] && return 0
    src=/pool/data/ERA5/E5/sf/fc/1M/228/E5sf12_1M_${year}_228.grb
    if [ ! -s "$src" ] || [ "$(cdo -s ntime -selmon,6/8 "$src")" -ne 3 ]; then
        src=/pool/data/ERA5/ET/sf/fc/1M/228/ETsf12_1M_${year}_228.grb
    fi
    [ "$(cdo -s ntime -selmon,6/8 "$src")" -eq 3 ] || { echo "ERROR: ${src} lacks JJA" >&2; return 1; }
    cdo -s -O -f nc -setattribute,${ATTR} -setname,pr -mulc,1000 -timmean -remapcon,"$PR_GRID" \
        -setgridtype,regular -selmon,6/8 "$src" "$out"
}
export -f era5_year
parallel -j 16 era5_year ::: $(seq 1940 "$REF_YEAR")
cdo -s -O -mergetime ${WORK}/era5/pr_jja_*.nc "${WORK}/era5_jja_pr.nc"

echo "=== 2/7 GPCP v2.3 JJA precipitation, 1979-2025 ==="
GPCP=/pool/data/ICDC/atmosphere/gpcp/DATA/monthly/GPCP__V2_3__PRECIP__2.5x2.5.nc
# every year of 1979-2025 has all three months; yearmean of Jun-Aug == JJA mean
cdo -s -O -setattribute,${ATTR} -setname,pr -remapcon,"$PR_GRID" -yearmean -selmon,6/8 \
    -selyear,1979/2025 -selname,precip "$GPCP" "${WORK}/gpcp_jja_pr.nc"

echo "=== 3/7 MPI-GE JJA pr, 50 members, ${MPIGE_Y0}-${MPIGE_Y1} ==="
mpige_member() {
    mem=r$1i1p1f1
    out=${WORK}/mpige/pr_jja_r$1.nc
    [ -s "$out" ] && return 0
    files=""
    for exp in CMIP/MPI-M/MPI-ESM1-2-LR/historical ScenarioMIP/MPI-M/MPI-ESM1-2-LR/ssp245; do
        for f in /pool/data/CMIP6/data/${exp}/${mem}/Amon/pr/gn/v*/pr_*.nc; do
            # keep the files that overlap the years (name ends _YYYYMM-YYYYMM.nc)
            span=${f##*_}; a=${span:0:4}; b=${span:7:4}
            [ "$b" -ge "$MPIGE_Y0" ] && [ "$a" -le "$MPIGE_Y1" ] && files="$files $f"
        done
    done
    # only Jun/Jul/Aug are left, so yearmean == JJA mean
    cdo -s -O -setattribute,${ATTR} -setname,pr -mulc,86400 -yearmean -remapcon,"$PR_GRID" \
        -selyear,${MPIGE_Y0}/${MPIGE_Y1} -selmon,6/8 -mergetime $files "$out"
}
export -f mpige_member
parallel -j 25 mpige_member ::: $(seq 1 50)

echo "=== 4/7 ICON-EPOC JJA pr: transient 1990-${REF_YEAR}, control 1990-2024 ==="
export GRID_EPOC=/pool/data/ICON/grids/public/mpim/0054/icon_grid_0054_R02B08_G.nc
export WGT_EPOC=${WORK}/wgt_epoc_pr_1deg.nc
export EPOC=/work/bm1313/b383127/epoc-icon-2024.10_aerosols/experiments/epoc2_020/work
export CTRL=/work/bm1313/b383127/epoc-icon-2024.10/experiments/epoc2_010/work
[ -s "$WGT_EPOC" ] || cdo -s gencon,"$PR_GRID" -setgrid,"$GRID_EPOC" -selname,pr \
    $(ls ${EPOC}/run_20000601T*/epoc2_020_atm_2d_1mth_mean_*.nc) "$WGT_EPOC"
epoc_year() {
    exp=$1; src=$2; sub=$3; year=$4
    out=${WORK}/${sub}/pr_jja_${year}.nc
    [ -s "$out" ] && return 0
    files=$(ls ${src}/run_${year}0{6,7,8}01T*/${exp}_atm_2d_1mth_mean_*.nc)
    [ "$(echo "$files" | wc -w)" -eq 3 ] || { echo "ERROR: ${exp} ${year} lacks JJA" >&2; return 1; }
    # one file per month, stamped at its end: label the mean with mid-July
    cdo -s -O -setattribute,${ATTR} -setname,pr -mulc,86400 -settaxis,${year}-07-16,12:00:00 \
        -remap,"$PR_GRID","$WGT_EPOC" -setgrid,"$GRID_EPOC" -timmean -selname,pr \
        -mergetime $files "$out"
}
export -f epoc_year
if [ ! -s "${WORK}/epoc/pr_jja_r1.nc" ]; then
    parallel -j "$JOBS" epoc_year epoc2_020 "$EPOC" epoc ::: $(seq 1990 "$REF_YEAR")
    cdo -s -O -mergetime ${WORK}/epoc/pr_jja_[12]*.nc "${WORK}/epoc/pr_jja_r1.nc"
    rm -f ${WORK}/epoc/pr_jja_[12]*.nc
fi
if [ ! -s "${WORK}/epocctrl/pr_jja_r1.nc" ]; then
    parallel -j "$JOBS" epoc_year epoc2_010 "$CTRL" epocctrl ::: $(seq 1990 2024)
    cdo -s -O -mergetime ${WORK}/epocctrl/pr_jja_[12]*.nc "${WORK}/epocctrl/pr_jja_r1.nc"
    rm -f ${WORK}/epocctrl/pr_jja_[12]*.nc
fi

echo "=== 5/7 EERIE r1-r3 JJA pr, 1975-2030 ==="
CMOR=/work/bm1344/DKRZ/CMOR/EERIE/HighResMIP/MPI-M/ICON-ESM-ER
if [ ! -s "${WORK}/eerie/pr_jja_r1.nc" ]; then
    r1=$(for y in $(seq 1975 2030); do
        ls ${CMOR}/{hist-1950,highres-future-ssp245}/r1i1p1f1/Amon/pr/gr/v20240618/pr_*_${y}01-${y}12.nc 2>/dev/null || true
    done)
    cdo -s -O -setattribute,${ATTR} -setname,pr -mulc,86400 -yearmean -remapcon,"$PR_GRID" \
        -selname,pr -selmon,6/8 -mergetime $r1 "${WORK}/eerie/pr_jja_r1.nc"
fi
for pair in 2:erc2023 3:erc2024; do
    m=${pair%%:*}; exp=${pair#*:}
    [ -s "${WORK}/eerie/pr_jja_r${m}.nc" ] && continue
    B=/work/bm1344/k202193/ICON/${exp}/postprocessing/interpolation
    files=$(for y in $(seq 1975 2030); do for mo in 06 07 08; do
        ls ${B}/{,SSP245/}atm_2d_1mth_mean_remap025/run_${y}${mo}01T*/*.nc 2>/dev/null || true
    done; done)
    # one file per month, stamped at its end: average each complete JJA, then
    # label it with the year of its first month
    for y in $(seq 1975 2030); do
        fy=$(echo "$files" | grep "/run_${y}0[678]01T" || true)
        [ "$(echo "$fy" | grep -c .)" -eq 3 ] || continue
        cdo -s -O -settaxis,${y}-07-16,12:00:00 -timmean -selname,pr -mergetime $fy \
            "${WORK}/eerie/r${m}_${y}.nc"
    done
    cdo -s -O -setattribute,${ATTR} -setname,pr -mulc,86400 -remapcon,"$PR_GRID" \
        -mergetime ${WORK}/eerie/r${m}_*.nc "${WORK}/eerie/pr_jja_r${m}.nc"
    rm -f ${WORK}/eerie/r${m}_*.nc
done

echo "=== 6/7 MPI-ER r2 (ER3) JJA precipitation, 1950-2099 ==="
if [ ! -s "${WORK}/mpier/pr_jja_r2.nc" ]; then
    ER=/work/uo0122/u241089/MPIESM
    files=$(for y in $(seq 1950 2099); do for m in 06 07 08; do
        ls ${ER}/ER3-{hist,ssp585}/outdata/echam6/Amon2d_ER3-hist_${y}${m}.grb 2>/dev/null || true
    done; done)
    [ "$(echo "$files" | wc -w)" -eq 450 ] || { echo "ERROR: ER3 Amon2d JJA incomplete" >&2; exit 1; }
    # only Jun/Jul/Aug, so yearmean == JJA mean; -r: ECHAM's absolute time
    # axis (day as %Y%m%d.%f) is not decoded by xarray
    cdo -s -O -r -f nc -setattribute,${ATTR} -yearmean -remapcon,"$PR_GRID" \
        -expr,'pr=(var142+var143)*86400' -selcode,142,143 -mergetime $files \
        "${WORK}/mpier/pr_jja_r2.nc"
fi

echo "=== 7/7 stack ==="
activate_python
python3 "${SCRIPTS}/pre_process/stack_jja.py" pr
echo "=== done ==="
