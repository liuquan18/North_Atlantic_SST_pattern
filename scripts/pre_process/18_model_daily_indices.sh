#!/bin/bash
#SBATCH --job-name=na2026_didxm
#SBATCH --output=/work/mh0033/m300883/North_Atlantic_SST_pattern/logs/daily_indices_models.%j.out
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=0
#SBATCH --time=04:00:00
#SBATCH --account=mh0033
#
# The daily indices of 17_era5_daily_indices.sh for the models with daily SST
# and precipitation output, April-October, one dataset per call:
#
#   sbatch 18_model_daily_indices.sh {mpige|epoc|epocctrl|eerie|eeriectrl|sap0006}
#
#   SST     daily SST remapped conservatively onto GRID_BOX (the 0.25 deg cells
#           of GRID_NA025 over both SST boxes, 50W-30E, 30-55N), then in
#           daily_indices.py coarsened to 1 deg and averaged over the MED and
#           NAL boxes on the common 1 deg ocean mask: the route of ERA5 and of
#           the seasonal index (sst_pattern_correlation/03_box_difference.py)
#   precip  daily precipitation flux (kg m-2 s-1, x86400 -> mm/day) remapped
#           conservatively onto the 1 deg cells of 30W-30E, 40-60N (GRID_PRBOX,
#           as 17); daily_indices.py takes the west and east box means
#
#   mpige      MPI-GE, CMIP6 Oday/tos + day/pr (stamped 12:00 of the day),
#              50 members, historical + ssp245, 1940-2026 and 2061-2100
#   epoc       ICON-EPOC epoc2_020 (hist + SSP5-8.5), 1990-2026
#   epocctrl   ICON-EPOC control epoc2_010, 1990-2024
#              both: `to` of oce_2d_1d_mean on the native 5 km grid (land cells
#              exactly 0 -> static mask, as 03_epoc_icon.sh) and `pr` of
#              atm_2d_1d_mean on the R02B08 grid; stamped at the END of the day
#              (the last day of a month in the next month's file of the same
#              run directory) -> -shifttime,-1day
#   eerie      ICON-EERIE r1 (CMOR Oday/tos + day/pr, `gr` 0.25 deg, stamped
#              12:00; hist-1950 + ssp245, 1950-2050) and r2 / r3 (erc2023 /
#              erc2024, DKRZ's 0.25 deg remap of oce_2d_1d_mean `to` and
#              atm_2d_1d_mean `pr`, end-of-day stamps -> -shifttime,-1day;
#              1975-2030)
#   eeriectrl  ICON-EERIE control, CMOR as r1, 1950-2050
#   sap0006    ICON Sapphire control, daily `to` (top level) and `pr` of the
#              HEALPix zoom-8 zarr store (extract_sap0006.py daily), 1961-2049
#
# MPI-ESM1.2-ER has no daily ocean output (MPIOM monthly only), so no MPI-ER.
#
# The multi-variable daily files (EPOC oce_2d_1d_mean ~28 GB a month) are read
# with `-select,name=...` on the files themselves: `-selname -mergetime` would
# decompress every variable first (46 min for one EPOC year instead of minutes).
# The files are listed in time order, so select's concatenation is in order.
#
# Work files under ${WORK_BASE}/daily_idx/models/<ds>/r<m>/{sst,pr}/<var>_<year>.nc
# are reduced per member to idx_r<m>.nc (model_daily_indices.py member; the
# 0.25 deg SST years are then deleted) and stacked to
# data/precip/<stem>_daily_sst_precip_indices.nc, dims (member, time).

set -euo pipefail
SCRIPTS=${NA2026_SCRIPTS:-/work/mh0033/m300883/North_Atlantic_SST_pattern/scripts}
source "${SCRIPTS}/config.sh"
module load parallel 2>/dev/null || true
DS=${1:?"usage: 18_model_daily_indices.sh mpige|epoc|epocctrl|eerie|eeriectrl|sap0006"}
JOBS=${JOBS:-16}

export MW=${WORK_BASE}/daily_idx/models
mkdir -p "$MW" "${PROJECT_ROOT}/logs"
export GRID_BOX=${MW}/grid_box025.txt
cat > "$GRID_BOX" <<GRIDEOF
gridtype  = lonlat
xsize     = 320
ysize     = 100
xfirst    = -49.875
xinc      = 0.25
yfirst    = 30.125
yinc      = 0.25
GRIDEOF
export GRID_PRBOX=${MW}/grid_prbox.txt
cat > "$GRID_PRBOX" <<GRIDEOF
gridtype  = lonlat
xsize     = 60
ysize     = 20
xfirst    = -29.5
xinc      = 1
yfirst    = 40.5
yinc      = 1
GRIDEOF
export MONTHS="04 05 06 07 08 09 10"
export REDUCE="${SCRIPTS}/pre_process/model_daily_indices.py"
activate_python

# move a finished cdo output into place, so an interrupted call never leaves a
# file that a rerun would take as done
cdo_to() { out=$1; shift; cdo -s -O "$@" "${out}.tmp" && mv "${out}.tmp" "$out"; }
export -f cdo_to

# one member: reduce its years to idx_r<m>.nc, then drop the 0.25 deg SST years
reduce_member() {
    d=$1; m=$2
    python3 "$REDUCE" member "${d}/r${m}" "${d}/idx_r${m}.nc" && rm -rf "${d}/r${m}/sst"
}
export -f reduce_member

stack() {
    stem=$1; shift
    python3 "$REDUCE" stack "$stem" "$@"
}

case $DS in
# --------------------------------------------------------------------------
mpige)
    export D=${MW}/mpige
    mkdir -p "$D"
    export CMIP=/pool/data/CMIP6/data/CMIP/MPI-M/MPI-ESM1-2-LR/historical
    export SCEN=/pool/data/CMIP6/data/ScenarioMIP/MPI-M/MPI-ESM1-2-LR/ssp245
    export RANGES=${MPIGE_RANGES:-"1940/${REF_YEAR} 2061/2100"}
    export SEL=$(echo $RANGES | tr ' ' ',')
    export WGT=${D}/wgt_mpige_box025.nc
    [ -s "$WGT" ] || cdo -s gencon,"$GRID_BOX" -seltimestep,1 \
        $(ls ${CMIP}/r1i1p1f1/Oday/tos/gn/v*/tos_*_19900101-20091231.nc) "$WGT"
    mpige_member() {
        m=$1
        [ -s "${D}/idx_r${m}.nc" ] && return 0
        mkdir -p "${D}/r${m}"/{sst,pr}
        for v in tos pr; do
            [ $v = tos ] && tab=Oday || tab=day
            for f in ${CMIP}/r${m}i1p1f1/${tab}/${v}/gn/v*/${v}_*.nc \
                     ${SCEN}/r${m}i1p1f1/${tab}/${v}/gn/v*/${v}_*.nc; do
                # keep the files that overlap RANGES (name ends _YYYYMMDD-YYYYMMDD.nc)
                span=${f##*_}; a=${span:0:4}; b=${span:9:4}; use=0
                for r in $RANGES; do
                    [ "$b" -ge "${r%/*}" ] && [ "$a" -le "${r#*/}" ] && use=1
                done
                [ $use -eq 1 ] || continue
                if [ $v = tos ]; then
                    cdo -s -O splityear -remap,"$GRID_BOX","$WGT" -selyear,"$SEL" -selmon,4/10 \
                        "$f" "${D}/r${m}/sst/sst_"
                else
                    cdo -s -O splityear -mulc,86400 -remapcon,"$GRID_PRBOX" -selyear,"$SEL" \
                        -selmon,4/10 "$f" "${D}/r${m}/pr/pr_"
                fi
            done
        done
        reduce_member "$D" "$m"
    }
    export -f mpige_member
    parallel -j "${MPIGE_JOBS:-25}" mpige_member ::: ${MPIGE_MEMBERS:-$(seq 1 50)}
    stack mpige ${D}/idx_r*.nc
    ;;
# --------------------------------------------------------------------------
epoc|epocctrl)
    if [ "$DS" = epoc ]; then
        export EXP=epoc2_020 Y1=${REF_YEAR}
        export SRC=/work/bm1313/b383127/epoc-icon-2024.10_aerosols/experiments/epoc2_020/work
    else
        export EXP=epoc2_010 Y1=2024
        export SRC=/work/bm1313/b383127/epoc-icon-2024.10/experiments/epoc2_010/work
    fi
    export D=${MW}/${EXP}
    mkdir -p "${D}/r1"/{sst,pr}
    export OCE_GRID=/pool/data/ICON/grids/public/mpim/0045/icon_grid_0045_R02B09_O.nc
    export ATM_GRID=/pool/data/ICON/grids/public/mpim/0054/icon_grid_0054_R02B08_G.nc
    ref=$(ls ${SRC}/run_20000701T*/${EXP}_oce_2d_1d_mean_20000701T*.nc)
    aref=$(ls ${SRC}/run_20000701T*/${EXP}_atm_2d_1d_mean_20000701T*.nc)
    # land cells are exactly 0 with no _FillValue: static mask, and weights
    # generated from the masked field so that they encode it (03_epoc_icon.sh)
    export MASK=${MW}/landmask_epoc_daily.nc WGT=${MW}/wgt_epoc_box025.nc
    export WGT_PR=${MW}/wgt_epoc_prbox.nc
    [ -s "$MASK" ] || cdo -s -O -gtc,-100 -setctomiss,0 -sellevidx,1 -selname,to -seltimestep,1 "$ref" "$MASK"
    [ -s "$WGT" ] || cdo -s gencon,"$GRID_BOX" -setgrid,"$OCE_GRID" -ifthen "$MASK" \
        -sellevidx,1 -selname,to -seltimestep,1 "$ref" "$WGT"
    [ -s "$WGT_PR" ] || cdo -s gencon,"$GRID_PRBOX" -setgrid,"$ATM_GRID" -selname,pr \
        -seltimestep,1 "$aref" "$WGT_PR"
    epoc_year() {
        y=$1
        sst=${D}/r1/sst/sst_${y}.nc; pr=${D}/r1/pr/pr_${y}.nc
        if [ ! -s "$sst" ]; then
            files=$(for m in $MONTHS; do ls ${SRC}/run_${y}${m}01T*/${EXP}_oce_2d_1d_mean_*.nc; done)
            [ "$(echo $files | wc -w)" -eq 14 ] || { echo "ERROR: ${EXP} ${y} oce files" >&2; return 1; }
            cdo_to "$sst" -shifttime,-1day -remap,"$GRID_BOX","$WGT" -setgrid,"$OCE_GRID" \
                -ifthen "$MASK" -select,name=to,levidx=1 [ $files ]
        fi
        if [ ! -s "$pr" ]; then
            files=$(for m in $MONTHS; do ls ${SRC}/run_${y}${m}01T*/${EXP}_atm_2d_1d_mean_*.nc; done)
            [ "$(echo $files | wc -w)" -eq 14 ] || { echo "ERROR: ${EXP} ${y} atm files" >&2; return 1; }
            cdo_to "$pr" -shifttime,-1day -mulc,86400 -remap,"$GRID_PRBOX","$WGT_PR" \
                -setgrid,"$ATM_GRID" -select,name=pr [ $files ]
        fi
    }
    export -f epoc_year
    # ~4.3 GB per cdo process while the ocean grid is attached
    parallel -j "$JOBS" epoc_year ::: $(seq ${YEARS_FROM:-1990} ${YEARS_TO:-$Y1})
    reduce_member "$D" 1
    stack "$EXP" ${D}/idx_r1.nc
    ;;
# --------------------------------------------------------------------------
eerie|eeriectrl)
    CMOR=/work/bm1344/DKRZ/CMOR/EERIE/HighResMIP/MPI-M/ICON-ESM-ER
    if [ "$DS" = eerie ]; then
        export STEM=eerie_hist_ssp245 CMOR_DIRS="${CMOR}/hist-1950/r1i1p1f1 ${CMOR}/highres-future-ssp245/r1i1p1f1"
        CMOR_Y="1950 2050"
    else
        export STEM=eerie_control CMOR_DIRS=/pool/data/EERIE/EERIE/MPI-M/ICON-ESM-ER/eerie-control-1950/r1i1p1f1
        CMOR_Y="1950 2050"
    fi
    export D=${MW}/${STEM}
    mkdir -p "${D}/r1"/{sst,pr}
    export WGT_CMOR=${D}/wgt_cmor_box025.nc
    first=$(for c in $CMOR_DIRS; do ls ${c}/Oday/tos/gr/v*/tos_*_20000101-20001231.nc 2>/dev/null || true; done | head -1)
    [ -s "$WGT_CMOR" ] || cdo -s gencon,"$GRID_BOX" -seltimestep,1 "$first" "$WGT_CMOR"
    cmor_year() {
        y=$1
        sst=${D}/r1/sst/sst_${y}.nc; pr=${D}/r1/pr/pr_${y}.nc
        tos=$(for c in $CMOR_DIRS; do ls ${c}/Oday/tos/gr/v*/tos_*_${y}0101-${y}1231.nc 2>/dev/null || true; done)
        prf=$(for c in $CMOR_DIRS; do ls ${c}/day/pr/gr/v*/pr_*_${y}0101-${y}1231.nc 2>/dev/null || true; done)
        [ "$(echo $tos | wc -w)" -eq 1 ] && [ "$(echo $prf | wc -w)" -eq 1 ] || \
            { echo "ERROR: ${STEM} ${y} CMOR files" >&2; return 1; }
        [ -s "$sst" ] || cdo_to "$sst" -remap,"$GRID_BOX","$WGT_CMOR" -selmon,4/10 "$tos"
        [ -s "$pr" ] || cdo_to "$pr" -mulc,86400 -remapcon,"$GRID_PRBOX" -selmon,4/10 "$prf"
    }
    export -f cmor_year
    parallel -j 32 cmor_year ::: $(seq ${YEARS_FROM:-${CMOR_Y% *}} ${YEARS_TO:-${CMOR_Y#* }})
    reduce_member "$D" 1
    if [ "$DS" = eerie ]; then
        export RAW=/work/bm1344/k202193/ICON
        raw_year() {
            exp=$1; m=$2; y=$3
            B=${RAW}/${exp}/postprocessing/interpolation
            sst=${D}/r${m}/sst/sst_${y}.nc; pr=${D}/r${m}/pr/pr_${y}.nc
            if [ ! -s "$sst" ]; then
                files=$(for mo in $MONTHS; do ls ${B}/{,SSP245/}oce_2d_1d_mean_remap025/run_${y}${mo}01T*/*.nc 2>/dev/null || true; done)
                [ "$(echo $files | wc -w)" -eq 14 ] || { echo "ERROR: ${exp} ${y} oce files" >&2; return 1; }
                cdo_to "$sst" -shifttime,-1day -remap,"$GRID_BOX","${D}/wgt_raw_box025.nc" \
                    -select,name=to,levidx=1 [ $files ]
            fi
            if [ ! -s "$pr" ]; then
                files=$(for mo in $MONTHS; do ls ${B}/{,SSP245/}atm_2d_1d_mean_remap025/run_${y}${mo}01T*/*.nc 2>/dev/null || true; done)
                [ "$(echo $files | wc -w)" -eq 14 ] || { echo "ERROR: ${exp} ${y} atm files" >&2; return 1; }
                cdo_to "$pr" -shifttime,-1day -mulc,86400 -remapcon,"$GRID_PRBOX" \
                    -select,name=pr [ $files ]
            fi
        }
        export -f raw_year
        ref=$(ls ${RAW}/erc2024/postprocessing/interpolation/oce_2d_1d_mean_remap025/run_20000701T*/*_20000701T*.nc)
        [ -s "${D}/wgt_raw_box025.nc" ] || cdo -s gencon,"$GRID_BOX" -sellevidx,1 -selname,to \
            -seltimestep,1 "$ref" "${D}/wgt_raw_box025.nc"
        mkdir -p "${D}"/r{2,3}/{sst,pr}
        parallel -j 32 raw_year ::: erc2023 erc2024 :::+ 2 3 ::: $(seq ${YEARS_FROM:-1975} ${YEARS_TO:-2030})
        reduce_member "$D" 2
        reduce_member "$D" 3
        stack "$STEM" ${D}/idx_r1.nc ${D}/idx_r2.nc ${D}/idx_r3.nc
    else
        stack "$STEM" ${D}/idx_r1.nc
    fi
    ;;
# --------------------------------------------------------------------------
sap0006)
    export D=${MW}/sap0006 SAPW=${WORK_BASE}/sap0006
    mkdir -p "${D}/r1"/{sst,pr} "$SAPW"
    BASEPY="env PYTHONNOUSERSITE=1 /sw/spack-levante/mambaforge-23.1.0-1-Linux-x86_64-3boc6i/bin/python3"
    YEARS=$(seq ${YEARS_FROM:-1961} ${YEARS_TO:-2049})
    [ -s "${SAPW}/hp256_centres.nc" ] || cdo -s -f nc -remapnn,hp256_nested \
        -expr,'clon=clon(const);clat=clat(const)' -const,1,r3600x1800 "${SAPW}/hp256_centres.nc"
    echo "=== extracting daily to / pr from the zarr store ==="
    parallel -j "$JOBS" $BASEPY "${SCRIPTS}/pre_process/extract_sap0006.py" daily "$SAPW" {} ::: $YEARS \
        2>&1 | grep -v -i warn || true
    y0=$(echo $YEARS | cut -d' ' -f1)
    # HEALPix has no stored cell corners, so cdo asks for --force on conservative weights
    export WGT=${D}/wgt_hp256_box025.nc WGT_PR=${D}/wgt_hp256_prbox.nc
    [ -s "$WGT" ] || cdo -s --force gencon,"$GRID_BOX" -setgrid,hp256_nested -seltimestep,1 \
        "${SAPW}/daily_hp/to_${y0}.nc" "$WGT"
    [ -s "$WGT_PR" ] || cdo -s --force gencon,"$GRID_PRBOX" -setgrid,hp256_nested -seltimestep,1 \
        "${SAPW}/daily_hp/pr_${y0}.nc" "$WGT_PR"
    sap_year() {
        y=$1
        sst=${D}/r1/sst/sst_${y}.nc; pr=${D}/r1/pr/pr_${y}.nc
        [ -s "$sst" ] || cdo_to "$sst" -remap,"$GRID_BOX","$WGT" -setgrid,hp256_nested \
            "${SAPW}/daily_hp/to_${y}.nc"
        [ -s "$pr" ] || cdo_to "$pr" -mulc,86400 -remap,"$GRID_PRBOX","$WGT_PR" -setgrid,hp256_nested \
            "${SAPW}/daily_hp/pr_${y}.nc"
    }
    export -f sap_year
    parallel -j 32 sap_year ::: $YEARS
    reduce_member "$D" 1
    stack sap0006 ${D}/idx_r1.nc
    ;;
*)
    echo "unknown dataset $DS" >&2; exit 1 ;;
esac
echo "=== done ${DS} ==="
