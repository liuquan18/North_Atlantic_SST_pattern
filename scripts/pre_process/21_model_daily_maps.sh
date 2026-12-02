#!/bin/bash
#SBATCH --job-name=na2026_mmaps
#SBATCH --output=/work/mh0033/m300883/North_Atlantic_SST_pattern/logs/model_daily_maps.%j.out
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=0
#SBATCH --time=08:00:00
#SBATCH --account=mh0033
#
# Daily maps of the models for the heatwave composites of fig 46 (the model
# version of fig 45), May-September, on GRID_D1 (1 deg, 10-80N, 100W-60E, the
# grid of ERA5's data/daily_anomaly/ maps), one dataset per call:
#
#   sbatch 21_model_daily_maps.sh {mpige|epoc|epocctrl|eerie|eeriectrl|sap0006}
#
# Raw daily fields only (no anomaly): model_hw_composite.py (run at the end)
# forms the anomalies and reduces each member to its heatwave-day composite and
# box-mean series, so the 50 MPI-GE members never need their daily maps kept.
#
#   sst  SST (degC)                                   remapcon, land missing
#   pr   precipitation (mm/day)                       remapcon
#   thf  latent + sensible heat flux (W m-2), ECMWF sign: positive DOWNWARD.
#        CMIP6/CMOR hfls, hfss are positive upward (MPI-GE, EERIE r1 and
#        control) -> x -1; raw ICON output (EPOC, EERIE r2/r3, sap0006) is
#        positive downward already (EPOC 2000-07-15 over 30-50N, 50-20W:
#        hfls -54, hfss -4 W m-2). model_hw_composite.py asserts the sign.
#   z    geopotential height (gpm): 300 hPa, except MPI-GE (CMIP6 day/zg has no
#        300 hPa level: 250 hPa as is, by choice) -- none for the EPOC control
#        and sap0006 (no pressure-level output) and for EERIE r2/r3 (daily
#        pressure levels only 1975-1982 / 1976-1992): r1 alone there; the EERIE
#        control has daily zg19 only for 2000-2025. Missing years are skipped and
#        the composites count each variable's samples separately.
#        EPOC: 6-hourly gpsm (geopotential above surface: at 300 hPa it differs
#        from the geopotential by the constant surface geopotential, so its
#        anomalies are those of Z300) / g, daily mean of 00/06/12/18 UTC.
#
#   dataset    members  years       sources
#   mpige      1-50     1940-2026   CMIP6 Oday/tos, day/{pr,hfls,hfss,zg}, hist+ssp245
#   epoc       1        1990-2026   epoc2_020 oce_2d_1d_mean `to`, atm_2d_1d_mean, atm_pl_6h_inst
#   epocctrl   1        1990-2024   epoc2_010, same streams (no pl)
#   eerie      1-3      1975-2020   r1 CMOR Oday/day/HRday zg19; r2/r3 raw remap025
#   eeriectrl  1        1950-2050   CMOR as r1
#   sap0006    1        1961-2049   HEALPix zarr P1D_mean_z8 (extract_sap0006.py maps)
#
# Stamps as in 18_model_daily_indices.sh: ICON raw daily means at the END of the
# day -> -shifttime,-1day; CMOR/CMIP at 12:00; sap0006 converted in the extractor.
#
# Work files: ${WORK_BASE}/model_maps/<stem>/r<m>/<var>_<year>.nc (~7 MB each).
# Output (by model_hw_composite.py): data/model_hw_composite/<stem>.nc.
# Needs the heatwave box fraction of the dataset
# (european_heatwave/09_heatwave_boxmean.py <key>) for the final reduction step.
# Idempotent: finished member-years are skipped.

set -euo pipefail
SCRIPTS=${NA2026_SCRIPTS:-/work/mh0033/m300883/North_Atlantic_SST_pattern/scripts}
source "${SCRIPTS}/config.sh"
module load parallel 2>/dev/null || true
DS=${1:?"usage: 21_model_daily_maps.sh mpige|epoc|epocctrl|eerie|eeriectrl|sap0006"}
JOBS=${JOBS:-16}

export MW=${WORK_BASE}/model_maps
mkdir -p "$MW" "${PROJECT_ROOT}/logs"
export GRID_D1=${MW}/grid_daily_1deg.txt
# written once, atomically: the dataset jobs run at the same time and cdo rereads the
# grid file on every remap (a rewrite under a running cdo crashed the MPI-GE job)
if [ ! -s "$GRID_D1" ]; then
cat > "${GRID_D1}.$$" <<GRIDEOF
gridtype  = lonlat
xsize     = 160
ysize     = 70
xfirst    = -99.5
xinc      = 1
yfirst    = 10.5
yinc      = 1
GRIDEOF
mv "${GRID_D1}.$$" "$GRID_D1"
fi
export G=9.80665
activate_python
REDUCE="${SCRIPTS}/pre_process/model_hw_composite.py"

cdo_to() { out=$1; shift; cdo -s -O "$@" "${out}.tmp" && mv "${out}.tmp" "$out"; }
export -f cdo_to

case $DS in
# --------------------------------------------------------------------------
mpige)
    export STEM=mpige D=${MW}/mpige
    export CMIP=/pool/data/CMIP6/data/CMIP/MPI-M/MPI-ESM1-2-LR/historical
    export SCEN=/pool/data/CMIP6/data/ScenarioMIP/MPI-M/MPI-ESM1-2-LR/ssp245
    export Y0=1940 Y1=${REF_YEAR}
    mkdir -p "$D"
    export WO=${D}/wgt_oce.nc WA=${D}/wgt_atm.nc
    [ -s "$WO" ] || cdo -s gencon,"$GRID_D1" -seltimestep,1 \
        $(ls ${CMIP}/r1i1p1f1/Oday/tos/gn/v*/tos_*_19900101-20091231.nc) "$WO"
    [ -s "$WA" ] || cdo -s gencon,"$GRID_D1" -seltimestep,1 \
        $(ls ${CMIP}/r1i1p1f1/day/pr/gn/v*/pr_*_19900101-20091231.nc) "$WA"
    # one (member, variable, source file): split into years, May-Sep, Y0-Y1
    one_file() {
        set -e    # a failed cdo must fail the job (GNU parallel only sees the return code)
        m=$1; v=$2; f=$3
        span=${f##*_}; a=${span:0:4}; b=${span:9:4}
        [ "$b" -ge "$Y0" ] && [ "$a" -le "$Y1" ] || return 0
        lo=$(( a > Y0 ? a : Y0 )); hi=$(( b < Y1 ? b : Y1 ))
        [ -s "${D}/r${m}/${v}_${hi}.nc" ] && return 0       # last year of the span done
        pre="${D}/r${m}/${v}_"
        case $v in
            sst) cdo -s -O splityear -remap,"$GRID_D1","$WO" -selmon,5/9 -selyear,${lo}/${hi} "$f" "$pre" ;;
            pr)  cdo -s -O splityear -mulc,86400 -remap,"$GRID_D1","$WA" -selmon,5/9 -selyear,${lo}/${hi} "$f" "$pre" ;;
            thf) cdo -s -O splityear -setname,thf -mulc,-1 -remap,"$GRID_D1","$WA" -add \
                     -selmon,5/9 -selyear,${lo}/${hi} "$f" \
                     -selmon,5/9 -selyear,${lo}/${hi} "${f//hfls/hfss}" "$pre" ;;
            z)   cdo -s -O splityear -setname,z -remap,"$GRID_D1","$WA" -sellevel,25000 \
                     -selmon,5/9 -selyear,${lo}/${hi} "$f" "$pre" ;;
        esac
    }
    export -f one_file
    for m in $(seq ${MPIGE_FIRST:-1} ${MPIGE_LAST:-50}); do
        mkdir -p "${D}/r${m}"
        for spec in "sst Oday tos" "pr day pr" "thf day hfls" "z day zg"; do
            set -- $spec
            for f in ${CMIP}/r${m}i1p1f1/$2/$3/gn/v*/$3_*.nc ${SCEN}/r${m}i1p1f1/$2/$3/gn/v*/$3_*.nc; do
                echo "$m $1 $f"
            done
        done
    done | parallel -j "${MPIGE_JOBS:-48}" --colsep ' ' --halt soon,fail=1 one_file {1} {2} {3}
    MEMBERS=$(seq ${MPIGE_FIRST:-1} ${MPIGE_LAST:-50})
    ;;
# --------------------------------------------------------------------------
epoc|epocctrl)
    if [ "$DS" = epoc ]; then
        export EXP=epoc2_020 STEM=epoc2_020 Y0=1990 Y1=${REF_YEAR} HAS_Z=1
        export SRC=/work/bm1313/b383127/epoc-icon-2024.10_aerosols/experiments/epoc2_020/work
    else
        export EXP=epoc2_010 STEM=epoc2_010 Y0=1990 Y1=2024 HAS_Z=0
        export SRC=/work/bm1313/b383127/epoc-icon-2024.10/experiments/epoc2_010/work
    fi
    export D=${MW}/${STEM}
    mkdir -p "${D}/r1"
    export OCE_GRID=/pool/data/ICON/grids/public/mpim/0045/icon_grid_0045_R02B09_O.nc
    export ATM_GRID=/pool/data/ICON/grids/public/mpim/0054/icon_grid_0054_R02B08_G.nc
    ref=$(ls ${SRC}/run_20000701T*/${EXP}_oce_2d_1d_mean_20000701T*.nc)
    aref=$(ls ${SRC}/run_20000701T*/${EXP}_atm_2d_1d_mean_20000701T*.nc)
    # land cells exactly 0, no _FillValue: static mask, weights from the masked field
    # per run, not shared: the two runs are submitted together and would race on one file
    export MASK=${D}/landmask.nc WO=${D}/wgt_oce_d1.nc WA=${D}/wgt_atm_d1.nc
    [ -s "$MASK" ] || cdo -s -O -gtc,-100 -setctomiss,0 -sellevidx,1 -selname,to -seltimestep,1 "$ref" "$MASK"
    [ -s "$WO" ] || cdo -s gencon,"$GRID_D1" -setgrid,"$OCE_GRID" -ifthen "$MASK" \
        -sellevidx,1 -selname,to -seltimestep,1 "$ref" "$WO"
    [ -s "$WA" ] || cdo -s gencon,"$GRID_D1" -setgrid,"$ATM_GRID" -selname,pr -seltimestep,1 "$aref" "$WA"
    epoc_year() {
        set -e    # a failed cdo must fail the job (GNU parallel only sees the return code)
        y=$1; o=${D}/r1
        if [ ! -s "${o}/sst_${y}.nc" ]; then
            files=$(for m in 05 06 07 08 09; do ls ${SRC}/run_${y}${m}01T*/${EXP}_oce_2d_1d_mean_*.nc; done)
            [ "$(echo $files | wc -w)" -eq 10 ] || { echo "ERROR: ${EXP} ${y} oce files" >&2; return 1; }
            cdo_to "${o}/sst_${y}.nc" -setname,sst -shifttime,-1day -remap,"$GRID_D1","$WO" \
                -setgrid,"$OCE_GRID" -ifthen "$MASK" -select,name=to,levidx=1 [ $files ]
        fi
        files=$(for m in 05 06 07 08 09; do ls ${SRC}/run_${y}${m}01T*/${EXP}_atm_2d_1d_mean_*.nc; done)
        [ "$(echo $files | wc -w)" -eq 10 ] || { echo "ERROR: ${EXP} ${y} atm files" >&2; return 1; }
        [ -s "${o}/pr_${y}.nc" ] || cdo_to "${o}/pr_${y}.nc" -shifttime,-1day -mulc,86400 \
            -remap,"$GRID_D1","$WA" -setgrid,"$ATM_GRID" -select,name=pr [ $files ]
        [ -s "${o}/thf_${y}.nc" ] || cdo_to "${o}/thf_${y}.nc" -shifttime,-1day \
            -remap,"$GRID_D1","$WA" -setgrid,"$ATM_GRID" -expr,'thf=hfls+hfss' \
            -select,name=hfls,hfss [ $files ]
        if [ "$HAS_Z" = 1 ] && [ ! -s "${o}/z_${y}.nc" ]; then
            # day files hold 00..18 UTC of their day; 1 May 00 UTC sits in April's directory
            files="$(ls ${SRC}/run_${y}0401T*/${EXP}_atm_pl_6h_inst_${y}0501T*.nc) \
                   $(for m in 05 06 07 08 09; do ls ${SRC}/run_${y}${m}01T*/${EXP}_atm_pl_6h_inst_*.nc; done)"
            cdo_to "${o}/z_${y}.nc" -setname,z -selmon,5/9 -daymean -divc,$G \
                -remap,"$GRID_D1","$WA" -setgrid,"$ATM_GRID" -select,name=gpsm,level=30000 [ $files ]
        fi
    }
    export -f epoc_year
    # ~4.3 GB per cdo process while the ocean grid is attached
    parallel -j "$JOBS" --halt soon,fail=1 epoc_year ::: $(seq ${YEARS_FROM:-$Y0} ${YEARS_TO:-$Y1})
    MEMBERS=1
    ;;
# --------------------------------------------------------------------------
eerie|eeriectrl)
    CMOR=/work/bm1344/DKRZ/CMOR/EERIE/HighResMIP/MPI-M/ICON-ESM-ER
    if [ "$DS" = eerie ]; then
        export STEM=eerie_hist_ssp245 Y0=1975 Y1=2020
        export CMOR_DIRS="${CMOR}/hist-1950/r1i1p1f1 ${CMOR}/highres-future-ssp245/r1i1p1f1"
    else
        export STEM=eerie_control Y0=1950 Y1=2050
        export CMOR_DIRS=/pool/data/EERIE/EERIE/MPI-M/ICON-ESM-ER/eerie-control-1950/r1i1p1f1
    fi
    export D=${MW}/${STEM}
    mkdir -p "${D}/r1"
    # some variables sit in two version directories with the same years: newest version only
    cmor_file() {
        for c in $CMOR_DIRS; do
            v=$(ls -d ${c}/$1/$2/gr/v* 2>/dev/null | sort | tail -1)
            [ -n "$v" ] && ls ${v}/$2_*_${3}0101-${3}1231.nc 2>/dev/null || true
        done
    }
    export -f cmor_file
    first() { cmor_file "$1" "$2" 2000 | head -1; }
    export WO=${D}/wgt_cmor_oce.nc WA=${D}/wgt_cmor_atm.nc
    [ -s "$WO" ] || cdo -s gencon,"$GRID_D1" -seltimestep,1 "$(first Oday tos)" "$WO"
    [ -s "$WA" ] || cdo -s gencon,"$GRID_D1" -seltimestep,1 "$(first day pr)" "$WA"
    cmor_year() {
        set -e    # a failed cdo must fail the job (GNU parallel only sees the return code)
        y=$1; o=${D}/r1
        tos=$(cmor_file Oday tos $y); pr=$(cmor_file day pr $y)
        hl=$(cmor_file day hfls $y); hs=$(cmor_file day hfss $y); zg=$(cmor_file HRday zg19 $y)
        for f in "$tos" "$pr" "$hl" "$hs"; do
            [ "$(echo $f | wc -w)" -eq 1 ] || { echo "ERROR: ${STEM} ${y} CMOR files" >&2; return 1; }
        done
        [ -s "${o}/sst_${y}.nc" ] || cdo_to "${o}/sst_${y}.nc" -setname,sst -remap,"$GRID_D1","$WO" -selmon,5/9 "$tos"
        [ -s "${o}/pr_${y}.nc" ] || cdo_to "${o}/pr_${y}.nc" -mulc,86400 -remap,"$GRID_D1","$WA" -selmon,5/9 "$pr"
        [ -s "${o}/thf_${y}.nc" ] || cdo_to "${o}/thf_${y}.nc" -setname,thf -mulc,-1 \
            -remap,"$GRID_D1","$WA" -add -selmon,5/9 "$hl" -selmon,5/9 "$hs"
        # zg19 only for some years (control 2000-2025): skipped where absent
        if [ -n "$zg" ] && [ ! -s "${o}/z_${y}.nc" ]; then
            cdo_to "${o}/z_${y}.nc" -setname,z -remapcon,"$GRID_D1" -sellevel,30000 -selmon,5/9 "$zg"
        fi
    }
    export -f cmor_year
    parallel -j 32 --halt soon,fail=1 cmor_year ::: $(seq ${YEARS_FROM:-$Y0} ${YEARS_TO:-$Y1})
    MEMBERS=1
    if [ "$DS" = eerie ]; then
        export RAW=/work/bm1344/k202193/ICON
        ref=$(ls ${RAW}/erc2024/postprocessing/interpolation/oce_2d_1d_mean_remap025/run_20000701T*/*_20000701T*.nc)
        aref=$(ls ${RAW}/erc2024/postprocessing/interpolation/atm_2d_1d_mean_remap025/run_20000701T*/*_20000701T*.nc)
        export WRO=${D}/wgt_raw_oce.nc WRA=${D}/wgt_raw_atm.nc
        [ -s "$WRO" ] || cdo -s gencon,"$GRID_D1" -sellevidx,1 -selname,to -seltimestep,1 "$ref" "$WRO"
        [ -s "$WRA" ] || cdo -s gencon,"$GRID_D1" -selname,pr -seltimestep,1 "$aref" "$WRA"
        raw_year() {
            set -e    # a failed cdo must fail the job (GNU parallel only sees the return code)
            exp=$1; m=$2; y=$3
            B=${RAW}/${exp}/postprocessing/interpolation; o=${D}/r${m}
            mkdir -p "$o"
            if [ ! -s "${o}/sst_${y}.nc" ]; then
                files=$(for mo in 05 06 07 08 09; do ls ${B}/{,SSP245/}oce_2d_1d_mean_remap025/run_${y}${mo}01T*/*.nc 2>/dev/null || true; done)
                [ "$(echo $files | wc -w)" -eq 10 ] || { echo "ERROR: ${exp} ${y} oce files" >&2; return 1; }
                cdo_to "${o}/sst_${y}.nc" -setname,sst -shifttime,-1day -remap,"$GRID_D1","$WRO" \
                    -select,name=to,levidx=1 [ $files ]
            fi
            files=$(for mo in 05 06 07 08 09; do ls ${B}/{,SSP245/}atm_2d_1d_mean_remap025/run_${y}${mo}01T*/*.nc 2>/dev/null || true; done)
            [ "$(echo $files | wc -w)" -eq 10 ] || { echo "ERROR: ${exp} ${y} atm files" >&2; return 1; }
            [ -s "${o}/pr_${y}.nc" ] || cdo_to "${o}/pr_${y}.nc" -shifttime,-1day -mulc,86400 \
                -remap,"$GRID_D1","$WRA" -select,name=pr [ $files ]
            [ -s "${o}/thf_${y}.nc" ] || cdo_to "${o}/thf_${y}.nc" -shifttime,-1day \
                -remap,"$GRID_D1","$WRA" -expr,'thf=hfls+hfss' -select,name=hfls,hfss [ $files ]
        }
        export -f raw_year
        parallel -j 32 --halt soon,fail=1 raw_year ::: erc2023 erc2024 :::+ 2 3 ::: $(seq $Y0 $Y1)
        MEMBERS="1 2 3"
    fi
    ;;
# --------------------------------------------------------------------------
sap0006)
    export STEM=sap0006 D=${MW}/sap0006 SAPW=${WORK_BASE}/sap0006 Y0=1961 Y1=2049
    mkdir -p "${D}/r1" "$SAPW"
    BASEPY="env PYTHONNOUSERSITE=1 /sw/spack-levante/mambaforge-23.1.0-1-Linux-x86_64-3boc6i/bin/python3"
    [ -s "${SAPW}/hp256_centres.nc" ] || cdo -s -f nc -remapnn,hp256_nested \
        -expr,'clon=clon(const);clat=clat(const)' -const,1,r3600x1800 "${SAPW}/hp256_centres.nc"
    echo "=== extracting daily to / pr / hfls / hfss from the zarr store ==="
    parallel -j "${SAP_JOBS:-24}" $BASEPY "${SCRIPTS}/pre_process/extract_sap0006.py" maps "$SAPW" {} \
        ::: $(seq $Y0 $Y1) 2>&1 | grep -v -i warn || true
    # HEALPix has no stored cell corners: cdo needs --force for conservative weights
    export WO=${D}/wgt_hp256_oce.nc WA=${D}/wgt_hp256_atm.nc
    [ -s "$WO" ] || cdo -s --force gencon,"$GRID_D1" -setgrid,hp256_nested -seltimestep,1 \
        "${SAPW}/maps_hp/to_${Y0}.nc" "$WO"
    [ -s "$WA" ] || cdo -s --force gencon,"$GRID_D1" -setgrid,hp256_nested -seltimestep,1 \
        "${SAPW}/maps_hp/pr_${Y0}.nc" "$WA"
    sap_year() {
        set -e    # a failed cdo must fail the job (GNU parallel only sees the return code)
        y=$1; o=${D}/r1; h=${SAPW}/maps_hp
        [ -s "${o}/sst_${y}.nc" ] || cdo_to "${o}/sst_${y}.nc" -setname,sst -remap,"$GRID_D1","$WO" \
            -setgrid,hp256_nested "${h}/to_${y}.nc"
        [ -s "${o}/pr_${y}.nc" ] || cdo_to "${o}/pr_${y}.nc" -mulc,86400 -remap,"$GRID_D1","$WA" \
            -setgrid,hp256_nested "${h}/pr_${y}.nc"
        [ -s "${o}/thf_${y}.nc" ] || cdo_to "${o}/thf_${y}.nc" -setname,thf -remap,"$GRID_D1","$WA" \
            -setgrid,hp256_nested -add "${h}/hfls_${y}.nc" "${h}/hfss_${y}.nc"
    }
    export -f sap_year
    parallel -j 32 --halt soon,fail=1 sap_year ::: $(seq $Y0 $Y1)
    MEMBERS=1
    ;;
*)
    echo "unknown dataset $DS" >&2; exit 1 ;;
esac

echo "=== ${DS}: $(ls ${D}/r*/*_????.nc | wc -l) member-variable-years on GRID_D1 ==="
if [ "${SKIP_REDUCE:-0}" = 1 ]; then echo "=== reduction skipped (SKIP_REDUCE=1) ==="; exit 0; fi
echo "=== reduce members to heatwave composites and box series ==="
parallel -j "${REDUCE_JOBS:-25}" --halt soon,fail=1 python3 "$REDUCE" member "$DS" "$D" {} ::: $MEMBERS
python3 "$REDUCE" stack "$DS" "$D" $MEMBERS
echo "=== done ${DS} ==="
