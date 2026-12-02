#!/bin/bash
#SBATCH --job-name=hw_boxmean
#SBATCH --output=/work/mh0033/m300883/North_Atlantic_SST_pattern/logs/hw_boxmean.%j.out
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --account=mh0033
#
# Daily regional heatwave box fraction (09_heatwave_boxmean.py) for several
# datasets at once, one python process per dataset (GNU parallel), e.g. for the
# model composites of fig 46:
#
#   sbatch 10_heatwave_boxmean_models.sh EERIE EERIE-ctrl MPI-GE ICON-sap-ctrl
#
# Keys are those of src/heatwave.py DATASETS. Needs the daily Tmax of the
# matching Tmax stage on scratch (02, 03, 04, 06, 07, pre_process/07_sap0006.sh).
# Cost: ~2 min per 0.25 deg dataset; MPI-GE (50 members, native grid) ~10 min.
# Output: data/heatwave_boxmean/<stem>_heatwave_boxmean.nc
set -euo pipefail
SCRIPTS=${NA2026_SCRIPTS:-/work/mh0033/m300883/North_Atlantic_SST_pattern/scripts}
source "${SCRIPTS}/european_heatwave/hw_config.sh"
module load parallel 2>/dev/null || true
activate_python
[ $# -ge 1 ] || { echo "usage: 10_heatwave_boxmean_models.sh <key> [<key> ...]" >&2; exit 1; }
parallel -j 8 --halt soon,fail=1 --line-buffer \
    python3 "${SCRIPTS}/european_heatwave/09_heatwave_boxmean.py" {} ::: "$@"
echo "=== done ==="
