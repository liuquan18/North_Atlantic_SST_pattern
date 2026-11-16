#!/bin/bash
#SBATCH --job-name=na2026_eke
#SBATCH --output=/work/mh0033/m300883/North_Atlantic_SST_pattern/logs/eke_egr.%j.out
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=0
#SBATCH --time=00:30:00
#SBATCH --account=mh0033
#
# JJA EKE at 500 hPa (EKE/01) and Eady growth rate at 850 hPa
# (baroclinicity/01) from the ERA5 daily fields of pre_process/13, side by
# side, then figure 29. Submit after 13, e.g.
#   jid=$(sbatch --parsable scripts/pre_process/13_era5_daily_pl.sh)
#   sbatch --dependency=afterok:$jid scripts/EKE/run_eke_egr.sh

set -euo pipefail
SCRIPTS=${NA2026_SCRIPTS:-/work/mh0033/m300883/North_Atlantic_SST_pattern/scripts}
source "${SCRIPTS}/config.sh"
activate_python
cd "$PROJECT_ROOT"

python3 "${SCRIPTS}/EKE/01_era5_eke500.py" & p1=$!
python3 "${SCRIPTS}/baroclinicity/01_era5_egr850.py" & p2=$!
wait $p1
wait $p2
python3 "${SCRIPTS}/heatwave_stat_ploting/fig29_era5_egr_eke_composite.py"
