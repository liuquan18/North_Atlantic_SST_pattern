#!/bin/bash
#SBATCH --job-name=na2026_ep
#SBATCH --output=/work/mh0033/m300883/North_Atlantic_SST_pattern/logs/epflux.%j.out
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=0
#SBATCH --time=00:30:00
#SBATCH --account=mh0033
#
# JJA EP flux of the 2-10 day eddies at 300 hPa (EP_flux/01) from the ERA5
# daily fields of `pre_process/13_era5_daily_pl.sh ep`, then figure 30.
#   jid=$(sbatch --parsable scripts/pre_process/13_era5_daily_pl.sh ep)
#   sbatch --dependency=afterok:$jid scripts/EP_flux/run_epflux.sh

set -euo pipefail
SCRIPTS=${NA2026_SCRIPTS:-/work/mh0033/m300883/North_Atlantic_SST_pattern/scripts}
source "${SCRIPTS}/config.sh"
activate_python
cd "$PROJECT_ROOT"

python3 "${SCRIPTS}/EP_flux/01_era5_epflux300.py"
python3 "${SCRIPTS}/heatwave_stat_ploting/fig30_era5_epflux_composite.py"
