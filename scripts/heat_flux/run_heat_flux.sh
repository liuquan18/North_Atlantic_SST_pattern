#!/bin/bash
#SBATCH --job-name=na2026_vth
#SBATCH --output=/work/mh0033/m300883/North_Atlantic_SST_pattern/logs/heat_flux.%j.out
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=0
#SBATCH --time=00:30:00
#SBATCH --account=mh0033
#
# JJA transient and stationary eddy heat flux at 850 hPa and its second
# meridional derivative (heat_flux/01) from the ERA5 daily fields of
# `pre_process/13_era5_daily_pl.sh heat`, then figure 31 for theta and theta_e.
#   jid=$(sbatch --parsable scripts/pre_process/13_era5_daily_pl.sh heat)
#   sbatch --dependency=afterok:$jid scripts/heat_flux/run_heat_flux.sh

set -euo pipefail
SCRIPTS=${NA2026_SCRIPTS:-/work/mh0033/m300883/North_Atlantic_SST_pattern/scripts}
source "${SCRIPTS}/config.sh"
activate_python
cd "$PROJECT_ROOT"

python3 "${SCRIPTS}/heat_flux/01_era5_vth850.py"
python3 "${SCRIPTS}/heatwave_stat_ploting/fig31_era5_vth850_d2y2_composite.py"
python3 "${SCRIPTS}/heatwave_stat_ploting/fig31_era5_vth850_d2y2_composite.py" etheta
