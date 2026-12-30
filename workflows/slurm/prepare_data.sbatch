#!/bin/bash
#SBATCH --job-name=spectra_data
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=workflows/slurm/logs/prepare_data_%j.out
#SBATCH --error=workflows/slurm/logs/prepare_data_%j.err

module load anaconda3
source activate spectratrans

set -euo pipefail
mkdir -p workflows/slurm/logs
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
spectra-data prepare --config configs/data.yaml
spectra-data audit --config configs/data.yaml
