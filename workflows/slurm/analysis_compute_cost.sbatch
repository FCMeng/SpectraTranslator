#!/bin/bash
#SBATCH --job-name=spectra_compute_cost
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=workflows/slurm/logs/compute_cost_%j.out
#SBATCH --error=workflows/slurm/logs/compute_cost_%j.err

module load anaconda3
source activate spectratrans

set -euo pipefail

REPOSITORY_ROOT="${SPECTRA_REPOSITORY_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "${REPOSITORY_ROOT}"
test -f configs/analysis.yaml

python -m spectra_translator.cli.analyze \
  --analysis compute_cost \
  --config configs/analysis.yaml
