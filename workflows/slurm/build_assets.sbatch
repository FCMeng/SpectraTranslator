#!/bin/bash
#SBATCH --job-name=spectra_assets
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=workflows/slurm/logs/assets_%j.out
#SBATCH --error=workflows/slurm/logs/assets_%j.err

module load anaconda3
source activate spectratrans

set -euo pipefail

REPOSITORY_ROOT="${SPECTRA_REPOSITORY_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "${REPOSITORY_ROOT}"
test -f configs/analysis.yaml

python -m spectra_translator.cli.assets \
  build \
  --config configs/analysis.yaml
