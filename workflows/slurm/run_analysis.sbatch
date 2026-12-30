#!/bin/bash
#SBATCH --job-name=spectra_analysis
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus-per-node=a100:1
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=workflows/slurm/logs/analysis_%j.out
#SBATCH --error=workflows/slurm/logs/analysis_%j.err

module load anaconda3
source activate spectratrans

set -euo pipefail

REPOSITORY_ROOT="${SPECTRA_REPOSITORY_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "${REPOSITORY_ROOT}"
test -f configs/analysis.yaml

: "${SPECTRA_ANALYSIS:?Set SPECTRA_ANALYSIS to a registered analysis name}"
python -m spectra_translator.cli.analyze \
  --analysis "${SPECTRA_ANALYSIS}" \
  --config configs/analysis.yaml
