#!/bin/bash
#SBATCH --job-name=spectra_generalization_analysis
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=workflows/slurm/logs/generalization_analysis_%j.out
#SBATCH --error=workflows/slurm/logs/generalization_analysis_%j.err

module load anaconda3
source activate spectratrans

set -euo pipefail

REPOSITORY_ROOT="${SPECTRA_REPOSITORY_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "${REPOSITORY_ROOT}"
test -f configs/analysis.yaml

python -m spectra_translator.cli.analyze \
  --analysis generalization \
  --config configs/analysis.yaml
