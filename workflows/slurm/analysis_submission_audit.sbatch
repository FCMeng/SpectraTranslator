#!/bin/bash
#SBATCH --job-name=spectra_submission_audit
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=192G
#SBATCH --time=48:00:00
#SBATCH --output=workflows/slurm/logs/submission_audit_%j.out
#SBATCH --error=workflows/slurm/logs/submission_audit_%j.err

set -euo pipefail

module load anaconda3
source activate spectratrans

ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$ROOT"
test -f configs/analysis.yaml

python -m spectra_translator.cli.analyze \
  --analysis submission_audit \
  --config configs/analysis.yaml
