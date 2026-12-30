#!/bin/bash
#SBATCH --job-name=spectra_candidate_rank
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus-per-node=a100:1
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --array=0-35%12
#SBATCH --output=workflows/slurm/logs/candidate_ranking_%A_%a.out
#SBATCH --error=workflows/slurm/logs/candidate_ranking_%A_%a.err

module load anaconda3
source activate spectratrans

set -euo pipefail

REPOSITORY_ROOT="${SPECTRA_REPOSITORY_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "${REPOSITORY_ROOT}"
test -f configs/analysis.yaml

python -m spectra_translator.cli.analyze \
  --analysis candidate_ranking_shard \
  --config configs/analysis.yaml
