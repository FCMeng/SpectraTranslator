#!/bin/bash

set -euo pipefail

REPOSITORY_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPOSITORY_ROOT}"
mkdir -p workflows/slurm/logs

INFORMATION_JOB="$(sbatch --parsable workflows/slurm/analysis_information_effects.sbatch)"
INFERENCE_JOB="$(sbatch --parsable workflows/slurm/analysis_inference_ablations.sbatch)"
RANKING_JOB="$(sbatch --parsable workflows/slurm/analysis_candidate_ranking.sbatch)"
COMPUTE_JOB="$(sbatch --parsable workflows/slurm/analysis_compute_cost.sbatch)"

INFORMATION_JOB="${INFORMATION_JOB%%;*}"
INFERENCE_JOB="${INFERENCE_JOB%%;*}"
RANKING_JOB="${RANKING_JOB%%;*}"
COMPUTE_JOB="${COMPUTE_JOB%%;*}"
RANKING_COLLECT_JOB="$(sbatch --parsable \
  --dependency="afterok:${RANKING_JOB}" \
  workflows/slurm/analysis_candidate_ranking_collect.sbatch)"
RANKING_COLLECT_JOB="${RANKING_COLLECT_JOB%%;*}"

printf 'information_effects=%s\n' "${INFORMATION_JOB}"
printf 'inference_ablations=%s\n' "${INFERENCE_JOB}"
printf 'candidate_ranking=%s\n' "${RANKING_JOB}"
printf 'candidate_ranking_collect=%s\n' "${RANKING_COLLECT_JOB}"
printf 'compute_cost=%s\n' "${COMPUTE_JOB}"
