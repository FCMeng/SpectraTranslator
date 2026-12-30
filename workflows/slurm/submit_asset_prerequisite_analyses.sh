#!/bin/bash

set -euo pipefail

REPOSITORY_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPOSITORY_ROOT}"
mkdir -p workflows/slurm/logs

CPU_ANALYSES=(
  frequency_scaffold
  chemical_resolution
  hyperparameter_search
  model_design
)
GPU_ANALYSES=(
  valid_strings
  attention
)

JOB_IDS=()
for analysis in "${CPU_ANALYSES[@]}"; do
  job_id="$(
    sbatch --parsable \
      --export="ALL,SPECTRA_ANALYSIS=${analysis}" \
      --job-name="spectra_${analysis}" \
      --output="workflows/slurm/logs/${analysis}_%j.out" \
      --error="workflows/slurm/logs/${analysis}_%j.err" \
      workflows/slurm/run_analysis_cpu.sbatch
  )"
  job_id="${job_id%%;*}"
  JOB_IDS+=("${job_id}")
  printf '%s=%s\n' "${analysis}" "${job_id}"
done

for analysis in "${GPU_ANALYSES[@]}"; do
  job_id="$(
    sbatch --parsable \
      --export="ALL,SPECTRA_ANALYSIS=${analysis}" \
      --job-name="spectra_${analysis}" \
      --output="workflows/slurm/logs/${analysis}_%j.out" \
      --error="workflows/slurm/logs/${analysis}_%j.err" \
      workflows/slurm/run_analysis.sbatch
  )"
  job_id="${job_id%%;*}"
  JOB_IDS+=("${job_id}")
  printf '%s=%s\n' "${analysis}" "${job_id}"
done

DEPENDENCY="$(IFS=:; printf '%s' "${JOB_IDS[*]}")"
asset_job="$(
  sbatch --parsable \
    --dependency="afterok:${DEPENDENCY}" \
    workflows/slurm/build_assets.sbatch
)"
asset_job="${asset_job%%;*}"
printf 'publication_assets=%s dependency=afterok:%s\n' "${asset_job}" "${DEPENDENCY}"
