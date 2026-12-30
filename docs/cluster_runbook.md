# Cluster runbook

Use one directory as the cluster repository root. Install the environment once, place the QMe14S source files under `data/raw/qme14s`, and run all commands from the repository root.

GPU jobs request one A100 with `--gpus-per-node=a100:1` and one CPU task. Training therefore uses `num_workers: 0`; data loading and deterministic source augmentation execute in the training process. If profiling later shows that the A100 is input-starved, increase `cpus_per_task` and `num_workers` together and rerun the preflight rather than changing only one of them.

## Data and preflight

```bash
sbatch workflows/slurm/prepare_data.sbatch
spectra-campaign generate --stage preflight
spectra-campaign submit --stage preflight
spectra-campaign check --stage preflight
spectra-campaign collect --stage preflight
spectra-campaign generate --stage backbone
spectra-campaign submit --stage backbone
spectra-campaign check --stage backbone
spectra-campaign collect --stage backbone
```

Preflight collection writes `outputs/preflight/selected_protocol.json`; backbone collection writes `outputs/preflight/selected_backbone.json`. Effective batch size is selected by minimum mean validation RMSE over complete paired model-direction-seed comparisons. The largest memory-safe physical batch not exceeding that effective batch is then used. Inspect both files before scientific tuning.

## Random-split campaigns

For each stage, generate, submit, check, and collect before generating a dependent stage:

```text
matched_tuning -> matched_final
optimized_tuning -> optimized_final
fingerprint_sensitivity
```

The matched campaign fixes the shared selected backbone for every molecular-information control; only learning rate and weight decay vary. `capacity_st` is the deliberate exception because its source-only backbone is resized to match SMILESCross-ST within 5%. The optimized campaign independently samples backbone and representation settings in each family using the same 48-trial budget, and is interpreted only as practical-performance context.

The expected job counts are 194 preflight runs, 96 backbone runs, 384 matched tuning runs,
160 matched final runs, 864 optimized tuning runs, 90 optimized final runs, 90 controlled
fingerprint runs, 1,250 generalization runs, and 100 robustness training runs. Arrays larger
than the configured cluster limit are emitted as bounded parts and submitted together by the CLI.
After robustness training, generate `robustness_evaluation`; it contains 2,600 inference-only
jobs (100 checkpoints times one clean reference plus 25 corruptions) and does not retrain a model.

If a check reports unsuccessful rows, inspect their logs and then resubmit only those rows:

```bash
spectra-campaign resubmit --stage matched_final --dry-run
spectra-campaign resubmit --stage matched_final
spectra-campaign check --stage matched_final
spectra-campaign collect --stage matched_final
```

Each attempt is appended to `attempt_history.jsonl` inside the run directory.
For tuning stages, resubmission re-evaluates an existing configuration-matched `best.pt`
when that checkpoint passed the prediction-stability gate; it does not retrain that trial.
A tuning checkpoint that itself failed stability is recorded as an invalid attempted trial and
is not replayed. Collection preserves invalid attempts in `matched_invalid_trials.csv` or
`optimized_invalid_trials.csv` and selects only stable completed trials. In every stage, a
numerical interruption may stop optimization only after a best checkpoint has been written.
That checkpoint is always reloaded and must pass the prediction-stability gate on validation;
final runs must also pass the held-out evaluation and seed-diversity gates. Every expected final
seed must still complete successfully, and the termination reason is retained in collected results.

After optimized tuning, run `spectra-analyze --analysis select_carry_forward`. This writes the five required roles from validation RMSE only. Inspect the selection record, then generate and run `generalization` and `robustness`.

After collecting robustness training, run:

```bash
spectra-campaign generate --stage robustness_evaluation
spectra-campaign submit --stage robustness_evaluation
spectra-campaign check --stage robustness_evaluation
spectra-campaign collect --stage robustness_evaluation
```

## Analyses

CPU-light analyses may run interactively. GPU inference analyses should use:

```bash
SPECTRA_ANALYSIS=valid_strings sbatch workflows/slurm/run_analysis.sbatch
SPECTRA_ANALYSIS=attention sbatch workflows/slurm/run_analysis.sbatch
SPECTRA_ANALYSIS=candidate_ranking sbatch workflows/slurm/run_analysis.sbatch
SPECTRA_ANALYSIS=robustness sbatch workflows/slurm/run_analysis.sbatch
SPECTRA_ANALYSIS=inference_ablations sbatch workflows/slurm/run_analysis.sbatch
```

After the FP-only stability confirmation is complete, the four affected analyses can be
submitted concurrently with:

```bash
bash workflows/slurm/submit_parallel_analyses.sh
```

This submits independent jobs for `information_effects`, `inference_ablations`,
`candidate_ranking`, and `compute_cost`. The inference-ablation and candidate-ranking jobs
request one A100 GPU; the other two are CPU-only. Each job writes its own standard-output and
error logs under `workflows/slurm/logs/`.

The remaining publication-asset prerequisites can be submitted concurrently with:

```bash
bash workflows/slurm/submit_asset_prerequisite_analyses.sh
```

The launcher submits `frequency_scaffold`, `chemical_resolution`, `hyperparameter_search`, and
`model_design` as CPU jobs, and `valid_strings` and `attention` as A100 jobs. It also submits the
asset builder with an `afterok` dependency on all six jobs, so figures are generated only when
every prerequisite succeeds.

Run the remaining registered analyses, then build assets with `sbatch workflows/slurm/build_assets.sbatch`.

The full registered set is `frequency_scaffold`, `model_design`, `hyperparameter_search`,
`inference_ablations`, `information_effects`, `practical_context`, `chemical_resolution`,
`valid_strings`, `attention`, `candidate_ranking`, `fingerprint_sensitivity`, `generalization`,
`robustness`, `compute_cost`, and `select_carry_forward`. Run `select_carry_forward` before the
dependent generalization and robustness stages; run the other analyses after their required
campaign stages have been collected. The source-zero results are inference ablations of normally
trained checkpoints and must not be described as trained structure-only models.

The completion checker is fail-closed. Do not use partial collection for publication results.
