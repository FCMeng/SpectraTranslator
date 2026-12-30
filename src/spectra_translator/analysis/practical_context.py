from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from spectra_translator.analysis.common import analysis_dirs, per_sample_frame, run_rows
from spectra_translator.analysis.statistics import paired_bootstrap


def analyze_practical_context(config: dict[str, Any]) -> list[Path]:
    """Summarize equally tuned model families as context, without assigning a universal rank."""

    output: list[dict[str, Any]] = []
    run_manifest_rows = run_rows(config, "optimized_final")
    for row in run_manifest_rows:
        path = Path(row["output_dir"]) / "eval_test" / "metrics.json"
        metrics = json.loads(path.read_text(encoding="utf-8"))
        output.append(
            {
                "model": row["model"],
                "direction": row["direction"],
                "seed": int(row["seed"]),
                **metrics,
            }
        )
    detail = pd.DataFrame(output)
    summary = detail.groupby(["model", "direction"], as_index=False).agg(
        rmse_mean=("rmse", "mean"),
        rmse_sd=("rmse", "std"),
        mae_mean=("mae", "mean"),
        mae_sd=("mae", "std"),
        cosine_mean=("cosine_similarity", "mean"),
        cosine_sd=("cosine_similarity", "std"),
        distinct_peak_f1_mean=("distinct_peak_f1", "mean"),
        distinct_peak_f1_sd=("distinct_peak_f1", "std"),
    )
    st = summary[summary.model == "st"].set_index("direction").rmse_mean
    summary["rmse_improvement_over_st_percent"] = summary.apply(
        lambda row: 100.0 * (st.loc[row.direction] - row.rmse_mean) / st.loc[row.direction], axis=1
    )
    analysis_dir, tables_dir = analysis_dirs(config, "practical_context")
    detail_path = analysis_dir / "optimized_seed_metrics.csv"
    summary_path = analysis_dir / "optimized_family_context.csv"
    publication_path = tables_dir / "optimized_family_context.csv"
    detail.to_csv(detail_path, index=False)
    summary.to_csv(summary_path, index=False)
    summary.to_csv(publication_path, index=False)
    per_sample = pd.concat([per_sample_frame(row) for row in run_manifest_rows], ignore_index=True)
    effect_rows = []
    for direction in sorted(per_sample.direction.unique()):
        block = per_sample[per_sample.direction == direction]
        reference = block[block.model == "st"].pivot(index="sample_row", columns="seed", values="rmse").mean(axis=1)
        for model in sorted(value for value in block.model.unique() if value != "st"):
            candidate = block[block.model == model].pivot(index="sample_row", columns="seed", values="rmse").mean(axis=1)
            common = reference.index.intersection(candidate.index)
            effect_rows.append(
                {
                    "model": model,
                    "direction": direction,
                    **paired_bootstrap(
                        reference.loc[common].to_numpy(),
                        candidate.loc[common].to_numpy(),
                        n_bootstrap=int(config.get("bootstrap_replicates", 5000)),
                        seed=int(config.get("bootstrap_seed", 42)),
                    ),
                }
            )
    effects = pd.DataFrame(effect_rows)
    effects_path = analysis_dir / "optimized_paired_effects_vs_st.csv"
    effects_publication = tables_dir / "optimized_paired_effects_vs_st.csv"
    effects.to_csv(effects_path, index=False)
    effects.to_csv(effects_publication, index=False)
    return [detail_path, summary_path, publication_path, effects_path, effects_publication]
