from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from spectra_translator.analysis.candidate_ranking import hierarchical_candidate_bootstrap
from spectra_translator.analysis.common import analysis_dirs
from spectra_translator.analysis.statistics import (
    PRIMARY_CONTRASTS,
    hierarchical_paired_bootstrap,
)


def analyze_uncertainty(config: dict[str, Any]) -> list[Path]:
    """Recompute publication uncertainty summaries from frozen per-sample results."""
    root = Path(config.get("output_root", "outputs"))
    n_bootstrap = int(config.get("bootstrap_replicates", 5000))
    bootstrap_seed = int(config.get("bootstrap_seed", 42))
    outputs = []

    information_dir, tables_dir = analysis_dirs(config, "information_effects")
    per_sample_path = information_dir / "per_sample_metrics.csv.gz"
    if not per_sample_path.exists():
        raise FileNotFoundError(per_sample_path)
    frames = pd.read_csv(
        per_sample_path,
        usecols=["model", "direction", "seed", "sample_row", "rmse"],
    )
    hierarchical_rows = []
    seed_rows = []
    for direction in sorted(frames.direction.unique()):
        direction_frame = frames[frames.direction == direction]
        for reference, candidate, estimand in PRIMARY_CONTRASTS:
            left = direction_frame[direction_frame.model == reference]
            right = direction_frame[direction_frame.model == candidate]
            if left.empty or right.empty:
                continue
            left_pivot = left.pivot(index="sample_row", columns="seed", values="rmse")
            right_pivot = right.pivot(index="sample_row", columns="seed", values="rmse")
            common_rows = left_pivot.index.intersection(right_pivot.index)
            common_seeds = left_pivot.columns.intersection(right_pivot.columns)
            left_matrix = left_pivot.loc[common_rows, common_seeds].to_numpy(dtype=float)
            right_matrix = right_pivot.loc[common_rows, common_seeds].to_numpy(dtype=float)
            result = hierarchical_paired_bootstrap(
                left_matrix,
                right_matrix,
                n_bootstrap=n_bootstrap,
                seed=bootstrap_seed,
            )
            hierarchical_rows.append(
                {
                    "direction": direction,
                    "estimand": estimand,
                    "reference": reference,
                    "candidate": candidate,
                    "metric": "rmse",
                    "effect_definition": "mean molecule-level RMSE(reference) - mean molecule-level RMSE(candidate)",
                    **result,
                }
            )
            for seed_value, effect in zip(
                common_seeds,
                left_matrix.mean(axis=0) - right_matrix.mean(axis=0),
            ):
                seed_rows.append(
                    {
                        "direction": direction,
                        "estimand": estimand,
                        "reference": reference,
                        "candidate": candidate,
                        "metric": "rmse",
                        "seed": int(seed_value),
                        "mean_effect": float(effect),
                        "positive_effect": bool(effect > 0),
                    }
                )
    for table, name in (
        (pd.DataFrame(hierarchical_rows), "hierarchical_rmse_effects.csv"),
        (pd.DataFrame(seed_rows), "seed_level_rmse_effects.csv"),
    ):
        analysis_path = information_dir / name
        publication_path = tables_dir / name
        table.to_csv(analysis_path, index=False)
        table.to_csv(publication_path, index=False)
        outputs.extend([analysis_path, publication_path])

    candidate_dir, _ = analysis_dirs(config, "candidate_ranking")
    candidate_path = candidate_dir / "candidate_ranks.csv.gz"
    if not candidate_path.exists():
        raise FileNotFoundError(candidate_path)
    candidate = pd.read_csv(candidate_path)
    candidate_rows = []
    for (model, direction), group in candidate.groupby(["model", "direction"]):
        for metric in ("fractional_top1", "reciprocal_rank", "normalized_rank", "top5"):
            result = hierarchical_candidate_bootstrap(group, metric, n_bootstrap=n_bootstrap, seed=bootstrap_seed)
            candidate_rows.append(
                {
                    "model": model,
                    "direction": direction,
                    "metric": metric,
                    "resampling_unit": "training seed and exact molecular-formula candidate group",
                    **result,
                }
            )
    candidate_intervals = pd.DataFrame(candidate_rows)
    for path in (
        candidate_dir / "candidate_group_bootstrap_intervals.csv",
        tables_dir / "candidate_group_bootstrap_intervals.csv",
    ):
        candidate_intervals.to_csv(path, index=False)
        outputs.append(path)

    generalization_dir, _ = analysis_dirs(config, "generalization")
    effects_path = generalization_dir / "paired_rmse_effects.csv"
    if not effects_path.exists():
        raise FileNotFoundError(effects_path)
    effects = pd.read_csv(effects_path)
    targeted = effects[effects.split != "bemis_murcko_scaffold"]
    descriptive_rows = []
    for (model, direction), group in targeted.groupby(["model", "direction"]):
        values = group.mean_effect.to_numpy(dtype=float)
        descriptive_rows.append(
            {
                "model": model,
                "direction": direction,
                "n_targeted_holdouts": int(len(values)),
                "unweighted_mean_effect": float(values.mean()),
                "median_effect": float(np.median(values)),
                "minimum_effect": float(values.min()),
                "maximum_effect": float(values.max()),
                "positive_holdout_count": int(np.sum(values > 0)),
                "negative_holdout_count": int(np.sum(values < 0)),
                "positive_holdout_fraction": float(np.mean(values > 0)),
                "summary_type": "descriptive; targeted holdouts overlap and are not exchangeable replicates",
            }
        )
    targeted_summary = pd.DataFrame(descriptive_rows)
    for path in (
        generalization_dir / "targeted_holdout_summary.csv",
        tables_dir / "targeted_holdout_summary.csv",
    ):
        targeted_summary.to_csv(path, index=False)
        outputs.append(path)
    return outputs
