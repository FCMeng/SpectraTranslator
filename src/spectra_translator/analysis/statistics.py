from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from spectra_translator.analysis.common import analysis_dirs, matched_final_rows, per_sample_frame


PRIMARY_CONTRASTS = (
    ("null_cross_st", "formula_cross_st", "composition"),
    ("formula_cross_st", "smiles_cross_st", "smiles_connectivity"),
    ("formula_cross_st", "selfies_cross_st", "selfies_connectivity"),
    ("smiles_st", "smiles_cross_st", "smiles_cross_attention"),
    ("selfies_st", "selfies_cross_st", "selfies_cross_attention"),
    ("st", "capacity_st", "capacity"),
    ("capacity_st", "null_cross_st", "architecture_only"),
    ("fp_only", "fp_st", "fingerprint_source_spectrum"),
    ("smiles_only", "smiles_cross_st", "smiles_source_spectrum"),
    ("fp_st", "smiles_cross_st", "smiles_vs_fingerprint"),
    ("fp_st", "selfies_cross_st", "selfies_vs_fingerprint"),
    ("smiles_cross_st", "selfies_cross_st", "string_notation"),
)


def paired_bootstrap(
    reference: np.ndarray,
    candidate: np.ndarray,
    *,
    n_bootstrap: int = 5000,
    seed: int = 42,
    lower_is_better: bool = True,
) -> dict[str, float]:
    reference = np.asarray(reference, dtype=float)
    candidate = np.asarray(candidate, dtype=float)
    if reference.shape != candidate.shape:
        raise ValueError("Paired bootstrap arrays must have identical shapes.")
    finite = np.isfinite(reference) & np.isfinite(candidate)
    reference = reference[finite]
    candidate = candidate[finite]
    if reference.size == 0:
        raise ValueError("Paired bootstrap received no finite paired observations.")
    delta = reference - candidate if lower_is_better else candidate - reference
    rng = np.random.default_rng(seed)
    bootstrap = np.empty(n_bootstrap, dtype=float)
    chunk_size = max(1, min(64, int(8_000_000 / max(len(delta), 1))))
    for start in range(0, n_bootstrap, chunk_size):
        stop = min(start + chunk_size, n_bootstrap)
        sample = rng.integers(0, len(delta), size=(stop - start, len(delta)))
        bootstrap[start:stop] = delta[sample].mean(axis=1)
    low, high = np.quantile(bootstrap, [0.025, 0.975])
    return {
        "mean_effect": float(delta.mean()),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "probability_positive": float(np.mean(bootstrap > 0)),
        "paired_observation_win_fraction": float(np.mean(delta > 0)),
        "numerical_improvement": bool(delta.mean() > 0),
        "positive_mean_effect": bool(delta.mean() > 0),
        "supported_positive_effect": bool(low > 0),
        "supported_negative_effect": bool(high < 0),
        "supported": bool(low > 0 or high < 0),
        "n_molecules": int(len(delta)),
        "n_bootstrap": int(n_bootstrap),
    }


def hierarchical_paired_bootstrap(
    reference: np.ndarray,
    candidate: np.ndarray,
    *,
    n_bootstrap: int = 5000,
    seed: int = 42,
    lower_is_better: bool = True,
) -> dict[str, Any]:
    """Resample training seeds and molecules for a paired model comparison."""
    reference = np.asarray(reference, dtype=float)
    candidate = np.asarray(candidate, dtype=float)
    if reference.shape != candidate.shape or reference.ndim != 2:
        raise ValueError("Hierarchical bootstrap arrays must have shape [molecule, seed].")
    finite_rows = np.isfinite(reference).all(axis=1) & np.isfinite(candidate).all(axis=1)
    reference = reference[finite_rows]
    candidate = candidate[finite_rows]
    if reference.size == 0:
        raise ValueError("Hierarchical bootstrap received no finite paired observations.")
    delta = reference - candidate if lower_is_better else candidate - reference
    n_molecules, n_seeds = delta.shape
    seed_effects = delta.mean(axis=0)
    rng = np.random.default_rng(seed)
    bootstrap = np.empty(n_bootstrap, dtype=float)
    batch_size = 16
    for start in range(0, n_bootstrap, batch_size):
        stop = min(start + batch_size, n_bootstrap)
        size = stop - start
        molecule_indices = rng.integers(0, n_molecules, size=(size, n_molecules))
        seed_indices = rng.integers(0, n_seeds, size=(size, n_seeds))
        sampled = delta[molecule_indices]
        sampled = np.take_along_axis(
            sampled,
            np.broadcast_to(seed_indices[:, None, :], sampled.shape),
            axis=2,
        )
        bootstrap[start:stop] = sampled.mean(axis=(1, 2))
    low, high = np.quantile(bootstrap, [0.025, 0.975])
    return {
        "mean_effect": float(delta.mean()),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "probability_positive": float(np.mean(bootstrap > 0)),
        "seed_effect_min": float(seed_effects.min()),
        "seed_effect_max": float(seed_effects.max()),
        "positive_seed_count": int(np.sum(seed_effects > 0)),
        "negative_seed_count": int(np.sum(seed_effects < 0)),
        "sign_consistent": bool(np.all(seed_effects > 0) or np.all(seed_effects < 0)),
        "supported_positive_effect": bool(low > 0),
        "supported_negative_effect": bool(high < 0),
        "n_molecules": int(n_molecules),
        "n_seeds": int(n_seeds),
        "n_bootstrap": int(n_bootstrap),
    }


def grouped_bootstrap_mean(
    values: np.ndarray,
    groups: np.ndarray,
    *,
    n_bootstrap: int = 5000,
    seed: int = 42,
) -> dict[str, float]:
    """Bootstrap a query-level mean by resampling complete dependency groups."""
    values = np.asarray(values, dtype=float)
    groups = np.asarray(groups)
    finite = np.isfinite(values)
    values = values[finite]
    groups = groups[finite]
    if values.size == 0:
        raise ValueError("Grouped bootstrap received no finite observations.")
    labels, inverse = np.unique(groups, return_inverse=True)
    sums = np.bincount(inverse, weights=values)
    counts = np.bincount(inverse)
    rng = np.random.default_rng(seed)
    bootstrap = np.empty(n_bootstrap, dtype=float)
    for start in range(0, n_bootstrap, 256):
        stop = min(start + 256, n_bootstrap)
        sampled = rng.integers(0, len(labels), size=(stop - start, len(labels)))
        bootstrap[start:stop] = sums[sampled].sum(axis=1) / counts[sampled].sum(axis=1)
    low, high = np.quantile(bootstrap, [0.025, 0.975])
    return {
        "mean": float(values.mean()),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "n_observations": int(values.size),
        "n_groups": int(len(labels)),
        "n_bootstrap": int(n_bootstrap),
    }


def hierarchical_grouped_paired_bootstrap(
    deltas: np.ndarray,
    groups: np.ndarray,
    *,
    n_bootstrap: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Resample training seeds and complete molecular groups for paired effects."""
    deltas = np.asarray(deltas, dtype=float)
    groups = np.asarray(groups)
    if deltas.ndim != 2 or len(groups) != deltas.shape[0]:
        raise ValueError("Grouped paired deltas must have shape [molecule, seed].")
    finite = np.isfinite(deltas).all(axis=1)
    deltas = deltas[finite]
    groups = groups[finite]
    labels, inverse = np.unique(groups, return_inverse=True)
    n_groups = len(labels)
    n_seeds = deltas.shape[1]
    counts = np.bincount(inverse).astype(float)
    sums = np.stack(
        [np.bincount(inverse, weights=deltas[:, column]) for column in range(n_seeds)],
        axis=1,
    )
    seed_effects = deltas.mean(axis=0)
    rng = np.random.default_rng(seed)
    bootstrap = np.empty(n_bootstrap, dtype=float)
    for start in range(0, n_bootstrap, 128):
        stop = min(start + 128, n_bootstrap)
        size = stop - start
        sampled_groups = rng.integers(0, n_groups, size=(size, n_groups))
        sampled_seeds = rng.integers(0, n_seeds, size=(size, n_seeds))
        group_sums = sums[sampled_groups]
        group_sums = np.take_along_axis(
            group_sums,
            np.broadcast_to(sampled_seeds[:, None, :], group_sums.shape),
            axis=2,
        )
        denominator = counts[sampled_groups].sum(axis=1) * n_seeds
        bootstrap[start:stop] = group_sums.sum(axis=(1, 2)) / denominator
    low, high = np.quantile(bootstrap, [0.025, 0.975])
    return {
        "mean_effect": float(deltas.mean()),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "probability_positive": float(np.mean(bootstrap > 0)),
        "seed_effect_min": float(seed_effects.min()),
        "seed_effect_max": float(seed_effects.max()),
        "positive_seed_count": int(np.sum(seed_effects > 0)),
        "negative_seed_count": int(np.sum(seed_effects < 0)),
        "sign_consistent": bool(np.all(seed_effects > 0) or np.all(seed_effects < 0)),
        "n_molecules": int(deltas.shape[0]),
        "n_groups": int(n_groups),
        "n_seeds": int(n_seeds),
        "n_bootstrap": int(n_bootstrap),
    }


def analyze_information_effects(config: dict[str, Any]) -> list[Path]:
    rows = matched_final_rows(config)
    frames = pd.concat(
        [per_sample_frame(row, include_peak_metrics=True) for row in rows], ignore_index=True
    )
    analysis_dir, tables_dir = analysis_dirs(config, "information_effects")
    seed_table = analysis_dir / "per_sample_metrics.csv.gz"
    frames.to_csv(seed_table, index=False, compression="gzip")
    n_bootstrap = int(config.get("bootstrap_replicates", 5000))
    bootstrap_seed = int(config.get("bootstrap_seed", 42))
    output_rows = []
    hierarchical_rows = []
    seed_rows = []
    for direction in sorted(frames.direction.unique()):
        direction_frame = frames[frames.direction == direction]
        for reference, candidate, estimand in PRIMARY_CONTRASTS:
            left = direction_frame[direction_frame.model == reference]
            right = direction_frame[direction_frame.model == candidate]
            if left.empty or right.empty:
                continue
            for metric in (
                "rmse",
                "mae",
                "cosine_similarity",
                "pearson",
                "distinct_peak_precision",
                "distinct_peak_recall",
                "distinct_peak_f1",
                "matched_peak_position_mae_cm1",
                "matched_peak_height_mae",
                "matched_peak_area_relative_mae",
                "active_bin_mae",
            ):
                left_pivot = left.pivot(index="sample_row", columns="seed", values=metric)
                right_pivot = right.pivot(index="sample_row", columns="seed", values=metric)
                common_rows = left_pivot.index.intersection(right_pivot.index)
                common_seeds = left_pivot.columns.intersection(right_pivot.columns)
                left_values = left_pivot.loc[common_rows, common_seeds].mean(axis=1).to_numpy()
                right_values = right_pivot.loc[common_rows, common_seeds].mean(axis=1).to_numpy()
                result = paired_bootstrap(
                    left_values,
                    right_values,
                    n_bootstrap=n_bootstrap,
                    seed=bootstrap_seed,
                    lower_is_better=metric
                    in {
                        "rmse",
                        "mae",
                        "matched_peak_position_mae_cm1",
                        "matched_peak_height_mae",
                        "matched_peak_area_relative_mae",
                        "active_bin_mae",
                    },
                )
                output_rows.append(
                    {
                        "direction": direction,
                        "estimand": estimand,
                        "reference": reference,
                        "candidate": candidate,
                        "metric": metric,
                        **result,
                    }
                )
                if metric == "rmse":
                    left_matrix = left_pivot.loc[common_rows, common_seeds].to_numpy(dtype=float)
                    right_matrix = right_pivot.loc[common_rows, common_seeds].to_numpy(dtype=float)
                    hierarchical = hierarchical_paired_bootstrap(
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
                            "metric": metric,
                            "effect_definition": "mean molecule-level RMSE(reference) - mean molecule-level RMSE(candidate)",
                            **hierarchical,
                        }
                    )
                    per_seed_delta = left_matrix.mean(axis=0) - right_matrix.mean(axis=0)
                    for seed_value, effect in zip(common_seeds, per_seed_delta):
                        seed_rows.append(
                            {
                                "direction": direction,
                                "estimand": estimand,
                                "reference": reference,
                                "candidate": candidate,
                                "metric": metric,
                                "seed": int(seed_value),
                                "mean_effect": float(effect),
                                "positive_effect": bool(effect > 0),
                            }
                        )
    table = pd.DataFrame(output_rows)
    hierarchical_table = pd.DataFrame(hierarchical_rows)
    seed_effect_table = pd.DataFrame(seed_rows)
    primary_path = analysis_dir / "paired_effects.csv"
    publication_path = tables_dir / "paired_molecular_information_effects.csv"
    hierarchical_path = analysis_dir / "hierarchical_rmse_effects.csv"
    hierarchical_publication_path = tables_dir / "hierarchical_rmse_effects.csv"
    seed_effect_path = analysis_dir / "seed_level_rmse_effects.csv"
    seed_effect_publication_path = tables_dir / "seed_level_rmse_effects.csv"
    table.to_csv(primary_path, index=False)
    table.to_csv(publication_path, index=False)
    hierarchical_table.to_csv(hierarchical_path, index=False)
    hierarchical_table.to_csv(hierarchical_publication_path, index=False)
    seed_effect_table.to_csv(seed_effect_path, index=False)
    seed_effect_table.to_csv(seed_effect_publication_path, index=False)
    return [
        seed_table,
        primary_path,
        publication_path,
        hierarchical_path,
        hierarchical_publication_path,
        seed_effect_path,
        seed_effect_publication_path,
    ]
