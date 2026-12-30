"""Comparisons added after the primary contrasts were run.

They read frozen per-molecule and per-query results, so no checkpoint is needed, and they
write separate tables so that the primary contrast tables stay unchanged.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from spectra_translator.analysis.common import analysis_dirs
from spectra_translator.analysis.statistics import grouped_bootstrap_mean, hierarchical_paired_bootstrap


# (reference, candidate, estimand)
ADDITIONAL_CONTRASTS = (
    ("formula_count_st", "fp_st", "fingerprint_vs_formula_count"),
    ("formula_cross_st", "fp_st", "fingerprint_vs_formula_cross"),
    ("st", "formula_cross_st", "composition_vs_st"),
    ("capacity_st", "formula_cross_st", "composition_vs_enlarged_source_only"),
    ("st", "null_cross_st", "null_tokens_vs_st"),
    ("peak_mask_st", "st", "full_source_vs_peak_positions"),
)
# (reference, candidate); both models are evaluated with seed 42 on the same queries.
RANKING_CONTRASTS = (("fp_only", "fp_st"), ("smiles_only", "smiles_cross_st"))
RANKING_SEED = 42
SUBSET_TOLERANCE = 5e-5


def analyze_additional_comparisons(config: dict[str, Any]) -> list[Path]:
    root = Path(config.get("output_root", "outputs"))
    n_bootstrap = int(config.get("bootstrap_replicates", 5000))
    bootstrap_seed = int(config.get("bootstrap_seed", 42))
    information_dir, tables_dir = analysis_dirs(config, "information_effects")
    ranking_dir, _ = analysis_dirs(config, "candidate_ranking")
    strings_dir, _ = analysis_dirs(config, "valid_strings")
    metrics = pd.read_csv(
        information_dir / "per_sample_metrics.csv.gz",
        usecols=["model", "direction", "seed", "sample_row", "rmse"],
    )
    effects = additional_effects(metrics, n_bootstrap=n_bootstrap, seed=bootstrap_seed)
    ranking = ranking_differences(
        pd.read_csv(ranking_dir / "candidate_ranks.csv.gz"), n_bootstrap=n_bootstrap, seed=bootstrap_seed
    )
    strings = source_only_string_reference(root, config, metrics)
    outputs = []
    for table, directory, name in (
        (effects, information_dir, "additional_rmse_effects.csv"),
        (ranking, ranking_dir, "source_spectrum_top1_differences.csv"),
        (strings, strings_dir, "source_only_reference.csv"),
    ):
        for path in (directory / name, tables_dir / name):
            table.to_csv(path, index=False)
            outputs.append(path)
    return outputs


def additional_effects(metrics: pd.DataFrame, *, n_bootstrap: int, seed: int) -> pd.DataFrame:
    rows = []
    for direction, frame in metrics.groupby("direction"):
        for reference, candidate, estimand in ADDITIONAL_CONTRASTS:
            left, right = (
                frame[frame.model == model].pivot(index="sample_row", columns="seed", values="rmse").sort_index()
                for model in (reference, candidate)
            )
            if not (left.index.equals(right.index) and left.columns.equals(right.columns)):
                raise ValueError(f"Unpaired rows or seeds for {candidate} versus {reference}, {direction}.")
            rows.append(
                {
                    "direction": direction,
                    "estimand": estimand,
                    "reference": reference,
                    "candidate": candidate,
                    "metric": "rmse",
                    "effect_definition": "mean molecule-level RMSE(reference) - mean molecule-level RMSE(candidate)",
                    **hierarchical_paired_bootstrap(
                        left.to_numpy(dtype=float), right.to_numpy(dtype=float), n_bootstrap=n_bootstrap, seed=seed
                    ),
                }
            )
    return pd.DataFrame(rows)


def ranking_differences(ranks: pd.DataFrame, *, n_bootstrap: int, seed: int) -> pd.DataFrame:
    rows = []
    ranks = ranks[ranks.seed == RANKING_SEED]
    for direction, frame in ranks.groupby("direction"):
        for reference, candidate in RANKING_CONTRASTS:
            left, right = (
                frame[frame.model == model].set_index("true_sample_row").sort_index()
                for model in (reference, candidate)
            )
            if not left.index.equals(right.index):
                raise ValueError(f"Unpaired queries for {candidate} versus {reference}, {direction}.")
            result = grouped_bootstrap_mean(
                (right.fractional_top1 - left.fractional_top1).to_numpy(dtype=float),
                left.formula.to_numpy(),
                n_bootstrap=n_bootstrap,
                seed=seed,
            )
            rows.append(
                {
                    "direction": direction,
                    "reference": reference,
                    "candidate": candidate,
                    "seed": RANKING_SEED,
                    "reference_top1": float(left.fractional_top1.mean()),
                    "candidate_top1": float(right.fractional_top1.mean()),
                    "top1_difference": result.pop("mean"),
                    "resampling_unit": "exact molecular-formula candidate group",
                    **result,
                }
            )
    return pd.DataFrame(rows)


def source_only_string_reference(root: Path, config: dict[str, Any], metrics: pd.DataFrame) -> pd.DataFrame:
    """ST error on the fixed molecules used by the valid-string test."""
    from spectra_translator.analysis.valid_strings import stratified_subset

    settings = config.get("valid_strings", {})
    annotations = pd.read_csv(
        root / "analyses" / "chemical_resolution" / "per_molecule_chemical_effects.csv.gz",
        usecols=["sample_row", "smiles"],
    ).drop_duplicates("sample_row")
    smiles = annotations.sort_values("sample_row").smiles.astype(str).tolist()
    subset = stratified_subset(
        smiles, min(int(settings.get("subset_size", 5000)), len(smiles)), int(settings.get("seed", 42))
    )
    strings = pd.read_csv(root / "analyses" / "valid_strings" / "valid_enumeration_summary.csv")
    selected = metrics[(metrics.seed == 42) & metrics.sample_row.isin(subset)]
    means = selected.groupby(["direction", "model"]).rmse.mean()
    rows = []
    for _, row in strings.iterrows():
        rebuilt = float(means[row.direction, row.model])
        # The stored canonical error identifies the subset. The string test ran without autocast, whereas the
        # stored test metrics used the training precision (bf16), so the two agree to a few 1e-5, not exactly.
        # An independently drawn subset typically differs by about 4e-4.
        if not np.isclose(rebuilt, row.canonical_rmse_mean, rtol=0.0, atol=SUBSET_TOLERANCE):
            raise ValueError(f"Rebuilt subset does not match the stored canonical error for {row.model}.")
        st = float(means[row.direction, "st"])
        rows.append(
            {
                "model": row.model,
                "direction": row.direction,
                "n_molecules": int(len(subset)),
                "st_rmse_mean": st,
                "canonical_rmse_mean": row.canonical_rmse_mean,
                "randomized_rmse_mean": row.randomized_rmse_mean,
                "canonical_improvement_over_st": st - row.canonical_rmse_mean,
                "randomized_improvement_over_st": st - row.randomized_rmse_mean,
            }
        )
    return pd.DataFrame(rows)
