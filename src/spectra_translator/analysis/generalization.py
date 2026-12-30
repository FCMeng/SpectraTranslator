from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from spectra_translator.analysis.common import analysis_dirs, prediction_artifacts, run_rows
from spectra_translator.analysis.statistics import (
    hierarchical_grouped_paired_bootstrap,
    paired_bootstrap,
)
from spectra_translator.config import load_config
from spectra_translator.data.features import require_rdkit
from spectra_translator.metrics import full_spectrum_metrics_per_sample


def analyze_generalization(config: dict[str, Any]) -> list[Path]:
    rows = run_rows(config, "generalization")
    analysis_dir, tables_dir = analysis_dirs(config, "generalization")
    absolute_rows = []
    per_sample: dict[tuple[str, str, str, int], np.ndarray] = {}
    for row in rows:
        metrics_path = Path(row["output_dir"]) / "eval_test" / "metrics.json"
        if not metrics_path.exists():
            raise FileNotFoundError(metrics_path)
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        split = str(row.get("subgroup"))
        absolute_rows.append(
            {
                "split": split,
                "model": row["model"],
                "direction": row["direction"],
                "seed": row["seed"],
                **metrics,
            }
        )
        pred, target, _ = prediction_artifacts(row)
        per_sample[(split, row["model"], row["direction"], int(row["seed"]))] = full_spectrum_metrics_per_sample(
            pred, target
        )["rmse"]
    absolute = pd.DataFrame(absolute_rows)
    absolute_path = analysis_dir / "absolute_metrics.csv"
    absolute.to_csv(absolute_path, index=False)
    effects = []
    for split in sorted(absolute.split.unique()):
        for direction in sorted(absolute.direction.unique()):
            models = sorted(absolute[(absolute.split == split) & (absolute.direction == direction)].model.unique())
            for model in models:
                if model == "st":
                    continue
                seed_effects = []
                for seed in sorted(absolute.seed.unique()):
                    reference_key = (split, "st", direction, int(seed))
                    candidate_key = (split, model, direction, int(seed))
                    if reference_key in per_sample and candidate_key in per_sample:
                        seed_effects.append(per_sample[reference_key] - per_sample[candidate_key])
                if len(seed_effects) != 5:
                    raise RuntimeError(f"Expected five paired seeds for {split}/{direction}/{model}, found {len(seed_effects)}")
                reference = np.zeros_like(seed_effects[0])
                candidate_delta = -np.mean(seed_effects, axis=0)
                result = paired_bootstrap(
                    reference,
                    candidate_delta,
                    n_bootstrap=int(config.get("bootstrap_replicates", 5000)),
                    seed=int(config.get("bootstrap_seed", 42)),
                )
                effects.append({"split": split, "direction": direction, "model": model, **result})
    effect_table = pd.DataFrame(effects)
    effects_path = analysis_dir / "paired_rmse_effects.csv"
    publication_path = tables_dir / "generalization_effects.csv"
    principal_path = tables_dir / "scaffold_generalization.csv"
    effect_table.to_csv(effects_path, index=False)
    effect_table.to_csv(publication_path, index=False)
    effect_table[effect_table.split == "bemis_murcko_scaffold"].to_csv(principal_path, index=False)
    scaffold_rows = []
    scaffold_run = next(row for row in rows if row.get("subgroup") == "bemis_murcko_scaffold")
    scaffold_groups = test_scaffold_labels(scaffold_run)
    scaffold_models = sorted(
        absolute[absolute.split == "bemis_murcko_scaffold"].model.unique()
    )
    for direction in sorted(absolute.direction.unique()):
        for model in scaffold_models:
            if model == "st":
                continue
            seed_deltas = []
            seeds = sorted(
                absolute[
                    (absolute.split == "bemis_murcko_scaffold")
                    & (absolute.direction == direction)
                ].seed.unique()
            )
            for seed in seeds:
                reference_key = ("bemis_murcko_scaffold", "st", direction, int(seed))
                candidate_key = ("bemis_murcko_scaffold", model, direction, int(seed))
                if reference_key in per_sample and candidate_key in per_sample:
                    seed_deltas.append(per_sample[reference_key] - per_sample[candidate_key])
            if len(seed_deltas) != 5:
                raise RuntimeError(
                    f"Expected five scaffold seeds for {direction}/{model}, found {len(seed_deltas)}"
                )
            delta_matrix = np.stack(seed_deltas, axis=1)
            result = hierarchical_grouped_paired_bootstrap(
                delta_matrix,
                scaffold_groups,
                n_bootstrap=int(config.get("bootstrap_replicates", 5000)),
                seed=int(config.get("bootstrap_seed", 42)),
            )
            scaffold_rows.append(
                {
                    "split": "bemis_murcko_scaffold",
                    "direction": direction,
                    "model": model,
                    "reference": "st",
                    "effect_definition": "mean molecule-level RMSE(ST) - mean molecule-level RMSE(candidate)",
                    "resampling_unit": "training seed and complete Bemis-Murcko scaffold",
                    **result,
                }
            )
    scaffold_cluster_table = pd.DataFrame(scaffold_rows)
    scaffold_cluster_path = analysis_dir / "scaffold_cluster_bootstrap_effects.csv"
    scaffold_cluster_publication = tables_dir / "scaffold_cluster_bootstrap_effects.csv"
    scaffold_cluster_table.to_csv(scaffold_cluster_path, index=False)
    scaffold_cluster_table.to_csv(scaffold_cluster_publication, index=False)

    scaffold_class_seed, scaffold_class_effects = scaffold_cyclic_acyclic_tables(
        absolute,
        per_sample,
        scaffold_groups,
    )
    scaffold_class_seed_path = analysis_dir / "scaffold_cyclic_acyclic_seed_metrics.csv"
    scaffold_class_effects_path = analysis_dir / "scaffold_cyclic_acyclic_effects.csv"
    scaffold_class_seed_publication = tables_dir / "scaffold_cyclic_acyclic_seed_metrics.csv"
    scaffold_class_effects_publication = tables_dir / "scaffold_cyclic_acyclic_effects.csv"
    scaffold_class_seed.to_csv(scaffold_class_seed_path, index=False)
    scaffold_class_effects.to_csv(scaffold_class_effects_path, index=False)
    scaffold_class_seed.to_csv(scaffold_class_seed_publication, index=False)
    scaffold_class_effects.to_csv(scaffold_class_effects_publication, index=False)

    degradation = scaffold_degradation_table(config, absolute)
    degradation_path = analysis_dir / "scaffold_absolute_degradation.csv"
    degradation_publication = tables_dir / "scaffold_absolute_degradation.csv"
    degradation.to_csv(degradation_path, index=False)
    degradation.to_csv(degradation_publication, index=False)
    targeted_rows = []
    targeted = effect_table[effect_table.split != "bemis_murcko_scaffold"]
    for (model, direction), group in targeted.groupby(["model", "direction"]):
        values = group.mean_effect.to_numpy(dtype=float)
        targeted_rows.append(
            {
                "model": model,
                "direction": direction,
                "n_targeted_holdouts": len(values),
                "unweighted_mean_effect": values.mean(),
                "median_effect": np.median(values),
                "minimum_effect": values.min(),
                "maximum_effect": values.max(),
                "positive_holdout_count": int(np.sum(values > 0)),
                "negative_holdout_count": int(np.sum(values < 0)),
                "positive_holdout_fraction": np.mean(values > 0),
                "summary_type": "descriptive; targeted holdouts overlap and are not exchangeable replicates",
            }
        )
    targeted_summary = pd.DataFrame(targeted_rows)
    targeted_path = analysis_dir / "targeted_holdout_summary.csv"
    targeted_publication = tables_dir / "targeted_holdout_summary.csv"
    targeted_summary.to_csv(targeted_path, index=False)
    targeted_summary.to_csv(targeted_publication, index=False)
    split_audit_outputs = copy_split_audits(config, tables_dir)
    return [
        absolute_path,
        effects_path,
        publication_path,
        principal_path,
        scaffold_cluster_path,
        scaffold_cluster_publication,
        scaffold_class_seed_path,
        scaffold_class_effects_path,
        scaffold_class_seed_publication,
        scaffold_class_effects_publication,
        degradation_path,
        degradation_publication,
        targeted_path,
        targeted_publication,
        *split_audit_outputs,
    ]


def scaffold_cyclic_acyclic_tables(
    absolute: pd.DataFrame,
    per_sample: dict[tuple[str, str, str, int], np.ndarray],
    scaffold_groups: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separate the empty Murcko-scaffold group from ring-containing scaffolds."""
    scaffold_groups = np.asarray(scaffold_groups, dtype=object)
    masks = {
        "all": np.ones(len(scaffold_groups), dtype=bool),
        "acyclic_empty_scaffold": scaffold_groups == "",
        "cyclic_nonempty_scaffold": scaffold_groups != "",
    }
    scaffold = absolute[absolute.split == "bemis_murcko_scaffold"]
    seed_rows: list[dict[str, Any]] = []
    effect_seed_rows: list[dict[str, Any]] = []
    for direction in sorted(scaffold.direction.unique()):
        for seed in sorted(scaffold.seed.unique()):
            reference_key = ("bemis_murcko_scaffold", "st", direction, int(seed))
            if reference_key not in per_sample:
                continue
            reference = np.asarray(per_sample[reference_key], dtype=float)
            if len(reference) != len(scaffold_groups):
                raise RuntimeError("Scaffold labels and per-sample errors have different lengths.")
            models = sorted(scaffold[scaffold.direction == direction].model.unique())
            for model in models:
                candidate_key = ("bemis_murcko_scaffold", model, direction, int(seed))
                if candidate_key not in per_sample:
                    continue
                candidate = np.asarray(per_sample[candidate_key], dtype=float)
                for subset, mask in masks.items():
                    if not np.any(mask):
                        continue
                    seed_rows.append(
                        {
                            "direction": direction,
                            "model": model,
                            "seed": int(seed),
                            "scaffold_class": subset,
                            "n_molecules": int(mask.sum()),
                            "mean_molecule_rmse": float(candidate[mask].mean()),
                        }
                    )
                    if model != "st":
                        delta = reference[mask] - candidate[mask]
                        effect_seed_rows.append(
                            {
                                "direction": direction,
                                "model": model,
                                "seed": int(seed),
                                "scaffold_class": subset,
                                "n_molecules": int(mask.sum()),
                                "mean_paired_improvement_vs_st": float(delta.mean()),
                                "molecule_win_fraction_vs_st": float(np.mean(delta > 0)),
                            }
                        )
    seed_table = pd.DataFrame(seed_rows)
    effect_seed = pd.DataFrame(effect_seed_rows)
    effects = (
        effect_seed.groupby(["direction", "model", "scaffold_class"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            n_molecules=("n_molecules", "max"),
            mean_paired_improvement_vs_st=("mean_paired_improvement_vs_st", "mean"),
            seed_sd=("mean_paired_improvement_vs_st", "std"),
            minimum_seed_effect=("mean_paired_improvement_vs_st", "min"),
            maximum_seed_effect=("mean_paired_improvement_vs_st", "max"),
            positive_seed_count=(
                "mean_paired_improvement_vs_st",
                lambda values: int(np.sum(np.asarray(values) > 0)),
            ),
            mean_molecule_win_fraction=("molecule_win_fraction_vs_st", "mean"),
        )
    )
    effects["effect_definition"] = (
        "mean molecule-level RMSE(ST) - mean molecule-level RMSE(candidate); positive favors candidate"
    )
    return seed_table, effects


def test_scaffold_labels(row: dict[str, Any]) -> np.ndarray:
    run_config = load_config(row["config_path"])
    dataset_path = Path(run_config["data"]["processed_dir"]) / "dataset.npz"
    split_path = Path(run_config["data"]["split_indices_path"])
    with np.load(dataset_path, allow_pickle=True) as data, np.load(split_path) as split:
        smiles = data["smiles"][np.asarray(split["test_idx"], dtype=int)].astype(str)
    Chem, *_ = require_rdkit()
    from rdkit.Chem.Scaffolds import MurckoScaffold

    labels = []
    for value in smiles:
        molecule = Chem.MolFromSmiles(value)
        if molecule is None:
            raise ValueError(f"Invalid SMILES in scaffold test set: {value!r}")
        labels.append(
            MurckoScaffold.MurckoScaffoldSmiles(mol=molecule, includeChirality=False)
        )
    return np.asarray(labels, dtype=object)


def scaffold_degradation_table(config: dict[str, Any], absolute: pd.DataFrame) -> pd.DataFrame:
    root = Path(config.get("output_root", "outputs"))
    random_path = root / "final" / "optimized_final_results.csv"
    if not random_path.exists():
        raise FileNotFoundError(
            f"Absolute scaffold degradation requires the optimized random-split table: {random_path}"
        )
    random = pd.read_csv(random_path)
    random_metric = "test_rmse" if "test_rmse" in random.columns else "rmse"
    random_summary = (
        random.groupby(["model", "direction"])[random_metric]
        .agg(random_rmse_mean="mean", random_rmse_sd="std")
        .reset_index()
    )
    scaffold_summary = (
        absolute[absolute.split == "bemis_murcko_scaffold"]
        .groupby(["model", "direction"])
        .rmse.agg(scaffold_rmse_mean="mean", scaffold_rmse_sd="std")
        .reset_index()
    )
    table = scaffold_summary.merge(random_summary, on=["model", "direction"], how="left", validate="one_to_one")
    if table.random_rmse_mean.isna().any():
        missing = table[table.random_rmse_mean.isna()][["model", "direction"]].to_dict("records")
        raise RuntimeError(f"Missing random-split comparators for scaffold degradation: {missing}")
    table["absolute_degradation"] = table.scaffold_rmse_mean - table.random_rmse_mean
    table["relative_degradation_fraction"] = table.absolute_degradation / table.random_rmse_mean
    return table


def copy_split_audits(config: dict[str, Any], tables_dir: Path) -> list[Path]:
    campaign = load_config(config.get("campaign_config", "configs/campaign.yaml"))
    manifest_root = Path(campaign["campaign"].get("manifest_root", "data/manifests"))
    outputs = []
    for name in ("split_definitions.csv", "split_test_overlap.csv"):
        source = manifest_root / "splits" / name
        if not source.exists():
            raise FileNotFoundError(f"Required generalization split audit is missing: {source}")
        destination = tables_dir / f"generalization_{name}"
        pd.read_csv(source).to_csv(destination, index=False)
        outputs.append(destination)
    return outputs
