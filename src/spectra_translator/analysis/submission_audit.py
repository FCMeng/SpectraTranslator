from __future__ import annotations

import hashlib
import json
import platform
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from spectra_translator.analysis.common import analysis_dirs
from spectra_translator.config import load_config
from spectra_translator.data.features import require_rdkit
from spectra_translator.data.qme14s import (
    _qme14s_paths,
    read_qme14s_broadened,
)
from spectra_translator.data.smiles import (
    CLS_TOKEN,
    PAD_TOKEN,
    UNK_TOKEN,
    tokenize_formula,
    tokenize_selfies_with_strategy,
    tokenize_smiles,
)


REPRESENTATIONS = ("smiles", "selfies", "formula")
CONDITIONED_MODELS = (
    "formula_cross_st",
    "fp_st",
    "smiles_cross_st",
    "selfies_cross_st",
)


def analyze_submission_audit(config: dict[str, Any]) -> list[Path]:
    """Build publication-facing audits from the frozen data and result tree."""
    analysis_dir, tables_dir = analysis_dirs(config, "submission_audit")
    output_root = Path(config.get("output_root", "outputs"))
    campaign = load_config(config.get("campaign_config", "configs/campaign.yaml"))
    data_config = load_config(campaign["campaign"]["data_config"])
    processed_dir = Path(campaign["campaign"]["processed_dir"])
    dataset_path = processed_dir / "dataset.npz"
    if not dataset_path.exists():
        raise FileNotFoundError(dataset_path)

    outputs: list[Path] = []
    outputs.extend(chemical_slice_headroom(output_root, analysis_dir, tables_dir))
    outputs.extend(canonical_structure_weighting_sensitivity(output_root, analysis_dir, tables_dir))
    outputs.extend(same_formula_audit(output_root, analysis_dir, tables_dir))
    outputs.extend(dataset_and_filtering_audit(dataset_path, data_config, analysis_dir, tables_dir))
    outputs.extend(scaffold_split_audit(dataset_path, campaign, analysis_dir, tables_dir))
    outputs.extend(representation_audit(dataset_path, campaign, analysis_dir, tables_dir))
    with np.load(dataset_path, allow_pickle=True) as data:
        raw_indices = np.asarray(data["raw_indices"], dtype=np.int64)
    raw_dir = Path(data_config["data"].get("raw_dir", "data/raw/qme14s"))
    qme14s_paths = _qme14s_paths(
        raw_dir,
        data_config["data"].get("qme14s_paths", {}),
    )
    outputs.extend(
        mode_data_availability_audit(
            qme14s_paths["metadata"], raw_indices, analysis_dir, tables_dir
        )
    )
    outputs.extend(fingerprint_and_environment_audit(analysis_dir, tables_dir))
    outputs.extend(loss_sensitivity_audit(output_root, analysis_dir, tables_dir))
    outputs.extend(invalid_trial_audit(output_root, analysis_dir, tables_dir))
    return outputs


def canonical_structure_weighting_sensitivity(
    output_root: Path,
    analysis_dir: Path,
    tables_dir: Path,
) -> list[Path]:
    """Compare row-weighted and unique-canonical-structure-weighted test errors."""
    metrics_path = output_root / "analyses/information_effects/per_sample_metrics.csv.gz"
    annotations_path = output_root / "analyses/chemical_resolution/per_molecule_chemical_effects.csv.gz"
    if not metrics_path.exists() or not annotations_path.exists():
        raise FileNotFoundError("Canonical-structure weighting inputs are incomplete.")
    metrics = pd.read_csv(
        metrics_path,
        usecols=["model", "direction", "seed", "sample_row", "rmse"],
    )
    annotations = (
        pd.read_csv(annotations_path, usecols=["direction", "sample_row", "smiles"])
        .drop_duplicates(["direction", "sample_row"])
    )
    Chem, *_ = require_rdkit()
    unique_smiles = annotations.smiles.drop_duplicates().tolist()
    canonical_map: dict[str, str] = {}
    for value in unique_smiles:
        molecule = Chem.MolFromSmiles(str(value))
        if molecule is None:
            raise ValueError(f"Invalid SMILES in chemical annotations: {value!r}")
        canonical_map[str(value)] = Chem.MolToSmiles(
            molecule, canonical=True, isomericSmiles=True
        )
    annotations["canonical_structure"] = annotations.smiles.astype(str).map(canonical_map)
    joined = metrics.merge(
        annotations[["direction", "sample_row", "canonical_structure"]],
        on=["direction", "sample_row"],
        validate="many_to_one",
    )
    rows = []
    for (model, direction, seed), block in joined.groupby(["model", "direction", "seed"]):
        structure_means = block.groupby("canonical_structure").rmse.mean()
        row_weighted = float(block.rmse.mean())
        structure_weighted = float(structure_means.mean())
        rows.append(
            {
                "model": model,
                "direction": direction,
                "seed": int(seed),
                "n_rows": int(len(block)),
                "n_unique_canonical_structures": int(len(structure_means)),
                "row_weighted_mean_molecule_rmse": row_weighted,
                "unique_structure_weighted_mean_rmse": structure_weighted,
                "unique_minus_row_weighted_rmse": structure_weighted - row_weighted,
            }
        )
    seed_table = pd.DataFrame(rows)
    summary = (
        seed_table.groupby(["model", "direction"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            n_rows=("n_rows", "max"),
            n_unique_canonical_structures=("n_unique_canonical_structures", "max"),
            row_weighted_mean_molecule_rmse=("row_weighted_mean_molecule_rmse", "mean"),
            unique_structure_weighted_mean_rmse=("unique_structure_weighted_mean_rmse", "mean"),
            weighting_difference_mean=("unique_minus_row_weighted_rmse", "mean"),
            weighting_difference_sd=("unique_minus_row_weighted_rmse", "std"),
        )
    )
    return _write_tables(
        (
            (seed_table, "canonical_structure_weighting_seed_level.csv"),
            (summary, "canonical_structure_weighting_summary.csv"),
        ),
        analysis_dir,
        tables_dir,
    )


def chemical_slice_headroom(
    output_root: Path,
    analysis_dir: Path,
    tables_dir: Path,
) -> list[Path]:
    metrics_path = output_root / "analyses/information_effects/per_sample_metrics.csv.gz"
    annotations_path = output_root / "analyses/chemical_resolution/per_molecule_chemical_effects.csv.gz"
    if not metrics_path.exists() or not annotations_path.exists():
        missing = [str(path) for path in (metrics_path, annotations_path) if not path.exists()]
        raise FileNotFoundError(f"Chemical-slice headroom inputs are missing: {missing}")
    metrics = pd.read_csv(
        metrics_path,
        usecols=["model", "direction", "seed", "sample_row", "rmse"],
    )
    mean_metrics = (
        metrics.groupby(["model", "direction", "sample_row"], as_index=False)
        .rmse.mean()
        .rename(columns={"rmse": "model_mean_rmse"})
    )
    annotations = pd.read_csv(annotations_path)
    annotation_columns = [
        column
        for column in annotations.columns
        if column
        not in {
            "model",
            "rmse_gain_vs_st",
        }
    ]
    annotations = annotations[annotation_columns].drop_duplicates(["direction", "sample_row"])
    categorical = [
        column
        for column in annotations.columns
        if column.startswith("has_")
        or column in {"approximately_centrosymmetric", "is_halogenated"}
    ]
    continuous = [
        column
        for column in (
            "target_only_peak_fraction",
            "target_spectral_entropy",
            "target_active_bin_fraction",
            "target_intensity_concentration",
            "heavy_atoms",
            "heteroatoms",
        )
        if column in annotations
    ]
    joined_blocks = []
    for direction in sorted(mean_metrics.direction.unique()):
        st = mean_metrics[
            (mean_metrics.direction == direction) & (mean_metrics.model == "st")
        ][["sample_row", "model_mean_rmse"]].rename(
            columns={"model_mean_rmse": "st_mean_rmse"}
        )
        direction_annotations = annotations[annotations.direction == direction]
        for model in CONDITIONED_MODELS:
            candidate = mean_metrics[
                (mean_metrics.direction == direction) & (mean_metrics.model == model)
            ][["sample_row", "model_mean_rmse"]].rename(
                columns={"model_mean_rmse": "conditioned_mean_rmse"}
            )
            if candidate.empty:
                continue
            block = (
                direction_annotations.merge(st, on="sample_row", validate="one_to_one")
                .merge(candidate, on="sample_row", validate="one_to_one")
            )
            block["model"] = model
            block["absolute_improvement"] = block.st_mean_rmse - block.conditioned_mean_rmse
            block["percentage_improvement"] = (
                100.0 * block.absolute_improvement / block.st_mean_rmse.replace(0.0, np.nan)
            )
            joined_blocks.append(block)
    joined = pd.concat(joined_blocks, ignore_index=True)

    slice_rows: list[dict[str, Any]] = []
    for column in categorical:
        finite = joined.dropna(subset=[column])
        for (direction, model, value), group in finite.groupby(["direction", "model", column]):
            slice_rows.append(
                _headroom_row(
                    group,
                    direction=direction,
                    model=model,
                    descriptor=column,
                    level=str(value),
                )
            )
    slice_table = pd.DataFrame(slice_rows)
    continuous_rows: list[dict[str, Any]] = []
    for (direction, model), group in joined.groupby(["direction", "model"]):
        for descriptor in continuous:
            finite = group.dropna(subset=[descriptor]).copy()
            bins = min(4, int(finite[descriptor].nunique()))
            if bins < 1:
                continue
            finite["quantile_bin"] = pd.qcut(
                finite[descriptor],
                q=bins,
                labels=False,
                duplicates="drop",
            )
            for quantile_bin, block in finite.groupby("quantile_bin"):
                row = _headroom_row(
                    block,
                    direction=direction,
                    model=model,
                    descriptor=descriptor,
                    level=f"quantile_{int(quantile_bin) + 1}",
                )
                row["descriptor_mean"] = float(block[descriptor].mean())
                continuous_rows.append(row)
    continuous_table = pd.DataFrame(continuous_rows)
    return _write_tables(
        (
            (slice_table, "chemical_slice_headroom.csv"),
            (continuous_table, "continuous_slice_headroom.csv"),
        ),
        analysis_dir,
        tables_dir,
    )


def _headroom_row(
    group: pd.DataFrame,
    *,
    direction: str,
    model: str,
    descriptor: str,
    level: str,
) -> dict[str, Any]:
    st_error = float(group.st_mean_rmse.mean())
    conditioned_error = float(group.conditioned_mean_rmse.mean())
    improvement = st_error - conditioned_error
    return {
        "direction": direction,
        "model": model,
        "descriptor": descriptor,
        "level": level,
        "n_molecules": int(len(group)),
        "st_mean_molecule_rmse": st_error,
        "conditioned_mean_molecule_rmse": conditioned_error,
        "absolute_improvement": improvement,
        "percentage_improvement": 100.0 * improvement / st_error if st_error else np.nan,
        "positive_molecule_fraction": float(np.mean(group.absolute_improvement > 0)),
    }


def same_formula_audit(
    output_root: Path,
    analysis_dir: Path,
    tables_dir: Path,
) -> list[Path]:
    detail_path = output_root / "analyses/candidate_ranking/candidate_ranks.csv.gz"
    summary_path = output_root / "analyses/candidate_ranking/candidate_ranking_summary.csv"
    if not detail_path.exists() or not summary_path.exists():
        raise FileNotFoundError("Same-formula ranking outputs are incomplete.")
    detail = pd.read_csv(detail_path)
    summary = pd.read_csv(summary_path)
    template = detail[
        (detail.model == "formula_cross_st") & (detail.direction == "ir_to_raman")
    ]
    if "unique_formula_group_size" not in template or "raw_formula_group_size" not in template:
        raise RuntimeError(
            "Candidate-ranking outputs predate the unique-connectivity audit; rerun candidate_ranking."
        )
    original_sizes = template.groupby("formula").unique_formula_group_size.max()
    raw_sizes = template.groupby("formula").raw_formula_group_size.max()
    capped_sizes = template.groupby("formula").n_candidates.max()
    group_table = pd.DataFrame(
        {
            "formula": original_sizes.index,
            "raw_formula_group_size": raw_sizes.reindex(original_sizes.index).values,
            "unique_connectivity_group_size": original_sizes.values,
            "evaluated_candidate_count": capped_sizes.reindex(original_sizes.index).values,
        }
    )
    group_table["duplicate_rows_removed"] = (
        group_table.raw_formula_group_size - group_table.unique_connectivity_group_size
    )
    group_table["was_capped"] = (
        group_table.unique_connectivity_group_size > group_table.evaluated_candidate_count
    )
    bins = [1, 2, 4, 9, 20, np.inf]
    labels = ["2", "3-4", "5-9", "10-20", ">20"]
    group_table["original_size_bin"] = pd.cut(
        group_table.unique_connectivity_group_size,
        bins=bins,
        labels=labels,
        right=True,
    )
    distribution = (
        group_table.groupby("original_size_bin", observed=False)
        .agg(
            n_formula_groups=("formula", "size"),
            n_queries=("unique_connectivity_group_size", "sum"),
            median_unique_group_size=("unique_connectivity_group_size", "median"),
            maximum_unique_group_size=("unique_connectivity_group_size", "max"),
            duplicate_rows_removed=("duplicate_rows_removed", "sum"),
            capped_group_count=("was_capped", "sum"),
        )
        .reset_index()
    )
    unique_size_map = original_sizes.to_dict()
    detail["unique_connectivity_group_size"] = detail.formula.map(unique_size_map)
    detail["candidate_count_bin"] = pd.cut(
        detail.n_candidates,
        bins=bins,
        labels=labels,
        right=True,
    )
    performance = (
        detail.groupby(["model", "direction", "seed", "candidate_count_bin"], observed=False)
        .agg(
            n_queries=("true_sample_row", "size"),
            n_formula_groups=("formula", "nunique"),
            top1_accuracy=("fractional_top1", "mean"),
            mean_reciprocal_rank=("reciprocal_rank", "mean"),
            normalized_rank=("normalized_rank", "mean"),
            top5_accuracy=("top5", "mean"),
        )
        .reset_index()
    )
    similarity_bins = [-np.inf, 0.25, 0.50, 0.75, np.inf]
    similarity_labels = ["<=0.25", "0.25-0.50", "0.50-0.75", ">0.75"]
    detail["maximum_similarity_bin"] = pd.cut(
        detail.maximum_candidate_tanimoto_to_query,
        bins=similarity_bins,
        labels=similarity_labels,
        right=True,
    )
    similarity_performance = (
        detail.groupby(
            ["model", "direction", "seed", "maximum_similarity_bin"],
            observed=False,
        )
        .agg(
            n_queries=("true_sample_row", "size"),
            n_formula_groups=("formula", "nunique"),
            mean_maximum_tanimoto=("maximum_candidate_tanimoto_to_query", "mean"),
            top1_accuracy=("fractional_top1", "mean"),
            mean_reciprocal_rank=("reciprocal_rank", "mean"),
            normalized_rank=("normalized_rank", "mean"),
            top5_accuracy=("top5", "mean"),
        )
        .reset_index()
    )
    audit_summary = pd.DataFrame(
        [
            {
                "n_formula_groups": int(len(group_table)),
                "n_unique_queries_per_direction": int(
                    group_table.unique_connectivity_group_size.sum()
                ),
                "duplicate_rows_excluded_from_candidate_pool": int(
                    group_table.duplicate_rows_removed.sum()
                ),
                "groups_larger_than_cap": int(group_table.was_capped.sum()),
                "maximum_raw_formula_group_size": int(group_table.raw_formula_group_size.max()),
                "maximum_unique_connectivity_group_size": int(
                    group_table.unique_connectivity_group_size.max()
                ),
                "maximum_evaluated_candidates": int(group_table.evaluated_candidate_count.max()),
                "minimum_candidates": int(group_table.evaluated_candidate_count.min()),
                "candidate_cap": 20,
                "sampling_scope": (
                    "query-specific candidate cap; deterministic seed 42 sampling always retains "
                    "the true unique structure"
                ),
                "connectivity_audit": (
                    "candidate pools contain one representative per canonical isomeric SMILES"
                ),
                "training_seed_scope": (
                    "five seeds for FP-ST, SMILESCross-ST, and SELFIESCross-ST; seed 42 for controls"
                ),
            }
        ]
    )
    examples = []
    for path in sorted((output_root / "analyses/candidate_ranking").glob("candidate_example_*.npz")):
        payload = np.load(path, allow_pickle=True)
        direction = path.stem.replace("candidate_example_", "")
        examples.append(
            {
                "direction": direction,
                "formula": str(np.asarray(payload["formula"]).item()),
                "selection_criterion": str(np.asarray(payload["selection_criterion"]).item()),
                "selection_score": float(np.asarray(payload["selection_score"]).item()),
                "n_candidates": int(len(payload["candidate_rows"])),
                "true_sample_row": int(np.asarray(payload["true_sample_row"]).item()),
            }
        )
    summary = summary.rename(columns={"top1_accuracy": "tie_aware_top1_accuracy"})
    return _write_tables(
        (
            (audit_summary, "same_formula_audit_summary.csv"),
            (distribution, "same_formula_group_size_distribution.csv"),
            (performance, "same_formula_performance_by_candidate_count.csv"),
            (similarity_performance, "same_formula_performance_by_structural_similarity.csv"),
            (summary, "same_formula_ranking_metrics.csv"),
            (pd.DataFrame(examples), "same_formula_example_selection.csv"),
        ),
        analysis_dir,
        tables_dir,
    )


def dataset_and_filtering_audit(
    dataset_path: Path,
    data_config: dict[str, Any],
    analysis_dir: Path,
    tables_dir: Path,
) -> list[Path]:
    raw_dir = Path(data_config["data"].get("raw_dir", "data/raw/qme14s"))
    paths = _qme14s_paths(raw_dir, data_config["data"].get("qme14s_paths", {}))
    ir, frequency = read_qme14s_broadened(paths["ir"])
    raman, raman_frequency = read_qme14s_broadened(paths["raman"])
    if not np.array_equal(frequency, raman_frequency):
        raise ValueError("Raw IR and Raman frequency axes differ.")
    n_rows = min(len(ir), len(raman))
    ir = ir[:n_rows]
    raman = raman[:n_rows]
    quality = data_config["data"]["quality_filter"]
    ir_flags = _quality_components(ir, frequency, quality)
    raman_flags = _quality_components(raman, frequency, quality)
    rows = []
    categories = {
        "IR exact-zero only": ir_flags["exact_zero"] & ~raman_flags["exact_zero"],
        "Raman exact-zero only": raman_flags["exact_zero"] & ~ir_flags["exact_zero"],
        "exact-zero in both": ir_flags["exact_zero"] & raman_flags["exact_zero"],
        "any non-finite spectrum": ir_flags["nonfinite"] | raman_flags["nonfinite"],
        "IR edge artifact": ir_flags["edge"],
        "Raman edge artifact": raman_flags["edge"],
        "edge artifact in both": ir_flags["edge"] & raman_flags["edge"],
        "near-zero or non-finite overlap": (
            (ir_flags["near_zero"] | ir_flags["nonfinite"])
            & (raman_flags["near_zero"] | raman_flags["nonfinite"])
        ),
        "any modality failure": ir_flags["failed"] | raman_flags["failed"],
    }
    for label, mask in categories.items():
        rows.append({"category": label, "molecules": int(mask.sum())})
    filtering = pd.DataFrame(rows)

    with np.load(dataset_path, allow_pickle=True) as data:
        canonical = data["canonical_smiles"].astype(str)
        ir_processed = np.asarray(data["ir"], dtype=np.float32)
        raman_processed = np.asarray(data["raman"], dtype=np.float32)
    counts = pd.Series(canonical).value_counts()
    duplicate_counts = counts[counts > 1]
    indices_by_label: dict[str, list[int]] = defaultdict(list)
    for index, label in enumerate(canonical):
        if counts[label] > 1:
            indices_by_label[label].append(index)
    exact_groups = 0
    varying_groups = 0
    for indices in indices_by_label.values():
        signatures = {
            hashlib.sha256(
                np.ascontiguousarray(ir_processed[index]).tobytes()
                + np.ascontiguousarray(raman_processed[index]).tobytes()
            ).hexdigest()
            for index in indices
        }
        if len(signatures) == 1:
            exact_groups += 1
        else:
            varying_groups += 1
    duplicates = pd.DataFrame(
        [
            {
                "retained_rows": int(len(canonical)),
                "unique_canonical_smiles": int(len(counts)),
                "duplicate_groups": int(len(duplicate_counts)),
                "rows_in_duplicate_groups": int(duplicate_counts.sum()),
                "median_duplicate_group_size": (
                    float(duplicate_counts.median()) if len(duplicate_counts) else 1.0
                ),
                "maximum_duplicate_group_size": (
                    int(duplicate_counts.max()) if len(duplicate_counts) else 1
                ),
                "groups_with_identical_processed_spectral_pairs": int(exact_groups),
                "groups_with_distinct_processed_spectral_pairs": int(varying_groups),
                "deduplicated_before_training": False,
                "partitioning_rule": "all rows sharing a canonical SMILES were assigned to one partition",
                "interpretation": (
                    "Identical processed pairs are exact repeats at the model-input level. Distinct processed "
                    "pairs are separate records, but the source metadata do not identify whether they reflect "
                    "different conformers or repeated calculations."
                ),
            }
        ]
    )
    return _write_tables(
        (
            (filtering, "dataset_filtering_overlap_audit.csv"),
            (duplicates, "canonical_smiles_duplicate_audit.csv"),
        ),
        analysis_dir,
        tables_dir,
    )


def _quality_components(
    spectra: np.ndarray,
    frequency: np.ndarray,
    cfg: dict[str, Any],
) -> dict[str, np.ndarray]:
    spectra = np.asarray(spectra, dtype=np.float32)
    finite = np.isfinite(spectra).all(axis=1)
    safe = np.where(np.isfinite(spectra), spectra, 0.0)
    max_abs = np.max(np.abs(safe), axis=1)
    exact_zero = max_abs == 0.0
    near_zero = max_abs <= float(cfg["near_zero_threshold"])
    valid = finite & ~near_zero
    normalized = np.zeros_like(safe)
    normalized[valid] = safe[valid] / max_abs[valid, None]
    low_mask = frequency <= float(cfg["low_frequency_max_cm1"])
    total_area = np.abs(normalized).sum(axis=1)
    low_area = np.zeros(len(spectra), dtype=float)
    nonzero = total_area > float(cfg["near_zero_threshold"])
    low_area[nonzero] = np.abs(normalized[nonzero][:, low_mask]).sum(axis=1) / total_area[nonzero]
    edge = (
        valid
        & (np.argmax(normalized, axis=1) == 0)
        & (normalized[:, 0] >= float(cfg["edge_max_norm_threshold"]))
        & (low_area > float(cfg["low_frequency_area_threshold"]))
    )
    nonfinite = ~finite
    return {
        "exact_zero": exact_zero,
        "near_zero": near_zero,
        "nonfinite": nonfinite,
        "edge": edge,
        "failed": nonfinite | near_zero | edge,
    }


def scaffold_split_audit(
    dataset_path: Path,
    campaign: dict[str, Any],
    analysis_dir: Path,
    tables_dir: Path,
) -> list[Path]:
    Chem, *_ = require_rdkit()
    from rdkit import rdBase
    from rdkit.Chem.Scaffolds import MurckoScaffold

    with np.load(dataset_path, allow_pickle=True) as data:
        smiles = data["smiles"].astype(str)
    split_path = (
        Path(campaign["campaign"]["manifest_root"])
        / "splits"
        / "bemis_murcko_scaffold.npz"
    )
    with np.load(split_path) as split:
        partitions = {
            name: np.asarray(split[f"{name}_idx"], dtype=int)
            for name in ("train", "val", "test")
        }
    labels = np.asarray(
        [
            MurckoScaffold.MurckoScaffoldSmiles(
                mol=Chem.MolFromSmiles(value),
                includeChirality=False,
            )
            for value in smiles
        ],
        dtype=object,
    )
    rows = []
    for name, indices in {"overall": np.arange(len(smiles)), **partitions}.items():
        partition_labels = labels[indices]
        counts = pd.Series(partition_labels).value_counts()
        largest_label = str(counts.index[0])
        acyclic = partition_labels == ""
        rows.append(
            {
                "partition": name,
                "molecules": int(len(indices)),
                "unique_scaffold_groups": int(len(counts)),
                "largest_scaffold_group_size": int(counts.iloc[0]),
                "largest_scaffold_group_fraction": float(counts.iloc[0] / len(indices)),
                "largest_scaffold": largest_label or "<empty scaffold: acyclic>",
                "acyclic_molecules": int(acyclic.sum()),
                "acyclic_fraction": float(acyclic.mean()),
                "empty_scaffold_handling": "all acyclic molecules share the empty-string scaffold group",
                "rdkit_function": "rdkit.Chem.Scaffolds.MurckoScaffold.MurckoScaffoldSmiles",
                "include_chirality": False,
                "rdkit_version": rdBase.rdkitVersion,
            }
        )
    table = pd.DataFrame(rows)
    return _write_tables(
        ((table, "scaffold_split_audit.csv"),),
        analysis_dir,
        tables_dir,
    )


def representation_audit(
    dataset_path: Path,
    campaign: dict[str, Any],
    analysis_dir: Path,
    tables_dir: Path,
) -> list[Path]:
    with np.load(dataset_path, allow_pickle=True) as data:
        smiles = data["smiles"].astype(str)
        canonical_split = {
            name: np.asarray(data[f"{name}_idx"], dtype=int)
            for name in ("train", "val", "test")
        }
    tokens: dict[str, list[list[str]]] = {name: [] for name in REPRESENTATIONS}
    strategies: list[str] = []
    for value in smiles:
        tokens["smiles"].append(tokenize_smiles(value))
        selfies_tokens, strategy = tokenize_selfies_with_strategy(value)
        tokens["selfies"].append(selfies_tokens)
        strategies.append(strategy)
        tokens["formula"].append(tokenize_formula(value))

    length_rows = []
    unknown_rows = []
    vocab_rows = []
    for representation in REPRESENTATIONS:
        training_vocab = _token_union(tokens[representation], canonical_split["train"])
        vocab_rows.append(
            {
                "representation": representation,
                "partition": "canonical training",
                "vocabulary_size_including_special_tokens": len(training_vocab) + 3,
                "special_tokens": f"{PAD_TOKEN}, {UNK_TOKEN}, {CLS_TOKEN}",
            }
        )
        for partition, indices in {"overall": np.arange(len(smiles)), **canonical_split}.items():
            lengths = np.asarray([1 + len(tokens[representation][int(index)]) for index in indices])
            length_rows.append(
                {
                    "representation": representation,
                    "partition": partition,
                    "molecules": int(len(indices)),
                    "mean_tokens_including_cls": float(lengths.mean()),
                    "median_tokens_including_cls": float(np.median(lengths)),
                    "p95_tokens_including_cls": float(np.quantile(lengths, 0.95)),
                    "p99_tokens_including_cls": float(np.quantile(lengths, 0.99)),
                    "maximum_tokens_including_cls": int(lengths.max()),
                    "truncated_at_192_count": int(np.sum(lengths > 192)),
                    "truncated_at_192_fraction": float(np.mean(lengths > 192)),
                }
            )
            if partition in {"val", "test"}:
                unknown_rows.append(
                    _unknown_token_row(
                        representation,
                        "canonical_random_split",
                        partition,
                        tokens[representation],
                        indices,
                        training_vocab,
                    )
                )
    manifest_root = Path(campaign["campaign"]["manifest_root"]) / "splits"
    holdout_rows = []
    for split_path in sorted(manifest_root.glob("element_*_holdout.npz")):
        with np.load(split_path) as split:
            train_idx = np.asarray(split["train_idx"], dtype=int)
            test_idx = np.asarray(split["test_idx"], dtype=int)
        for representation in REPRESENTATIONS:
            vocabulary = _token_union(tokens[representation], train_idx)
            holdout_rows.append(
                _unknown_token_row(
                    representation,
                    split_path.stem,
                    "test",
                    tokens[representation],
                    test_idx,
                    vocabulary,
                )
            )
    strategy_rows = []
    strategy_array = np.asarray(strategies, dtype=object)
    for strategy in sorted(set(strategies)):
        indices = np.flatnonzero(strategy_array == strategy)
        examples = "; ".join(smiles[indices[:5]])
        strategy_rows.append(
            {
                "selfies_conversion_strategy": strategy,
                "molecules": int(len(indices)),
                "fraction": float(len(indices) / len(smiles)),
                "contains_directional_bond_marker": int(
                    np.sum([("\\" in smiles[index] or "/" in smiles[index]) for index in indices])
                ),
                "mean_selfies_tokens": float(
                    np.mean([len(tokens["selfies"][int(index)]) for index in indices])
                ),
                "example_smiles": examples,
            }
        )
    return _write_tables(
        (
            (pd.DataFrame(vocab_rows), "representation_vocabulary_audit.csv"),
            (pd.DataFrame(length_rows), "representation_sequence_length_audit.csv"),
            (pd.DataFrame(unknown_rows), "representation_unknown_token_audit.csv"),
            (pd.DataFrame(holdout_rows), "element_holdout_unknown_token_audit.csv"),
            (pd.DataFrame(strategy_rows), "selfies_fallback_audit.csv"),
        ),
        analysis_dir,
        tables_dir,
    )


def _token_union(rows: list[list[str]], indices: Iterable[int]) -> set[str]:
    vocabulary: set[str] = set()
    for index in indices:
        vocabulary.update(rows[int(index)])
    return vocabulary


def _unknown_token_row(
    representation: str,
    split: str,
    partition: str,
    token_rows: list[list[str]],
    indices: np.ndarray,
    vocabulary: set[str],
) -> dict[str, Any]:
    unknown_count = 0
    total_count = 0
    molecules_with_unknown = 0
    for index in indices:
        row = token_rows[int(index)]
        row_unknown = sum(token not in vocabulary for token in row)
        unknown_count += row_unknown
        total_count += len(row)
        molecules_with_unknown += int(row_unknown > 0)
    return {
        "representation": representation,
        "split": split,
        "partition": partition,
        "molecules": int(len(indices)),
        "training_vocabulary_size_including_special_tokens": int(len(vocabulary) + 3),
        "unknown_tokens": int(unknown_count),
        "non_special_tokens": int(total_count),
        "unknown_token_fraction": float(unknown_count / total_count) if total_count else 0.0,
        "molecules_with_unknown": int(molecules_with_unknown),
        "molecule_unknown_fraction": float(molecules_with_unknown / len(indices)) if len(indices) else 0.0,
    }


MODE_DATA_CATEGORIES = (
    "harmonic_frequency",
    "normal_mode_displacement",
    "ir_mode_intensity",
    "raman_mode_activity",
    "dipole_derivative",
    "polarizability_derivative",
    "hessian",
)

# QMe14S field names that do not spell out the quantity (Table 1 of the dataset paper).
QME14S_FIELD_CATEGORIES = {
    "hii": "hessian",
    "hij": "hessian",
    "dedipole": "dipole_derivative",
    "depolar": "polarizability_derivative",
}


def classify_mode_dataset_path(path: str) -> list[str]:
    """Classify HDF5 dataset names without loading their numerical contents."""
    normalized = path.lower().replace("-", "_")
    categories: list[str] = []
    if "freq" in normalized or "wavenumber" in normalized:
        categories.append("harmonic_frequency")
    if (
        any(token in normalized for token in ("normal_mode", "vib_mode", "vibration"))
        and any(token in normalized for token in ("disp", "vector", "eigen", "coord"))
    ):
        categories.append("normal_mode_displacement")
    if "ir" in normalized and any(
        token in normalized for token in ("inten", "activity", "strength")
    ):
        categories.append("ir_mode_intensity")
    if "raman" in normalized and any(
        token in normalized for token in ("inten", "activity", "strength")
    ):
        categories.append("raman_mode_activity")
    if "dipole" in normalized and any(
        token in normalized for token in ("deriv", "gradient", "response")
    ):
        categories.append("dipole_derivative")
    if "polar" in normalized and any(
        token in normalized for token in ("deriv", "gradient", "response")
    ):
        categories.append("polarizability_derivative")
    field_category = QME14S_FIELD_CATEGORIES.get(normalized.rsplit("/", 1)[-1])
    if field_category and field_category not in categories:
        categories.append(field_category)
    return categories


def mode_data_availability_audit(
    metadata_path: Path,
    raw_indices: np.ndarray,
    analysis_dir: Path,
    tables_dir: Path,
    *,
    maximum_groups: int = 128,
) -> list[Path]:
    """Inventory whether QMe14S metadata supports mode-resolved interpretation."""
    try:
        import h5py
    except ImportError as exc:
        raise ImportError("Mode-data auditing requires h5py.") from exc

    raw_indices = np.asarray(raw_indices, dtype=np.int64)
    if len(raw_indices) == 0:
        raise ValueError("Mode-data audit received no retained raw indices.")
    sample_positions = np.linspace(
        0,
        len(raw_indices) - 1,
        num=min(maximum_groups, len(raw_indices)),
        dtype=int,
    )
    sampled_indices = np.unique(raw_indices[sample_positions])
    inventory: dict[str, dict[str, Any]] = {}
    missing_groups = 0
    with h5py.File(metadata_path, "r") as h5:
        for raw_index in sampled_indices:
            group_name = f"data_{int(raw_index)}"
            if group_name not in h5:
                missing_groups += 1
                continue
            group = h5[group_name]

            def record(name: str, obj: Any) -> None:
                if not isinstance(obj, h5py.Dataset):
                    return
                entry = inventory.setdefault(
                    name,
                    {
                        "relative_dataset_path": name,
                        "observed_group_count": 0,
                        "shape_examples": set(),
                        "dtype_examples": set(),
                        "categories": set(),
                    },
                )
                entry["observed_group_count"] += 1
                entry["shape_examples"].add(str(tuple(obj.shape)))
                entry["dtype_examples"].add(str(obj.dtype))
                entry["categories"].update(classify_mode_dataset_path(name))

            group.visititems(record)
    inventory_rows = []
    observed_categories: set[str] = set()
    for path, entry in sorted(inventory.items()):
        categories = sorted(entry["categories"])
        observed_categories.update(categories)
        inventory_rows.append(
            {
                "relative_dataset_path": path,
                "observed_group_count": int(entry["observed_group_count"]),
                "shape_examples": "; ".join(sorted(entry["shape_examples"])),
                "dtype_examples": "; ".join(sorted(entry["dtype_examples"])),
                "mode_data_categories": "; ".join(categories) if categories else "none",
            }
        )
    category_rows = [
        {
            "category": category,
            "available_in_sampled_metadata": category in observed_categories,
            "matching_dataset_paths": "; ".join(
                row["relative_dataset_path"]
                for row in inventory_rows
                if category in row["mode_data_categories"].split("; ")
            ),
        }
        for category in MODE_DATA_CATEGORIES
    ]
    core = {
        "harmonic_frequency",
        "normal_mode_displacement",
        "ir_mode_intensity",
        "raman_mode_activity",
    }
    decision = pd.DataFrame(
        [
            {
                "metadata_file": str(metadata_path),
                "sampled_retained_molecule_groups": int(len(sampled_indices)),
                "missing_sampled_groups": int(missing_groups),
                "dataset_paths_observed": int(len(inventory_rows)),
                "mode_level_interpretation_supported": core.issubset(observed_categories),
                "required_categories": "; ".join(sorted(core)),
                "observed_categories": "; ".join(sorted(observed_categories)) or "none",
                "decision_rule": (
                    "Mode-level chemical interpretation is attempted only when frequencies, "
                    "normal-mode displacements, IR mode intensities, and Raman mode activities "
                    "are all present in the source metadata."
                ),
            }
        ]
    )
    return _write_tables(
        (
            (pd.DataFrame(inventory_rows), "qme14s_hdf5_dataset_inventory.csv"),
            (pd.DataFrame(category_rows), "mode_data_category_audit.csv"),
            (decision, "mode_data_availability_audit.csv"),
        ),
        analysis_dir,
        tables_dir,
    )


def fingerprint_and_environment_audit(
    analysis_dir: Path,
    tables_dir: Path,
) -> list[Path]:
    from rdkit import rdBase

    fingerprint = pd.DataFrame(
        [
            {"setting": "generator", "value": "rdFingerprintGenerator.GetMorganGenerator"},
            {"setting": "radius", "value": "2"},
            {"setting": "fpSize", "value": "2048"},
            {"setting": "countSimulation", "value": "False"},
            {"setting": "includeChirality", "value": "False"},
            {"setting": "useBondTypes", "value": "True"},
            {"setting": "onlyNonzeroInvariants", "value": "False"},
            {"setting": "includeRingMembership", "value": "True"},
            {"setting": "atomInvariantsGenerator", "value": "RDKit default"},
            {"setting": "bondInvariantsGenerator", "value": "RDKit default"},
            {"setting": "includeRedundantEnvironments", "value": "False"},
            {"setting": "output", "value": "binary bit vector from GetFingerprint"},
        ]
    )
    versions = [
        {"package": "Python", "version": platform.python_version()},
        {"package": "RDKit", "version": rdBase.rdkitVersion},
    ]
    for package in ("numpy", "pandas", "torch", "selfies"):
        try:
            module = __import__(package)
            version = str(getattr(module, "__version__", "not exposed"))
        except ImportError:
            version = "not installed"
        versions.append({"package": package, "version": version})
    return _write_tables(
        (
            (fingerprint, "fingerprint_generator_settings.csv"),
            (pd.DataFrame(versions), "software_environment.csv"),
        ),
        analysis_dir,
        tables_dir,
    )


def loss_sensitivity_audit(
    output_root: Path,
    analysis_dir: Path,
    tables_dir: Path,
) -> list[Path]:
    """Summarize the already completed preflight loss comparison."""
    results_path = output_root / "preflight/preflight_results.csv"
    if not results_path.exists():
        raise FileNotFoundError(results_path)
    results = pd.read_csv(results_path)
    loss_rows = results[results.subgroup == "loss"].copy()
    if len(loss_rows) != 54:
        raise RuntimeError(f"Expected 54 completed preflight loss runs, found {len(loss_rows)}.")

    labels = []
    for config_path in loss_rows.config_path:
        resolved = load_config(config_path)
        loss = resolved["loss"]
        weights = (
            float(loss.get("cosine_weight", 0.0)),
            float(loss.get("cdf_weight", 0.0)),
            float(loss.get("derivative_weight", 0.0)),
            float(loss.get("smoothness_weight", 0.0)),
        )
        if weights == (0.0, 0.0, 0.0, 0.0):
            labels.append("MSE")
        elif weights == (0.1, 0.0, 0.0, 0.0):
            labels.append("MSE + cosine")
        elif weights == (0.1, 0.05, 0.02, 0.001):
            labels.append("composite")
        else:
            raise RuntimeError(f"Unexpected preflight loss weights in {config_path}: {weights}")
    loss_rows["loss_definition"] = labels
    seed_table = loss_rows[
        ["model", "direction", "seed", "loss_definition", "rmse", "mae", "cosine_similarity"]
    ].sort_values(["model", "direction", "seed", "loss_definition"])
    summary = (
        seed_table.groupby(["model", "direction", "loss_definition"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            validation_rmse_mean=("rmse", "mean"),
            validation_rmse_sd=("rmse", "std"),
            validation_mae_mean=("mae", "mean"),
            validation_cosine_mean=("cosine_similarity", "mean"),
        )
    )
    effect_rows = []
    for (direction, loss_definition), block in seed_table.groupby(
        ["direction", "loss_definition"]
    ):
        reference = block[block.model == "st"][["seed", "rmse"]].rename(
            columns={"rmse": "reference_rmse"}
        )
        for model in ("fp_st", "smiles_cross_st"):
            candidate = block[block.model == model][["seed", "rmse"]].rename(
                columns={"rmse": "candidate_rmse"}
            )
            paired = reference.merge(candidate, on="seed", validate="one_to_one")
            delta = paired.reference_rmse - paired.candidate_rmse
            effect_rows.append(
                {
                    "direction": direction,
                    "loss_definition": loss_definition,
                    "candidate_model": model,
                    "reference_model": "st",
                    "n_seeds": int(len(paired)),
                    "mean_validation_rmse_improvement": float(delta.mean()),
                    "minimum_seed_improvement": float(delta.min()),
                    "maximum_seed_improvement": float(delta.max()),
                    "positive_seed_count": int(np.sum(delta > 0)),
                    "effect_definition": "validation RMSE(ST) - validation RMSE(candidate)",
                }
            )
    return _write_tables(
        (
            (seed_table, "preflight_loss_sensitivity_seed_level.csv"),
            (summary, "preflight_loss_sensitivity_summary.csv"),
            (pd.DataFrame(effect_rows), "preflight_loss_information_effects.csv"),
        ),
        analysis_dir,
        tables_dir,
    )
def invalid_trial_audit(
    output_root: Path,
    analysis_dir: Path,
    tables_dir: Path,
) -> list[Path]:
    rows = []
    for path in sorted((output_root / "tuning").rglob("invalid_trial.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows.append(
            {
                "path": str(path),
                "state": payload.get("state"),
                "reason": payload.get("reason"),
                "config_sha256": payload.get("config_sha256"),
                "stability_reasons": json.dumps(
                    (payload.get("checkpoint_stability") or {}).get("reasons", [])
                ),
                "prediction_std": (payload.get("checkpoint_stability") or {}).get("prediction_std"),
                "molecule_mean_std": (payload.get("checkpoint_stability") or {}).get("molecule_mean_std"),
                "active_fraction": (payload.get("checkpoint_stability") or {}).get("active_fraction"),
                "maximum": (payload.get("checkpoint_stability") or {}).get("maximum"),
            }
        )
    table = pd.DataFrame(rows)
    if len(table) != 6:
        raise RuntimeError(f"Expected six invalid matched tuning trials, found {len(table)}.")
    return _write_tables(
        ((table, "invalid_matched_trial_audit.csv"),),
        analysis_dir,
        tables_dir,
    )


def _write_tables(
    tables: Iterable[tuple[pd.DataFrame, str]],
    analysis_dir: Path,
    publication_dir: Path,
) -> list[Path]:
    outputs = []
    for table, name in tables:
        analysis_path = analysis_dir / name
        publication_path = publication_dir / name
        table.to_csv(analysis_path, index=False)
        table.to_csv(publication_path, index=False)
        outputs.extend([analysis_path, publication_path])
    return outputs
