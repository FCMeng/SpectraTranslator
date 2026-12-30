from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from spectra_translator.analysis.common import analysis_dirs, matched_final_rows
from spectra_translator.analysis.ranking_utils import (
    candidate_similarity_summary,
    tie_aware_rank_metrics,
    unique_formula_groups,
)
from spectra_translator.config import load_config
from spectra_translator.data.dataset import SpectraDataset
from spectra_translator.training import _forward_model, build_model
from spectra_translator.utils import get_device


RANKING_MODELS = (
    "formula_cross_st",
    "fp_st",
    "smiles_cross_st",
    "selfies_cross_st",
    "fp_only",
    "smiles_only",
)

DEFAULT_MULTI_SEED_MODELS = (
    "fp_st",
    "smiles_cross_st",
    "selfies_cross_st",
)


def analyze_candidate_ranking(config: dict[str, Any]) -> list[Path]:
    final_rows = matched_final_rows(config)
    ranking_cfg = config["candidate_ranking"]
    selected_seeds = {int(seed) for seed in ranking_cfg.get("seeds", [42, 43, 44, 45, 46])}
    multi_seed_models = set(
        ranking_cfg.get("multi_seed_models", DEFAULT_MULTI_SEED_MODELS)
    )
    campaign_rows = [
        row
        for row in final_rows
        if row["model"] in RANKING_MODELS
        and int(row["seed"]) in selected_seeds
        and (row["model"] in multi_seed_models or int(row["seed"]) == 42)
    ]
    maximum_candidates = int(ranking_cfg["maximum_candidates"])
    minimum_candidates = int(ranking_cfg["minimum_candidates"])
    top5_minimum_candidates = int(ranking_cfg.get("top5_minimum_candidates", 5))
    sampling_seed = int(ranking_cfg["sampling_seed"])
    detail_rows = []
    examples: dict[str, dict[str, Any]] = {}
    similarity_cache: dict[tuple[str, int], dict[str, float]] = {}
    for row in campaign_rows:
        run_config = load_config(row["config_path"])
        dataset_path = Path(run_config["data"]["processed_dir"]) / "dataset.npz"
        raw = np.load(dataset_path, allow_pickle=True)
        test_indices = np.asarray(raw["test_idx"], dtype=int)
        test_smiles = raw["smiles"][test_indices].astype(str).tolist()
        groups, canonical_by_row, raw_group_sizes = unique_formula_groups(test_smiles)
        dataset = SpectraDataset(
            dataset_path,
            "test",
            row["direction"],
            smiles_tokenizer=run_config["data"].get("smiles_tokenizer"),
            structure_path=run_config["data"].get("structure_path"),
            split_indices_path=run_config["data"].get("split_indices_path"),
            seed=42,
        )
        device = get_device(run_config["train"].get("device", "cuda"))
        checkpoint = torch.load(Path(row["output_dir"]) / "best.pt", map_location=device, weights_only=False)
        model = build_model(
            run_config, dataset.spectrum_length, dataset.structure_dim, dataset.smiles_vocab_size
        ).to(device)
        model.load_state_dict(checkpoint["model_state"])
        model.eval()
        with torch.no_grad():
            for formula, members in groups.items():
                if len(members) < minimum_candidates:
                    continue
                for true_row in members:
                    query_rng = np.random.default_rng(sampling_seed + int(true_row))
                    candidates = capped_candidates(members, true_row, maximum_candidates, query_rng)
                    source = dataset.source[true_row].unsqueeze(0).repeat(len(candidates), 1).to(device)
                    structure = dataset.structure[candidates].to(device)
                    batch: dict[str, torch.Tensor] = {"source": source, "structure": structure}
                    if dataset.smiles_tokens is not None:
                        batch["smiles_tokens"] = dataset.smiles_tokens[candidates]
                        batch["smiles_mask"] = dataset.smiles_mask[candidates]
                    prediction = _forward_model(model, batch, source, structure, device).cpu().numpy()
                    target = dataset.target[true_row].numpy()
                    scores = np.sqrt(np.mean((prediction - target[None, :]) ** 2, axis=1))
                    true_candidate = candidates.index(true_row)
                    rank_metrics = tie_aware_rank_metrics(scores, true_candidate, top_k=5)
                    similarity = similarity_cache.setdefault(
                        (formula, int(true_row)),
                        candidate_similarity_summary(canonical_by_row, candidates, true_row),
                    )
                    rank = rank_metrics["average_rank"]
                    detail_rows.append(
                        ranking_row(
                            row["model"],
                            row["direction"],
                            int(row["seed"]),
                            formula,
                            true_row,
                            canonical_by_row[true_row],
                            raw_group_sizes[formula],
                            len(members),
                            len(candidates),
                            rank_metrics,
                            top5_minimum_candidates,
                            similarity,
                        )
                    )
                    example_score = (len(candidates) + 1.0) / 2.0 - rank
                    current = examples.get(row["direction"])
                    if (
                        row["model"] == "smiles_cross_st"
                        and int(row["seed"]) == 42
                        and len(candidates) >= 5
                        and (current is None or example_score > float(current["selection_score"]))
                    ):
                        examples[row["direction"]] = {
                            "selection_criterion": "largest improvement over the analytical tie rank",
                            "selection_score": np.asarray(example_score),
                            "true_sample_row": np.asarray(true_row),
                            "candidate_rows": np.asarray(candidates, dtype=np.int64),
                            "formula": formula,
                            "candidate_smiles": raw["smiles"][test_indices[candidates]].astype(str),
                            "scores": scores.astype(np.float32),
                            "true_candidate": np.asarray(true_candidate),
                            "source": dataset.source[true_row].numpy().astype(np.float32),
                            "target": target.astype(np.float32),
                            "predictions": prediction.astype(np.float32),
                            "frequency": raw["frequency"].astype(np.float32),
                        }
    # Source-only prediction is identical for every molecular candidate and therefore defines an analytical tie baseline.
    template = pd.DataFrame(detail_rows)
    if not template.empty:
        tie_rows = []
        for _, row in template[
            (template.model == "formula_cross_st") & (template.seed == 42)
        ].iterrows():
            n = int(row.n_candidates)
            tie_metrics = tie_aware_rank_metrics(np.zeros(n, dtype=float), true_index=0, top_k=5)
            tie_rows.append(
                ranking_row(
                    "source_only_tie",
                    row.direction,
                    42,
                    row.formula,
                    int(row.true_sample_row),
                    row.query_canonical_smiles,
                    int(row.raw_formula_group_size),
                    int(row.unique_formula_group_size),
                    n,
                    tie_metrics,
                    top5_minimum_candidates,
                    {
                        "mean_candidate_tanimoto_to_query": float(
                            row.mean_candidate_tanimoto_to_query
                        ),
                        "maximum_candidate_tanimoto_to_query": float(
                            row.maximum_candidate_tanimoto_to_query
                        ),
                    },
                )
            )
        detail_rows.extend(tie_rows)
    detail = pd.DataFrame(detail_rows)
    if detail.empty:
        raise RuntimeError("No same-formula candidate groups were evaluated.")
    seed_summary = (
        detail.groupby(["model", "direction", "seed"], as_index=False)
        .agg(
            n_queries=("true_sample_row", "size"),
            top1_accuracy=("fractional_top1", "mean"),
            mean_reciprocal_rank=("reciprocal_rank", "mean"),
            normalized_rank=("normalized_rank", "mean"),
            top5_accuracy=("top5", "mean"),
        )
    )
    summary = (
        seed_summary.groupby(["model", "direction"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            n_queries_per_seed=("n_queries", "median"),
            top1_accuracy=("top1_accuracy", "mean"),
            top1_seed_sd=("top1_accuracy", "std"),
            mean_reciprocal_rank=("mean_reciprocal_rank", "mean"),
            mean_reciprocal_rank_seed_sd=("mean_reciprocal_rank", "std"),
            normalized_rank=("normalized_rank", "mean"),
            normalized_rank_seed_sd=("normalized_rank", "std"),
            top5_accuracy=("top5_accuracy", "mean"),
            top5_accuracy_seed_sd=("top5_accuracy", "std"),
        )
    )
    summary["n_queries"] = summary.n_queries_per_seed.astype(int)
    interval_rows = []
    n_bootstrap = int(config.get("bootstrap_replicates", 5000))
    bootstrap_seed = int(config.get("bootstrap_seed", 42))
    for (model, direction), group in detail.groupby(["model", "direction"]):
        for metric in ("fractional_top1", "reciprocal_rank", "normalized_rank", "top5"):
            result = hierarchical_candidate_bootstrap(
                group,
                metric,
                n_bootstrap=n_bootstrap,
                seed=bootstrap_seed,
            )
            interval_rows.append(
                {
                    "model": model,
                    "direction": direction,
                    "metric": metric,
                    "resampling_unit": "training seed and exact molecular-formula candidate group",
                    **result,
                }
            )
    interval_table = pd.DataFrame(interval_rows)
    analysis_dir, tables_dir = analysis_dirs(config, "candidate_ranking")
    detail_path = analysis_dir / "candidate_ranks.csv.gz"
    summary_path = analysis_dir / "candidate_ranking_summary.csv"
    seed_summary_path = analysis_dir / "candidate_ranking_seed_summary.csv"
    publication_path = tables_dir / "same_formula_candidate_ranking.csv"
    interval_path = analysis_dir / "candidate_group_bootstrap_intervals.csv"
    interval_publication_path = tables_dir / "candidate_group_bootstrap_intervals.csv"
    detail.to_csv(detail_path, index=False, compression="gzip")
    summary.to_csv(summary_path, index=False)
    seed_summary.to_csv(seed_summary_path, index=False)
    summary.to_csv(publication_path, index=False)
    interval_table.to_csv(interval_path, index=False)
    interval_table.to_csv(interval_publication_path, index=False)
    outputs = [
        detail_path,
        summary_path,
        seed_summary_path,
        publication_path,
        interval_path,
        interval_publication_path,
    ]
    for direction, payload in examples.items():
        labels, comparison = comparison_predictions(
            [row for row in final_rows if int(row["seed"]) == 42], direction, payload
        )
        payload["comparison_models"] = np.asarray(labels, dtype=object)
        payload["comparison_predictions"] = comparison.astype(np.float32)
        path = analysis_dir / f"candidate_example_{direction}.npz"
        np.savez_compressed(path, **payload)
        outputs.append(path)
    return outputs


def comparison_predictions(
    final_rows: list[dict[str, Any]], direction: str, example: dict[str, Any]
) -> tuple[list[str], np.ndarray]:
    labels = ["st", "fp_st", "smiles_cross_st"]
    outputs: list[np.ndarray] = []
    candidates = np.asarray(example["candidate_rows"], dtype=int)
    true_row = int(np.asarray(example["true_sample_row"]).item())
    true_candidate = int(np.asarray(example["true_candidate"]).item())
    for label in labels:
        matching = [row for row in final_rows if row["direction"] == direction and row["model"] == label]
        if len(matching) != 1:
            raise RuntimeError(f"Expected one seed-42 checkpoint for {label}/{direction}, found {len(matching)}")
        row = matching[0]
        run_config = load_config(row["config_path"])
        dataset_path = Path(run_config["data"]["processed_dir"]) / "dataset.npz"
        dataset = SpectraDataset(
            dataset_path,
            "test",
            direction,
            smiles_tokenizer=run_config["data"].get("smiles_tokenizer"),
            structure_path=run_config["data"].get("structure_path"),
            split_indices_path=run_config["data"].get("split_indices_path"),
            seed=42,
        )
        device = get_device(run_config["train"].get("device", "cuda"))
        checkpoint_path = Path(row["output_dir"]) / "best.pt"
        try:
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        except TypeError:
            checkpoint = torch.load(checkpoint_path, map_location=device)
        model = build_model(run_config, dataset.spectrum_length, dataset.structure_dim, dataset.smiles_vocab_size).to(device)
        model.load_state_dict(checkpoint["model_state"])
        model.eval()
        source = dataset.source[true_row].unsqueeze(0).repeat(len(candidates), 1).to(device)
        structure = dataset.structure[candidates].to(device)
        batch: dict[str, torch.Tensor] = {"source": source, "structure": structure}
        if dataset.smiles_tokens is not None:
            batch["smiles_tokens"] = dataset.smiles_tokens[candidates]
            batch["smiles_mask"] = dataset.smiles_mask[candidates]
        with torch.no_grad():
            predictions = _forward_model(model, batch, source, structure, device).cpu().numpy()
        outputs.append(predictions[true_candidate])
    return labels, np.stack(outputs)


def formula_groups(smiles: list[str]) -> dict[str, list[int]]:
    """Backward-compatible unique-connectivity formula groups."""
    groups, _, _ = unique_formula_groups(smiles)
    return groups


def capped_candidates(
    members: list[int], true_row: int, maximum: int, rng: np.random.Generator
) -> list[int]:
    if len(members) <= maximum:
        return sorted(members)
    alternatives = [value for value in members if value != true_row]
    selected = rng.choice(alternatives, size=maximum - 1, replace=False).tolist()
    return sorted([true_row, *map(int, selected)])


def ranking_row(
    model: str,
    direction: str,
    seed: int,
    formula: str,
    true_row: int,
    query_canonical_smiles: str,
    raw_formula_group_size: int,
    unique_formula_group_size: int,
    n_candidates: int,
    rank_metrics: dict[str, float],
    top5_minimum_candidates: int,
    similarity: dict[str, float],
) -> dict[str, Any]:
    rank = float(rank_metrics["average_rank"])
    return {
        "model": model,
        "direction": direction,
        "seed": int(seed),
        "formula": formula,
        "true_sample_row": true_row,
        "query_canonical_smiles": query_canonical_smiles,
        "raw_formula_group_size": int(raw_formula_group_size),
        "unique_formula_group_size": int(unique_formula_group_size),
        "n_candidates": n_candidates,
        "rank": rank,
        "fractional_top1": float(rank_metrics["fractional_top1"]),
        "reciprocal_rank": float(rank_metrics["expected_reciprocal_rank"]),
        "normalized_rank": (rank - 1.0) / max(n_candidates - 1, 1),
        "top5": (
            float(rank_metrics["top_k_probability"])
            if n_candidates >= top5_minimum_candidates
            else np.nan
        ),
        "better_candidates": int(rank_metrics["better_candidates"]),
        "tied_candidates": int(rank_metrics["tied_candidates"]),
        **similarity,
    }


def hierarchical_candidate_bootstrap(
    frame: pd.DataFrame,
    metric: str,
    *,
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    """Resample training seeds and complete same-formula groups, with the group sample shared by all seeds."""
    finite = frame[np.isfinite(frame[metric].to_numpy(dtype=float))].copy()
    if finite.empty:
        raise ValueError(f"No finite candidate-ranking values for {metric}.")
    seeds = np.asarray(sorted(finite.seed.unique()), dtype=int)
    formulas = np.asarray(sorted(finite.formula.unique()), dtype=object)
    seed_lookup = {int(value): index for index, value in enumerate(seeds)}
    formula_lookup = {value: index for index, value in enumerate(formulas)}
    sums = np.zeros((len(seeds), len(formulas)), dtype=float)
    counts = np.zeros((len(seeds), len(formulas)), dtype=float)
    grouped = finite.groupby(["seed", "formula"])[metric].agg(["sum", "count"])
    for (seed_value, formula), row in grouped.iterrows():
        seed_index = seed_lookup[int(seed_value)]
        formula_index = formula_lookup[formula]
        sums[seed_index, formula_index] = float(row["sum"])
        counts[seed_index, formula_index] = float(row["count"])
    if np.any(counts.sum(axis=1) == 0):
        raise ValueError(f"At least one seed has no finite candidate-ranking values for {metric}.")
    rng = np.random.default_rng(seed)
    bootstrap = np.empty(n_bootstrap, dtype=float)
    batch_size = 64
    for start in range(0, n_bootstrap, batch_size):
        stop = min(start + batch_size, n_bootstrap)
        size = stop - start
        sampled_seed_indices = rng.integers(
            0, len(seeds), size=(size, len(seeds))
        )
        # All seeds are evaluated on the same queries, so one group resample is shared by every seed slot.
        sampled_formula_indices = rng.integers(0, len(formulas), size=(size, len(formulas)))
        sampled_sums = sums[:, sampled_formula_indices].sum(axis=2)
        sampled_counts = counts[:, sampled_formula_indices].sum(axis=2)
        seed_values = np.divide(
            sampled_sums,
            sampled_counts,
            out=np.full(sampled_sums.shape, np.nan, dtype=float),
            where=sampled_counts > 0,
        ).T
        bootstrap[start:stop] = np.nanmean(np.take_along_axis(seed_values, sampled_seed_indices, axis=1), axis=1)
    seed_means = finite.groupby("seed")[metric].mean().to_numpy(dtype=float)
    low, high = np.quantile(bootstrap, [0.025, 0.975])
    return {
        "mean": float(seed_means.mean()),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "n_observations": int(len(finite)),
        "n_groups": int(finite.formula.nunique()),
        "n_seeds": int(len(seeds)),
        "seed_min": float(seed_means.min()),
        "seed_max": float(seed_means.max()),
        "n_bootstrap": int(n_bootstrap),
    }
