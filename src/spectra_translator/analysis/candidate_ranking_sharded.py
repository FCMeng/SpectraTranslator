from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from spectra_translator.analysis.candidate_ranking import (
    DEFAULT_MULTI_SEED_MODELS,
    RANKING_MODELS,
    capped_candidates,
    comparison_predictions,
    hierarchical_candidate_bootstrap,
    ranking_row,
)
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


def candidate_campaign_rows(config: dict[str, Any]) -> list[dict[str, Any]]:
    ranking_cfg = config["candidate_ranking"]
    selected_seeds = {
        int(seed) for seed in ranking_cfg.get("seeds", [42, 43, 44, 45, 46])
    }
    multi_seed_models = set(
        ranking_cfg.get("multi_seed_models", DEFAULT_MULTI_SEED_MODELS)
    )
    rows = [
        row
        for row in matched_final_rows(config)
        if row["model"] in RANKING_MODELS
        and int(row["seed"]) in selected_seeds
        and (row["model"] in multi_seed_models or int(row["seed"]) == 42)
    ]
    return sorted(
        rows,
        key=lambda row: (str(row["direction"]), str(row["model"]), int(row["seed"])),
    )


def analyze_candidate_ranking_shard(config: dict[str, Any]) -> list[Path]:
    rows = candidate_campaign_rows(config)
    task_id = int(
        os.environ.get(
            "SPECTRA_CANDIDATE_TASK_ID",
            os.environ.get("SLURM_ARRAY_TASK_ID", "-1"),
        )
    )
    if task_id < 0 or task_id >= len(rows):
        raise RuntimeError(
            f"Candidate-ranking task {task_id} is outside 0-{len(rows) - 1}."
        )
    row = rows[task_id]
    detail, example = evaluate_candidate_checkpoint(config, row)
    analysis_dir, _ = analysis_dirs(config, "candidate_ranking")
    shard_dir = analysis_dir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    stem = (
        f"task_{task_id:03d}_{row['model']}_{row['direction']}_seed_{int(row['seed'])}"
    )
    detail_path = shard_dir / f"{stem}.csv.gz"
    metadata_path = shard_dir / f"{stem}.json"
    detail.to_csv(detail_path, index=False, compression="gzip")
    metadata_path.write_text(
        json.dumps(
            {
                "task_id": task_id,
                "expected_tasks": len(rows),
                "model": row["model"],
                "direction": row["direction"],
                "seed": int(row["seed"]),
                "detail_rows": int(len(detail)),
                "checkpoint": str(Path(row["output_dir"]) / "best.pt"),
                "complete": True,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    outputs = [detail_path, metadata_path]
    if example is not None:
        example_path = shard_dir / f"example_{stem}.npz"
        np.savez_compressed(example_path, **example)
        outputs.append(example_path)
    return outputs


def evaluate_candidate_checkpoint(
    config: dict[str, Any], row: dict[str, Any]
) -> tuple[pd.DataFrame, dict[str, Any] | None]:
    ranking_cfg = config["candidate_ranking"]
    maximum_candidates = int(ranking_cfg["maximum_candidates"])
    minimum_candidates = int(ranking_cfg["minimum_candidates"])
    top5_minimum_candidates = int(ranking_cfg.get("top5_minimum_candidates", 5))
    sampling_seed = int(ranking_cfg["sampling_seed"])
    run_config = load_config(row["config_path"])
    dataset_path = Path(run_config["data"]["processed_dir"]) / "dataset.npz"
    with np.load(dataset_path, allow_pickle=True) as raw:
        test_indices = np.asarray(raw["test_idx"], dtype=int)
        test_smiles = raw["smiles"][test_indices].astype(str).tolist()
        frequency = raw["frequency"].astype(np.float32)
        raw_smiles = raw["smiles"][test_indices].astype(str)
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
    checkpoint_path = Path(row["output_dir"]) / "best.pt"
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)
    model = build_model(
        run_config,
        dataset.spectrum_length,
        dataset.structure_dim,
        dataset.smiles_vocab_size,
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    detail_rows: list[dict[str, Any]] = []
    best_example: dict[str, Any] | None = None
    similarity_cache: dict[tuple[str, int], dict[str, float]] = {}
    with torch.no_grad():
        for formula, members in groups.items():
            if len(members) < minimum_candidates:
                continue
            for true_row in members:
                query_rng = np.random.default_rng(sampling_seed + int(true_row))
                candidates = capped_candidates(
                    members, true_row, maximum_candidates, query_rng
                )
                source = (
                    dataset.source[true_row]
                    .unsqueeze(0)
                    .repeat(len(candidates), 1)
                    .to(device)
                )
                structure = dataset.structure[candidates].to(device)
                batch: dict[str, torch.Tensor] = {
                    "source": source,
                    "structure": structure,
                }
                if dataset.smiles_tokens is not None:
                    batch["smiles_tokens"] = dataset.smiles_tokens[candidates]
                    batch["smiles_mask"] = dataset.smiles_mask[candidates]
                prediction = (
                    _forward_model(model, batch, source, structure, device).cpu().numpy()
                )
                target = dataset.target[true_row].numpy()
                scores = np.sqrt(
                    np.mean((prediction - target[None, :]) ** 2, axis=1)
                )
                true_candidate = candidates.index(true_row)
                rank_metrics = tie_aware_rank_metrics(
                    scores, true_candidate, top_k=5
                )
                similarity = similarity_cache.setdefault(
                    (formula, int(true_row)),
                    candidate_similarity_summary(
                        canonical_by_row, candidates, true_row
                    ),
                )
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
                rank = float(rank_metrics["average_rank"])
                example_score = (len(candidates) + 1.0) / 2.0 - rank
                if (
                    row["model"] == "smiles_cross_st"
                    and int(row["seed"]) == 42
                    and len(candidates) >= 5
                    and (
                        best_example is None
                        or example_score
                        > float(np.asarray(best_example["selection_score"]).item())
                    )
                ):
                    best_example = {
                        "selection_criterion": (
                            "largest improvement over the analytical tie rank"
                        ),
                        "selection_score": np.asarray(example_score),
                        "true_sample_row": np.asarray(true_row),
                        "candidate_rows": np.asarray(candidates, dtype=np.int64),
                        "formula": formula,
                        "candidate_smiles": raw_smiles[candidates],
                        "scores": scores.astype(np.float32),
                        "true_candidate": np.asarray(true_candidate),
                        "source": dataset.source[true_row].numpy().astype(np.float32),
                        "target": target.astype(np.float32),
                        "predictions": prediction.astype(np.float32),
                        "frequency": frequency,
                    }
    detail = pd.DataFrame(detail_rows)
    if detail.empty:
        raise RuntimeError(
            f"No candidate groups evaluated for {row['model']}/{row['direction']}/"
            f"seed {row['seed']}."
        )
    return detail, best_example


def analyze_candidate_ranking_collect(config: dict[str, Any]) -> list[Path]:
    expected_rows = candidate_campaign_rows(config)
    final_rows = matched_final_rows(config)
    analysis_dir, tables_dir = analysis_dirs(config, "candidate_ranking")
    shard_dir = analysis_dir / "shards"
    frames = []
    for task_id, expected in enumerate(expected_rows):
        matches = sorted(shard_dir.glob(f"task_{task_id:03d}_*.csv.gz"))
        metadata_matches = sorted(shard_dir.glob(f"task_{task_id:03d}_*.json"))
        if len(matches) != 1 or len(metadata_matches) != 1:
            raise RuntimeError(
                f"Expected one complete candidate shard for task {task_id}; "
                f"found {len(matches)} tables and {len(metadata_matches)} metadata files."
            )
        metadata = json.loads(metadata_matches[0].read_text(encoding="utf-8"))
        expected_key = (
            str(expected["model"]),
            str(expected["direction"]),
            int(expected["seed"]),
        )
        observed_key = (
            str(metadata["model"]),
            str(metadata["direction"]),
            int(metadata["seed"]),
        )
        if not metadata.get("complete") or observed_key != expected_key:
            raise RuntimeError(
                f"Candidate shard {task_id} does not match its manifest row: "
                f"expected {expected_key}, observed {observed_key}."
            )
        frame = pd.read_csv(matches[0])
        if len(frame) != int(metadata["detail_rows"]):
            raise RuntimeError(f"Candidate shard {task_id} row count is inconsistent.")
        frames.append(frame)
    detail = pd.concat(frames, ignore_index=True)
    detail = add_source_only_tie(detail, config)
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
        for metric in (
            "fractional_top1",
            "reciprocal_rank",
            "normalized_rank",
            "top5",
        ):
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
                    "resampling_unit": (
                        "training seed and exact molecular-formula candidate group"
                    ),
                    **result,
                }
            )
    interval_table = pd.DataFrame(interval_rows)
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
    for example_path in sorted(shard_dir.glob("example_task_*.npz")):
        payload = dict(np.load(example_path, allow_pickle=True))
        direction = "ir_to_raman" if "ir_to_raman" in example_path.name else "raman_to_ir"
        labels, comparison = comparison_predictions(
            [row for row in final_rows if int(row["seed"]) == 42],
            direction,
            payload,
        )
        payload["comparison_models"] = np.asarray(labels, dtype=object)
        payload["comparison_predictions"] = comparison.astype(np.float32)
        destination = analysis_dir / f"candidate_example_{direction}.npz"
        np.savez_compressed(destination, **payload)
        outputs.append(destination)
    if len([path for path in outputs if "candidate_example_" in path.name]) != 2:
        raise RuntimeError("Expected one candidate example for each direction.")
    return outputs


def add_source_only_tie(
    detail: pd.DataFrame, config: dict[str, Any]
) -> pd.DataFrame:
    top5_minimum_candidates = int(
        config["candidate_ranking"].get("top5_minimum_candidates", 5)
    )
    template = detail[
        (detail.model == "formula_cross_st") & (detail.seed == 42)
    ]
    tie_rows = []
    for _, row in template.iterrows():
        n_candidates = int(row.n_candidates)
        metrics = tie_aware_rank_metrics(
            np.zeros(n_candidates, dtype=float), true_index=0, top_k=5
        )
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
                n_candidates,
                metrics,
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
    return pd.concat([detail, pd.DataFrame(tie_rows)], ignore_index=True)
