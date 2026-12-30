from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from spectra_translator.analysis.common import analysis_dirs, matched_final_rows
from spectra_translator.config import load_config
from spectra_translator.metrics import all_metrics, full_spectrum_metrics_per_sample
from spectra_translator.training import predict_split_timed


SOURCE_ZERO_MODELS = (
    "st",
    "formula_cross_st",
    "fp_st",
    "smiles_st",
    "smiles_cross_st",
    "selfies_st",
    "selfies_cross_st",
)
PATHWAY_MODELS = (
    "peak_mask_st",
    "fp_only",
    "smiles_only",
    "st",
    "formula_cross_st",
    "fp_st",
    "smiles_cross_st",
    "selfies_cross_st",
)


def analyze_inference_ablations(config: dict[str, Any]) -> list[Path]:
    """Evaluate trained conditioned models after replacing the source spectrum by zero."""

    final_rows = matched_final_rows(config)
    rows = [row for row in final_rows if row["model"] in SOURCE_ZERO_MODELS]
    analysis_dir, tables_dir = analysis_dirs(config, "inference_ablations")
    aggregate_rows: list[dict[str, Any]] = []
    per_sample: dict[str, np.ndarray] = {}
    for row in rows:
        run_config = copy.deepcopy(load_config(row["config_path"]))
        run_config["data"]["source_transform"] = {"enabled": True, "type": "zero"}
        checkpoint = Path(row["output_dir"]) / "best.pt"
        if not checkpoint.exists():
            raise FileNotFoundError(f"Missing checkpoint for source-zero inference: {checkpoint}")
        pred, target, source, seconds = predict_split_timed(run_config, checkpoint, "test")
        with np.load(Path(run_config["data"]["processed_dir"]) / "dataset.npz", allow_pickle=False) as data:
            frequency = np.asarray(data["frequency"], dtype=float)
        metrics = all_metrics(pred, target, frequency, top_k=5, tolerance_cm1=20.0)
        aggregate_rows.append(
            {
                "model": row["model"],
                "direction": row["direction"],
                "seed": int(row["seed"]),
                "ablation": "source_zero_inference",
                "trained_with_zero_source": False,
                "inference_seconds": float(seconds),
                **metrics,
            }
        )
        key = f"{row['model']}__{row['direction']}__seed_{row['seed']}"
        sample = full_spectrum_metrics_per_sample(pred, target)
        per_sample[f"{key}__rmse"] = sample["rmse"].astype(np.float32)
        per_sample[f"{key}__mae"] = sample["mae"].astype(np.float32)
        if not np.allclose(source, 0.0):
            raise RuntimeError(f"Source-zero ablation did not produce zero source for {key}")

    table = pd.DataFrame(aggregate_rows)
    detail_path = analysis_dir / "source_zero_seed_metrics.csv"
    compact_path = tables_dir / "source_zero_inference.csv"
    arrays_path = analysis_dir / "source_zero_per_sample.npz"
    table.to_csv(detail_path, index=False)
    table.groupby(["model", "direction", "ablation"], as_index=False).agg(
        rmse_mean=("rmse", "mean"),
        rmse_sd=("rmse", "std"),
        mae_mean=("mae", "mean"),
        mae_sd=("mae", "std"),
        cosine_mean=("cosine_similarity", "mean"),
    ).to_csv(compact_path, index=False)
    pathway_rows: list[dict[str, Any]] = []
    for row in final_rows:
        if row["model"] not in PATHWAY_MODELS:
            continue
        metrics_path = Path(row["output_dir"]) / "eval_test" / "metrics.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        pathway_rows.append(
            {
                "model": row["model"],
                "direction": row["direction"],
                "seed": int(row["seed"]),
                "input_pathway": _input_pathway(row["model"]),
                "evaluation": "normal_test_input",
                **metrics,
            }
        )
    for row in aggregate_rows:
        pathway_rows.append(
            {
                **row,
                "input_pathway": "source_zero_inference",
                "evaluation": "source_zero_inference",
            }
        )
    pathway = pd.DataFrame(pathway_rows)
    pathway_path = tables_dir / "source_structure_pathway_decomposition.csv"
    pathway.groupby(["model", "direction", "input_pathway", "evaluation"], as_index=False).agg(
        rmse_mean=("rmse", "mean"),
        rmse_sd=("rmse", "std"),
        mae_mean=("mae", "mean"),
        cosine_mean=("cosine_similarity", "mean"),
        distinct_peak_f1_mean=("distinct_peak_f1", "mean"),
    ).to_csv(pathway_path, index=False)
    np.savez_compressed(arrays_path, **per_sample)
    metadata_path = analysis_dir / "source_zero_metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "interpretation": "Inference ablation of checkpoints trained with their normal source input",
                "trained_structure_only_control": False,
                "models": list(SOURCE_ZERO_MODELS),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return [detail_path, compact_path, pathway_path, arrays_path, metadata_path]


def _input_pathway(model: str) -> str:
    if model in {"fp_only", "smiles_only"}:
        return "structure_only"
    if model == "peak_mask_st":
        return "source_peak_positions_only"
    if model == "st":
        return "full_source_only"
    return "full_source_plus_structure"
