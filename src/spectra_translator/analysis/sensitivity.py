from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from spectra_translator.analysis.common import analysis_dirs, matched_final_rows, run_rows
from spectra_translator.config import load_config


def analyze_fingerprint_sensitivity(config: dict[str, Any]) -> list[Path]:
    rows = run_rows(config, "fingerprint_sensitivity")
    output = []
    for row in rows:
        run_config = load_config(row["config_path"])
        structure_path = Path(run_config["data"]["structure_path"]).stem
        radius = int(structure_path.split("_")[0].removeprefix("r"))
        bits = int(structure_path.split("_")[1].removeprefix("b"))
        metrics_path = Path(row["output_dir"]) / "eval_test" / "metrics.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        output.append(
            {
                "direction": row["direction"],
                "seed": row["seed"],
                "radius": radius,
                "n_bits": bits,
                **metrics,
            }
        )
    table = pd.DataFrame(output)
    summary = table.groupby(["direction", "radius", "n_bits"], as_index=False).agg(
        rmse_mean=("rmse", "mean"), rmse_sd=("rmse", "std"), mae_mean=("mae", "mean"), mae_sd=("mae", "std")
    )
    analysis_dir, tables_dir = analysis_dirs(config, "fingerprint_sensitivity")
    detail_path = analysis_dir / "seed_metrics.csv"
    summary_path = analysis_dir / "controlled_radius_bits.csv"
    publication_path = tables_dir / "fingerprint_radius_bits.csv"
    table.to_csv(detail_path, index=False)
    summary.to_csv(summary_path, index=False)
    summary.to_csv(publication_path, index=False)
    return [detail_path, summary_path, publication_path]


def analyze_compute_cost(config: dict[str, Any]) -> list[Path]:
    rows = matched_final_rows(config)
    output = []
    for row in rows:
        metadata_path = Path(row["output_dir"]) / "run_metadata.json"
        metrics_path = Path(row["output_dir"]) / "eval_test" / "metrics.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        output.append(
            {
                "model": row["model"],
                "direction": row["direction"],
                "seed": row["seed"],
                "trainable_parameters": metadata["trainable_parameters"],
                "training_seconds": metadata["wall_time_seconds"],
                "peak_gpu_memory_bytes": metadata["peak_gpu_memory_bytes"],
                "samples_per_second": metrics["samples_per_second"],
                "device_name": metadata["device_name"],
                "precision": metadata["precision"],
                "physical_batch_size": metadata["physical_batch_size"],
                "effective_batch_size": metadata["effective_batch_size"],
            }
        )
    table = pd.DataFrame(output)
    analysis_dir, tables_dir = analysis_dirs(config, "compute_cost")
    detail_path = analysis_dir / "seed_compute_cost.csv"
    publication_path = tables_dir / "model_size_and_compute.csv"
    table.to_csv(detail_path, index=False)
    table.groupby(["model", "direction"], as_index=False).agg(
        trainable_parameters=("trainable_parameters", "first"),
        training_seconds_mean=("training_seconds", "mean"),
        training_seconds_sd=("training_seconds", "std"),
        peak_gpu_memory_bytes_max=("peak_gpu_memory_bytes", "max"),
        samples_per_second_mean=("samples_per_second", "mean"),
    ).to_csv(publication_path, index=False)
    return [detail_path, publication_path]


def select_carry_forward_models(config: dict[str, Any]) -> list[Path]:
    campaign = load_config(config.get("campaign_config", "configs/campaign.yaml"))
    root = Path(campaign["campaign"].get("output_root", "outputs"))
    table = pd.read_csv(root / "tuning" / "optimized_best.csv")
    st = table[table.model == "st"].set_index("direction").rmse
    table["relative_validation_rmse"] = table.apply(lambda row: row.rmse / st.loc[row.direction], axis=1)
    score = table.groupby("model", as_index=False).relative_validation_rmse.mean()

    def best(candidates: tuple[str, ...]) -> str:
        available = score[score.model.isin(candidates)].sort_values("relative_validation_rmse")
        if available.empty:
            raise RuntimeError(f"No validation results for carry-forward candidates {candidates}")
        return str(available.iloc[0].model)

    selected = {
        "st": "st",
        "composition": best(("element_presence_st", "element_count_st", "formula_count_st")),
        "fingerprint": "fp_st",
        "pooled_string": best(("smiles_st", "selfies_st")),
        "string_cross": best(("smiles_cross_st", "selfies_cross_st")),
    }
    analysis_dir, tables_dir = analysis_dirs(config, "model_selection")
    destination = root / "analyses" / "carry_forward_models.json"
    destination.write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8")
    rationale = score[score.model.isin(selected.values())].copy()
    rationale["selected_role"] = rationale.model.map({value: key for key, value in selected.items()})
    rationale_path = analysis_dir / "carry_forward_validation_selection.csv"
    publication_path = tables_dir / "carry_forward_validation_selection.csv"
    rationale.to_csv(rationale_path, index=False)
    rationale.to_csv(publication_path, index=False)
    return [destination, rationale_path, publication_path]
