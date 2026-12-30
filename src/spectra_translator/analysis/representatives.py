from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from spectra_translator.analysis.common import analysis_dirs, run_rows
from spectra_translator.config import load_config
from spectra_translator.data.features import require_rdkit


def select_best_family(seed_metrics: pd.DataFrame) -> pd.DataFrame:
    """Select the lowest five-seed mean test RMSE independently by direction."""
    required = {"model", "direction", "seed", "rmse"}
    missing = required - set(seed_metrics.columns)
    if missing:
        raise ValueError(f"Optimized seed metrics are missing columns: {sorted(missing)}")
    summary = (
        seed_metrics.groupby(["direction", "model"], as_index=False)
        .agg(rmse_mean=("rmse", "mean"), rmse_sd=("rmse", "std"), n_seeds=("seed", "nunique"))
        .sort_values(["direction", "rmse_mean", "model"])
    )
    return summary.groupby("direction", as_index=False).first()


def select_representative_seed(seed_metrics: pd.DataFrame) -> int:
    """Choose the seed whose global RMSE is closest to the model-family mean."""
    mean_rmse = float(seed_metrics.rmse.mean())
    ordered = seed_metrics.assign(distance=(seed_metrics.rmse - mean_rmse).abs()).sort_values(
        ["distance", "seed"]
    )
    return int(ordered.iloc[0].seed)


def select_representative_sample(per_sample_rmse: np.ndarray) -> tuple[int, float]:
    """Choose the molecule nearest the median error across seed-averaged predictions."""
    values = np.asarray(per_sample_rmse, dtype=float)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Representative selection requires a finite one-dimensional error array.")
    median = float(np.median(values))
    return int(np.argmin(np.abs(values - median))), median


def _metrics_for_rows(rows: list[dict[str, Any]]) -> pd.DataFrame:
    records = []
    for row in rows:
        path = Path(row["output_dir"]) / "eval_test" / "metrics.json"
        if not path.exists():
            raise FileNotFoundError(f"Missing optimized test metrics: {path}")
        metrics = json.loads(path.read_text(encoding="utf-8"))
        records.append(
            {
                "model": str(row["model"]),
                "direction": str(row["direction"]),
                "seed": int(row["seed"]),
                "rmse": float(metrics["rmse"]),
            }
        )
    return pd.DataFrame(records)


def _prediction_paths(row: dict[str, Any]) -> tuple[Path, Path, Path]:
    root = Path(row["output_dir"]) / "eval_test"
    paths = tuple(root / name for name in ("pred.npy", "target.npy", "source.npy"))
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Direction-specific representative spectra require stored optimized-test predictions. "
            f"Missing for {row['job_id']}: {missing}"
        )
    return paths  # type: ignore[return-value]


def _per_sample_rmse(pred_path: Path, target_path: Path, chunk_size: int = 2048) -> np.ndarray:
    pred = np.load(pred_path, mmap_mode="r")
    target = np.load(target_path, mmap_mode="r")
    if pred.shape != target.shape or pred.ndim != 2:
        raise ValueError(f"Prediction/target shape mismatch: {pred.shape} versus {target.shape}")
    output = np.empty(pred.shape[0], dtype=np.float64)
    for start in range(0, pred.shape[0], chunk_size):
        stop = min(start + chunk_size, pred.shape[0])
        residual = np.asarray(pred[start:stop], dtype=np.float64) - np.asarray(
            target[start:stop], dtype=np.float64
        )
        output[start:stop] = np.sqrt(np.mean(np.square(residual), axis=1))
    return output


def analyze_representative_performance(config: dict[str, Any]) -> list[Path]:
    """Export compact, objectively selected optimized-model spectra and error distributions."""
    rows = run_rows(config, "optimized_final")
    seed_metrics = _metrics_for_rows(rows)
    winners = select_best_family(seed_metrics)
    analysis_dir, tables_dir = analysis_dirs(config, "representative_performance")

    spectra_records: list[dict[str, Any]] = []
    error_frames: list[pd.DataFrame] = []
    spectra_payload: dict[str, np.ndarray] = {}
    Chem, _, _, _, _, rdMolDescriptors = require_rdkit()

    for winner in winners.itertuples(index=False):
        direction = str(winner.direction)
        model = str(winner.model)
        selected_rows = [
            row for row in rows if row["direction"] == direction and row["model"] == model
        ]
        selected_metrics = seed_metrics[
            (seed_metrics.direction == direction) & (seed_metrics.model == model)
        ]
        expected_seeds = sorted(int(value) for value in selected_metrics.seed)
        if len(expected_seeds) != int(winner.n_seeds):
            raise RuntimeError(f"Seed coverage mismatch for {model}/{direction}.")

        seed_errors = []
        rows_by_seed = {int(row["seed"]): row for row in selected_rows}
        for seed in expected_seeds:
            pred_path, target_path, _ = _prediction_paths(rows_by_seed[seed])
            seed_errors.append(_per_sample_rmse(pred_path, target_path))
        lengths = {len(values) for values in seed_errors}
        if len(lengths) != 1:
            raise RuntimeError(f"Per-sample prediction lengths differ for {model}/{direction}.")
        mean_errors = np.mean(np.stack(seed_errors, axis=0), axis=0)
        sample_row, median_rmse = select_representative_sample(mean_errors)
        representative_seed = select_representative_seed(selected_metrics)
        representative_row = rows_by_seed[representative_seed]
        pred_path, target_path, source_path = _prediction_paths(representative_row)

        run_config = load_config(representative_row["config_path"])
        dataset_path = Path(run_config["data"]["processed_dir"]) / "dataset.npz"
        with np.load(dataset_path, allow_pickle=True) as dataset:
            frequency = np.asarray(dataset["frequency"], dtype=np.float32)
            test_indices = np.asarray(dataset["test_idx"], dtype=int)
            dataset_index = int(test_indices[sample_row])
            smiles = str(dataset["smiles"][dataset_index])
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            raise ValueError(f"Could not parse representative SMILES: {smiles}")
        formula = str(rdMolDescriptors.CalcMolFormula(molecule))

        key = direction
        spectra_payload[f"{key}_frequency"] = frequency
        spectra_payload[f"{key}_source"] = np.asarray(
            np.load(source_path, mmap_mode="r")[sample_row], dtype=np.float32
        )
        spectra_payload[f"{key}_target"] = np.asarray(
            np.load(target_path, mmap_mode="r")[sample_row], dtype=np.float32
        )
        spectra_payload[f"{key}_prediction"] = np.asarray(
            np.load(pred_path, mmap_mode="r")[sample_row], dtype=np.float32
        )
        spectra_payload[f"{key}_model"] = np.asarray(model)
        spectra_payload[f"{key}_seed"] = np.asarray(representative_seed)
        spectra_payload[f"{key}_sample_row"] = np.asarray(sample_row)
        spectra_payload[f"{key}_smiles"] = np.asarray(smiles)
        spectra_payload[f"{key}_formula"] = np.asarray(formula)

        spectra_records.append(
            {
                "direction": direction,
                "model": model,
                "family_rmse_mean": float(winner.rmse_mean),
                "family_rmse_sd": float(winner.rmse_sd),
                "n_seeds": int(winner.n_seeds),
                "representative_seed": representative_seed,
                "sample_row": sample_row,
                "dataset_index": dataset_index,
                "selection_rule": "nearest_to_median_five_seed_mean_per_molecule_rmse",
                "median_five_seed_mean_rmse": median_rmse,
                "selected_five_seed_mean_rmse": float(mean_errors[sample_row]),
                "selected_seed_rmse": float(seed_errors[expected_seeds.index(representative_seed)][sample_row]),
                "formula": formula,
                "smiles": smiles,
            }
        )
        error_frames.append(
            pd.DataFrame(
                {
                    "direction": direction,
                    "model": model,
                    "sample_row": np.arange(len(mean_errors), dtype=int),
                    "dataset_index": test_indices,
                    "five_seed_mean_rmse": mean_errors,
                }
            )
        )

    selection = pd.DataFrame(spectra_records)
    distributions = pd.concat(error_frames, ignore_index=True)
    spectra_path = analysis_dir / "representative_spectra.npz"
    selection_path = analysis_dir / "representative_selection.csv"
    distributions_path = analysis_dir / "per_molecule_error_distributions.csv.gz"
    publication_selection = tables_dir / "directional_representative_selection.csv"
    publication_distributions = tables_dir / "directional_per_molecule_error_distributions.csv.gz"
    np.savez_compressed(spectra_path, **spectra_payload)
    selection.to_csv(selection_path, index=False)
    selection.to_csv(publication_selection, index=False)
    distributions.to_csv(distributions_path, index=False, compression="gzip")
    distributions.to_csv(publication_distributions, index=False, compression="gzip")
    return [
        spectra_path,
        selection_path,
        distributions_path,
        publication_selection,
        publication_distributions,
    ]
