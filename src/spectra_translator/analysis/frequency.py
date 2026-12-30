from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from spectra_translator.analysis.common import analysis_dirs
from spectra_translator.config import load_config
from spectra_translator.metrics import all_metrics, detect_distinct_peaks


def _peak_arrays(spectra: np.ndarray, frequency: np.ndarray, config: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    mask = np.zeros_like(spectra, dtype=np.float32)
    heights = np.zeros_like(spectra, dtype=np.float32)
    for row, spectrum in enumerate(spectra):
        indices = detect_distinct_peaks(
            spectrum,
            frequency,
            height=float(config["height"]),
            prominence=float(config["prominence"]),
            min_separation_cm1=float(config["minimum_separation_cm1"]),
        )
        mask[row, indices] = 1.0
        heights[row, indices] = spectrum[indices]
    return mask, heights


def analyze_frequency_scaffold(config: dict[str, Any]) -> list[Path]:
    campaign = load_config(config.get("campaign_config", "configs/campaign.yaml"))
    dataset_path = Path(campaign["campaign"]["processed_dir"]) / "dataset.npz"
    data = np.load(dataset_path, allow_pickle=True)
    frequency = data["frequency"]
    peak_cfg = config["peak_detection"]
    rows = []
    shuffle_rows = []
    analysis_dir, tables_dir = analysis_dirs(config, "frequency_scaffold")
    for direction in ("ir_to_raman", "raman_to_ir"):
        source_key, target_key = ("ir", "raman") if direction == "ir_to_raman" else ("raman", "ir")
        train_idx, test_idx = data["train_idx"], data["test_idx"]
        train_source, train_target = data[source_key][train_idx], data[target_key][train_idx]
        source, target = data[source_key][test_idx], data[target_key][test_idx]
        test_mask, test_heights = _peak_arrays(source, frequency, peak_cfg)
        conditional_sum = np.zeros(train_target.shape[1], dtype=np.float64)
        conditional_count = np.zeros(train_target.shape[1], dtype=np.float64)
        for start in range(0, len(train_source), 4096):
            stop = min(start + 4096, len(train_source))
            train_mask, _ = _peak_arrays(train_source[start:stop], frequency, peak_cfg)
            conditional_sum += (train_target[start:stop] * train_mask).sum(axis=0)
            conditional_count += train_mask.sum(axis=0)
        conditional_intensity = conditional_sum / np.maximum(conditional_count, 1.0)
        rng = np.random.default_rng(42)
        shuffle_metrics = []
        for permutation in range(10):
            realization = np.zeros_like(test_heights)
            for row in range(len(test_heights)):
                active = np.flatnonzero(test_mask[row])
                realization[row, active] = rng.permutation(test_heights[row, active])
            metrics = all_metrics(realization, target, frequency, top_k=5, tolerance_cm1=20.0)
            shuffle_metrics.append(metrics)
            shuffle_rows.append({"direction": direction, "permutation": permutation, **metrics})
        baselines = {
            "copy_source": source,
            "unit_peak_positions": test_mask,
            "frequency_conditioned_peak_intensity": test_mask * conditional_intensity[None, :],
            "train_mean_target": np.broadcast_to(train_target.mean(axis=0), target.shape),
        }
        for name, prediction in baselines.items():
            rows.append(
                {
                    "direction": direction,
                    "baseline": name,
                    **all_metrics(prediction, target, frequency, top_k=5, tolerance_cm1=20.0),
                }
            )
        rows.append(
            {
                "direction": direction,
                "baseline": "shuffled_peak_heights",
                **{
                    key: float(np.mean([metrics[key] for metrics in shuffle_metrics]))
                    for key in shuffle_metrics[0]
                },
            }
        )
    table = pd.DataFrame(rows)
    primary = analysis_dir / "frequency_scaffold_baselines.csv"
    publication = tables_dir / "frequency_scaffold_decomposition.csv"
    shuffle_path = analysis_dir / "shuffled_peak_height_replicates.csv"
    table.to_csv(primary, index=False)
    table.to_csv(publication, index=False)
    pd.DataFrame(shuffle_rows).to_csv(shuffle_path, index=False)
    return [primary, publication, shuffle_path]
