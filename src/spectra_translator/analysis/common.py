from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from spectra_translator.campaign import read_manifest
from spectra_translator.config import load_config
from spectra_translator.metrics import distinct_peak_metrics_per_sample, full_spectrum_metrics_per_sample
from spectra_translator.utils import ensure_dir


def campaign_from_analysis(config: dict[str, Any]) -> dict[str, Any]:
    return load_config(config.get("campaign_config", "configs/campaign.yaml"))


def manifest_path(config: dict[str, Any], stage: str) -> Path:
    campaign = campaign_from_analysis(config)
    return Path(campaign["campaign"].get("manifest_root", "data/manifests")) / f"{stage}.jsonl"


def run_rows(config: dict[str, Any], stage: str) -> list[dict[str, Any]]:
    path = manifest_path(config, stage)
    if not path.exists():
        raise FileNotFoundError(f"Missing stage manifest: {path}")
    return read_manifest(path)


def matched_final_rows(config: dict[str, Any], *, prefer_stable_fp_only: bool = True) -> list[dict[str, Any]]:
    """Load matched-final rows, replacing FP-only with its stable confirmation when available."""
    rows = run_rows(config, "matched_final")
    if not prefer_stable_fp_only:
        return rows
    stability_manifest = manifest_path(config, "fp_only_stability")
    if not stability_manifest.exists():
        return rows
    stable_rows = read_manifest(stability_manifest)
    stable_by_key = {
        (str(row["direction"]), int(row["seed"])): row
        for row in stable_rows
        if row.get("model") == "fp_only"
    }
    original_keys = {
        (str(row["direction"]), int(row["seed"]))
        for row in rows
        if row.get("model") == "fp_only"
    }
    if set(stable_by_key) != original_keys:
        raise RuntimeError(
            "Stable FP-only coverage does not match matched-final FP-only coverage: "
            f"expected={sorted(original_keys)}, observed={sorted(stable_by_key)}"
        )
    return [
        stable_by_key[(str(row["direction"]), int(row["seed"]))]
        if row.get("model") == "fp_only"
        else row
        for row in rows
    ]


def prediction_artifacts(row: dict[str, Any], split: str = "test") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    root = Path(row["output_dir"]) / f"eval_{split}"
    paths = [root / name for name in ("pred.npy", "target.npy", "source.npy")]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing prediction artifacts for {row['job_id']}: {missing}")
    return tuple(np.load(path) for path in paths)  # type: ignore[return-value]


def per_sample_frame(
    row: dict[str, Any], split: str = "test", *, include_peak_metrics: bool = False
) -> pd.DataFrame:
    pred, target, _ = prediction_artifacts(row, split)
    metrics = full_spectrum_metrics_per_sample(pred, target)
    if include_peak_metrics:
        run_config = load_config(row["config_path"])
        dataset_path = Path(run_config["data"]["processed_dir"]) / "dataset.npz"
        with np.load(dataset_path, allow_pickle=False) as data:
            frequency = np.asarray(data["frequency"], dtype=float)
        metrics.update(distinct_peak_metrics_per_sample(pred, target, frequency))
    return pd.DataFrame(
        {
            "model": row["model"],
            "direction": row["direction"],
            "seed": int(row["seed"]),
            "sample_row": np.arange(len(pred), dtype=int),
            **metrics,
        }
    )


def analysis_dirs(config: dict[str, Any], name: str) -> tuple[Path, Path]:
    root = Path(config.get("output_root", "outputs"))
    analysis = ensure_dir(root / "analyses" / name)
    tables = ensure_dir(root / "publication_assets" / "supplementary_data")
    return analysis, tables


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
