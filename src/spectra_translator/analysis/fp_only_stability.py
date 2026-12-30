from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from spectra_translator.analysis.common import analysis_dirs


NORMAL_TERMINATIONS = {"validation_patience", "maximum_epochs"}
METRICS = (
    "test_rmse",
    "test_mae",
    "test_cosine_similarity",
    "test_distinct_peak_f1",
)


def analyze_fp_only_stability(config: dict[str, Any]) -> list[Path]:
    root = Path(config.get("output_root", "outputs"))
    original_path = root / "final" / "matched_final_results.csv"
    stable_path = root / "analyses" / "fp_only_stability" / "fp_only_stability_results.csv"
    for path in (original_path, stable_path):
        if not path.exists():
            raise FileNotFoundError(f"Missing FP-only stability input: {path}")

    original = pd.read_csv(original_path)
    original = original[original.model == "fp_only"].copy()
    stable = pd.read_csv(stable_path)
    stable = stable[stable.model == "fp_only"].copy()
    _validate_runs(original, stable)

    original_columns = {
        "termination_reason": "original_termination_reason",
        "termination_epoch": "original_termination_epoch",
        **{metric: f"original_{metric.removeprefix('test_')}" for metric in METRICS},
    }
    stable_columns = {
        "termination_reason": "stable_termination_reason",
        "termination_epoch": "stable_termination_epoch",
        **{metric: f"stable_{metric.removeprefix('test_')}" for metric in METRICS},
    }
    original_keep = original[["direction", "seed", "config_path", *original_columns]].rename(
        columns={"config_path": "original_config_path", **original_columns}
    )
    stable_keep = stable[["direction", "seed", "config_path", *stable_columns]].rename(
        columns={"config_path": "stable_config_path", **stable_columns}
    )
    paired = original_keep.merge(stable_keep, on=["direction", "seed"], validate="one_to_one")
    paired["rmse_difference_stable_minus_original"] = paired["stable_rmse"] - paired["original_rmse"]
    paired["rmse_relative_difference_percent"] = (
        100.0 * paired["rmse_difference_stable_minus_original"] / paired["original_rmse"]
    )

    summary = (
        paired.groupby("direction", as_index=False)
        .agg(
            seeds=("seed", "count"),
            original_rmse_mean=("original_rmse", "mean"),
            original_rmse_sd=("original_rmse", "std"),
            stable_rmse_mean=("stable_rmse", "mean"),
            stable_rmse_sd=("stable_rmse", "std"),
            mean_rmse_difference=("rmse_difference_stable_minus_original", "mean"),
            maximum_absolute_rmse_difference=("rmse_difference_stable_minus_original", lambda values: values.abs().max()),
            mean_relative_difference_percent=("rmse_relative_difference_percent", "mean"),
        )
        .sort_values("direction")
    )

    analysis_dir, tables_dir = analysis_dirs(config, "fp_only_stability")
    paired_path = analysis_dir / "paired_run_comparison.csv"
    summary_path = analysis_dir / "stability_summary.csv"
    publication_path = tables_dir / "fp_only_numerical_stability.csv"
    paired.to_csv(paired_path, index=False)
    summary.to_csv(summary_path, index=False)
    paired.to_csv(publication_path, index=False)
    return [paired_path, summary_path, publication_path]


def _validate_runs(original: pd.DataFrame, stable: pd.DataFrame) -> None:
    expected = {(direction, seed) for direction in ("ir_to_raman", "raman_to_ir") for seed in range(42, 47)}
    for label, frame in (("original", original), ("stable", stable)):
        observed = set(zip(frame.direction, frame.seed.astype(int)))
        if observed != expected:
            raise RuntimeError(f"{label.capitalize()} FP-only seed coverage mismatch: {sorted(observed)}")
        if not frame["test_stability_passed"].astype(bool).all():
            raise RuntimeError(f"{label.capitalize()} FP-only results contain an unstable test evaluation.")
    abnormal = stable[~stable.termination_reason.isin(NORMAL_TERMINATIONS)]
    if not abnormal.empty:
        rows = abnormal[["direction", "seed", "termination_reason"]].to_dict("records")
        raise RuntimeError(f"Stabilized FP-only runs did not all terminate normally: {rows}")
