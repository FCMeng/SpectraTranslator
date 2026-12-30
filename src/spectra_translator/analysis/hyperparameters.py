from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from spectra_translator.analysis.common import analysis_dirs
from spectra_translator.config import load_config


def analyze_hyperparameter_search(config: dict[str, Any]) -> list[Path]:
    analysis_dir, tables_dir = analysis_dirs(config, "hyperparameter_search")
    outputs = []
    all_best = []
    audit_rows = []
    output_root = Path(config.get("output_root", "outputs"))
    for stage in ("matched_tuning", "optimized_tuning"):
        collected_path = output_root / "tuning" / f"{stage}_results.csv"
        if not collected_path.exists():
            raise FileNotFoundError(
                f"Missing collected tuning results: {collected_path}. "
                f"Run spectra-campaign collect --stage {stage} first."
            )
        collected = pd.read_csv(collected_path)
        if "state" not in collected:
            raise ValueError(f"Collected tuning results do not contain a state column: {collected_path}")
        counts = collected["state"].fillna("unknown").value_counts().to_dict()
        audit_rows.append(
            {
                "stage": stage,
                "attempted_trials": int(len(collected)),
                "complete_trials": int(counts.get("complete", 0)),
                "invalid_trials": int(counts.get("invalid", 0)),
                "failed_trials": int(counts.get("failed", 0)),
                "other_trials": int(
                    len(collected)
                    - counts.get("complete", 0)
                    - counts.get("invalid", 0)
                    - counts.get("failed", 0)
                ),
            }
        )
        rows = []
        for _, row in collected[collected.state == "complete"].iterrows():
            run_config = load_config(row["config_path"])
            model = run_config["model"]
            tokenizer = run_config["data"].get("smiles_tokenizer", {})
            structure_path = str(run_config["data"].get("structure_path", ""))
            rows.append(
                {
                    "stage": stage,
                    "model": row["model"],
                    "direction": row["direction"],
                    "trial": row["trial"],
                    "validation_rmse": row["rmse"],
                    "learning_rate": run_config["train"]["lr"],
                    "weight_decay": run_config["train"]["weight_decay"],
                    "patch_size": model.get("patch_size"),
                    "hidden_dim": model.get("hidden_dim"),
                    "num_layers": model.get("num_layers"),
                    "num_heads": model.get("num_heads"),
                    "ff_dim": model.get("ff_dim"),
                    "dropout": model.get("dropout"),
                    "sequence_representation": tokenizer.get("sequence_representation"),
                    "sequence_max_length": tokenizer.get("max_length"),
                    "sequence_layers": model.get("smiles_layers", model.get("composition_layers")),
                    "fingerprint_radius": parse_feature_setting(structure_path, "r"),
                    "fingerprint_bits": parse_feature_setting(structure_path, "b"),
                    "config_path": row["config_path"],
                }
            )
        table = pd.DataFrame(rows)
        path = analysis_dir / f"{stage}.csv"
        publication = tables_dir / f"{stage}.csv"
        table.to_csv(path, index=False)
        table.to_csv(publication, index=False)
        outputs.extend([path, publication])
        if table.empty:
            raise RuntimeError(f"No complete trials were available for {stage}.")
        best = table.loc[table.groupby(["model", "direction"]).validation_rmse.idxmin()].copy()
        all_best.append(best)
    best_table = pd.concat(all_best, ignore_index=True)
    best_path = analysis_dir / "selected_hyperparameters.csv"
    best_publication = tables_dir / "selected_hyperparameters.csv"
    best_table.to_csv(best_path, index=False)
    best_table.to_csv(best_publication, index=False)
    outputs.extend([best_path, best_publication])
    audit = pd.DataFrame(audit_rows)
    audit_path = analysis_dir / "trial_completion_audit.csv"
    audit_publication = tables_dir / "hyperparameter_trial_completion.csv"
    audit.to_csv(audit_path, index=False)
    audit.to_csv(audit_publication, index=False)
    outputs.extend([audit_path, audit_publication])
    return outputs


def parse_feature_setting(path: str, prefix: str) -> int | None:
    if "fingerprints" not in path:
        return None
    stem = Path(path).stem
    for part in stem.split("_"):
        if part.startswith(prefix) and part[len(prefix) :].isdigit():
            return int(part[len(prefix) :])
    return None
