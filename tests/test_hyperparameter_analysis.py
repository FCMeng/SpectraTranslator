from pathlib import Path

import pandas as pd
import yaml

from spectra_translator.analysis.hyperparameters import analyze_hyperparameter_search


def _write_config(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(
            {
                "data": {"structure_path": "", "smiles_tokenizer": {}},
                "model": {
                    "patch_size": 32,
                    "hidden_dim": 512,
                    "num_layers": 8,
                    "num_heads": 8,
                    "ff_dim": 1024,
                    "dropout": 0.1,
                },
                "train": {"lr": 1.0e-4, "weight_decay": 1.0e-5},
            }
        ),
        encoding="utf-8",
    )


def test_hyperparameter_analysis_uses_only_collected_complete_trials(tmp_path: Path):
    tuning = tmp_path / "tuning"
    tuning.mkdir()
    config_path = tmp_path / "configs" / "trial.yaml"
    _write_config(config_path)
    records = pd.DataFrame(
        [
            {
                "state": "complete",
                "model": "st",
                "direction": "ir_to_raman",
                "trial": 0,
                "rmse": 0.1,
                "config_path": str(config_path),
            },
            {
                "state": "invalid",
                "model": "st",
                "direction": "ir_to_raman",
                "trial": 1,
                "rmse": None,
                "config_path": str(config_path),
            },
        ]
    )
    for stage in ("matched_tuning", "optimized_tuning"):
        records.to_csv(tuning / f"{stage}_results.csv", index=False)

    outputs = analyze_hyperparameter_search({"output_root": str(tmp_path)})
    assert outputs
    table = pd.read_csv(tmp_path / "analyses/hyperparameter_search/matched_tuning.csv")
    assert table.trial.tolist() == [0]
    audit = pd.read_csv(tmp_path / "analyses/hyperparameter_search/trial_completion_audit.csv")
    assert audit.complete_trials.tolist() == [1, 1]
    assert audit.invalid_trials.tolist() == [1, 1]
