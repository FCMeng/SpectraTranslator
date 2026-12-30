import json
import importlib.util
from pathlib import Path

import pytest
import yaml

from spectra_translator.campaign import (
    MATCHED_MODELS,
    TARGETED_SPLITS,
    _audit_stage_design,
    _has_normal_termination,
    _primary_metric_split,
    generate_stage,
    lower_learning_rate,
    resubmit_stage,
    run_config,
)
from spectra_translator.config import load_config
from spectra_translator.provenance import canonical_hash

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def campaign_config(tmp_path: Path) -> Path:
    payload = yaml.safe_load((REPOSITORY_ROOT / "configs/campaign.yaml").read_text())
    payload["campaign"].update(
        {
            "output_root": str(tmp_path / "outputs"),
            "config_root": str(tmp_path / "configs"),
            "manifest_root": str(tmp_path / "manifests"),
            "slurm_root": str(tmp_path / "slurm"),
            "processed_dir": str(tmp_path / "processed"),
        }
    )
    path = tmp_path / "campaign.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False))
    return path


def test_generated_slurm_has_one_task_per_node_and_exact_array(tmp_path):
    config = campaign_config(tmp_path)
    manifest, slurm, count = generate_stage("preflight", config)
    text = slurm.read_text()
    assert "#SBATCH --ntasks-per-node=1" in text
    assert "#SBATCH --nodes=1" in text
    assert "#SBATCH --cpus-per-task=1" in text
    assert "#SBATCH --gpus-per-node=a100:1" in text
    assert "module load anaconda3" in text
    assert "source activate spectratrans" in text
    assert "#SBATCH --gres=" not in text
    assert f"#SBATCH --array=0-{count - 1}%" in text
    assert len(manifest.read_text().splitlines()) == count
    parts = json.loads((slurm.parent / "preflight_parts.json").read_text())
    assert sum(part["count"] for part in parts["parts"]) == count


def test_matched_model_configs_are_softplus_and_neutral(tmp_path):
    campaign = yaml.safe_load((REPOSITORY_ROOT / "configs/campaign.yaml").read_text())
    backbone = campaign["matched_backbone"]
    for model in MATCHED_MODELS:
        if model == "capacity_st" and importlib.util.find_spec("torch") is None:
            continue
        config = run_config(campaign, model, "ir_to_raman", 42, backbone=backbone)
        assert config["model"]["output_activation"] == "softplus"
        assert "qme14s_all" not in json.dumps(config).lower()


def test_generalization_design_has_one_scaffold_and_24_targeted_holdouts():
    assert TARGETED_SPLITS[0] == "bemis_murcko_scaffold"
    assert len(TARGETED_SPLITS) == 25


def test_metric_collection_uses_validation_for_selection_and_test_for_final_results():
    assert _primary_metric_split("matched_tuning", ("val",)) == "val"
    assert _primary_metric_split("optimized_tuning", ("val", "test")) == "val"
    assert _primary_metric_split("matched_final", ("val", "test")) == "test"
    assert _primary_metric_split("optimized_final", ("val", "test")) == "test"
    assert _primary_metric_split("fingerprint_sensitivity", ("val", "test")) == "test"
    assert _primary_metric_split("fp_only_stability", ("val", "test")) == "test"
    assert _primary_metric_split("generalization", ("val", "test")) == "test"


def test_fp_only_stability_uses_lower_learning_rate_and_fp32(tmp_path):
    config = campaign_config(tmp_path)
    campaign = load_config(config)
    tuning_dir = Path(campaign["campaign"]["output_root"]) / "tuning"
    tuning_dir.mkdir(parents=True)
    rows = []
    for direction, learning_rate in (("ir_to_raman", 1e-4), ("raman_to_ir", 3e-5)):
        selected = run_config(
            campaign,
            "fp_only",
            direction,
            42,
            backbone=campaign["matched_backbone"],
            learning_rate=learning_rate,
            precision="bf16",
        )
        selected_path = tmp_path / f"selected_{direction}.yaml"
        selected_path.write_text(yaml.safe_dump(selected, sort_keys=False))
        rows.append({"model": "fp_only", "direction": direction, "config_path": str(selected_path)})
    import pandas as pd

    pd.DataFrame(rows).to_csv(tuning_dir / "matched_best.csv", index=False)
    manifest, slurm, count = generate_stage("fp_only_stability", config)
    assert count == 10
    generated = [json.loads(line) for line in manifest.read_text().splitlines()]
    assert {row["seed"] for row in generated} == {42, 43, 44, 45, 46}
    for row in generated:
        generated_config = load_config(row["config_path"])
        assert generated_config["train"]["precision"] == "fp32"
        expected_lr = 5e-5 if row["direction"] == "ir_to_raman" else 1.5e-5
        assert generated_config["train"]["lr"] == pytest.approx(expected_lr)
        assert generated_config["metadata"]["stability_confirmation"] == "fp_only_lower_lr_fp32"
    assert "#SBATCH --ntasks-per-node=1" in slurm.read_text()


def test_lower_learning_rate_uses_grid_then_halves_minimum():
    assert lower_learning_rate(2e-4) == pytest.approx(1e-4)
    assert lower_learning_rate(1e-4) == pytest.approx(5e-5)
    assert lower_learning_rate(5e-5) == pytest.approx(3e-5)
    assert lower_learning_rate(3e-5) == pytest.approx(1.5e-5)


def test_normal_termination_check_rejects_numerical_guard(tmp_path):
    output_dir = tmp_path / "run"
    output_dir.mkdir()
    metadata_path = output_dir / "run_metadata.json"
    metadata_path.write_text(json.dumps({"termination": {"reason": "validation_patience"}}))
    assert _has_normal_termination({"output_dir": str(output_dir)})
    metadata_path.write_text(json.dumps({"termination": {"reason": "numerical_early_stop"}}))
    assert not _has_normal_termination({"output_dir": str(output_dir)})


def test_formula_and_string_cross_controls_share_token_architecture():
    campaign = yaml.safe_load((REPOSITORY_ROOT / "configs/campaign.yaml").read_text())
    backbone = campaign["matched_backbone"]
    configs = {
        model: run_config(campaign, model, "ir_to_raman", 42, backbone=backbone)
        for model in ("null_cross_st", "formula_cross_st", "smiles_cross_st", "selfies_cross_st")
    }
    assert {cfg["model"]["type"] for cfg in configs.values()} == {"patch_smiles_cross_token"}
    assert {cfg["data"]["smiles_tokenizer"]["vocabulary_size"] for cfg in configs.values()} == {256}
    assert configs["formula_cross_st"]["data"]["smiles_tokenizer"]["sequence_representation"] == "formula"


def test_molecular_representation_settings_are_explicit_in_config_metadata():
    campaign = yaml.safe_load((REPOSITORY_ROOT / "configs/campaign.yaml").read_text())
    backbone = campaign["matched_backbone"]

    fingerprint = run_config(
        campaign,
        "fp_st",
        "ir_to_raman",
        42,
        backbone=backbone,
        fingerprint_radius=1,
        fingerprint_n_bits=4096,
    )
    assert fingerprint["metadata"]["fingerprint_radius"] == 1
    assert fingerprint["metadata"]["fingerprint_n_bits"] == 4096

    sequence = run_config(
        campaign,
        "selfies_cross_st",
        "ir_to_raman",
        42,
        backbone=backbone,
        sequence_layers=6,
        sequence_max_length=128,
    )
    assert sequence["metadata"]["sequence_representation"] == "selfies"
    assert sequence["metadata"]["sequence_layers"] == 6
    assert sequence["metadata"]["sequence_max_length"] == 128

    composition = run_config(
        campaign,
        "element_count_st",
        "ir_to_raman",
        42,
        backbone=backbone,
    )
    assert composition["metadata"]["composition_representation"] == "element_counts"


def test_resubmission_manifest_contains_only_incomplete_rows(tmp_path):
    config = campaign_config(tmp_path)
    manifest, _, count = generate_stage("preflight", config)
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    first = Path(rows[0]["output_dir"])
    first.mkdir(parents=True)
    first_hash = canonical_hash(load_config(rows[0]["config_path"]))
    (first / "status.json").write_text(json.dumps({"state": "complete", "config_sha256": first_hash}))
    (first / "eval_val").mkdir()
    (first / "eval_val/metrics.json").write_text("{}")
    commands = resubmit_stage("preflight", config, dry_run=True)
    assert "sbatch --parsable" in commands
    resubmit = manifest.parent / "preflight_resubmit_001.jsonl"
    assert len(resubmit.read_text().splitlines()) == count - 1


def test_stale_complete_status_is_not_accepted(tmp_path):
    config = campaign_config(tmp_path)
    manifest, _, count = generate_stage("preflight", config)
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    first = Path(rows[0]["output_dir"])
    first.mkdir(parents=True)
    (first / "status.json").write_text(
        json.dumps({"state": "complete", "config_sha256": "stale-configuration"})
    )
    (first / "eval_val").mkdir()
    (first / "eval_val/metrics.json").write_text("{}")
    from spectra_translator.campaign import check_stage

    counts = check_stage("preflight", config)
    assert counts == {
        "expected": count,
        "complete": 0,
        "invalid": 0,
        "failed": 0,
        "incomplete": count,
    }


def test_tuning_resubmission_recovers_stable_best_and_marks_collapsed_best_invalid(
    tmp_path, monkeypatch
):
    torch = pytest.importorskip("torch")
    config_path = campaign_config(tmp_path)
    campaign = yaml.safe_load(config_path.read_text())
    manifest = Path(campaign["campaign"]["manifest_root"]) / "matched_tuning.jsonl"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for trial, passed in enumerate((True, False)):
        run_cfg = run_config(
            campaign,
            "capacity_st",
            "ir_to_raman",
            42,
            backbone=campaign["matched_backbone"],
            learning_rate=1e-4 if passed else 2e-4,
        )
        run_cfg["metadata"].update({"stage": "matched_tuning", "trial": trial})
        output = tmp_path / "outputs" / f"trial_{trial:03d}"
        output.mkdir(parents=True)
        run_cfg["output_dir"] = str(output)
        generated_config = tmp_path / "configs" / f"trial_{trial:03d}.yaml"
        generated_config.parent.mkdir(parents=True, exist_ok=True)
        generated_config.write_text(yaml.safe_dump(run_cfg, sort_keys=False))
        config_hash = canonical_hash(load_config(generated_config))
        (output / "status.json").write_text(
            json.dumps(
                {
                    "state": "failed",
                    "config_sha256": config_hash,
                    "exception_type": "RuntimeError",
                    "message": "prediction stability failure",
                }
            )
        )
        torch.save(
            {
                "config": load_config(generated_config),
                "model_state": {},
                "stability": {"passed": passed, "reasons": [] if passed else ["collapsed"]},
            },
            output / "best.pt",
        )
        rows.append(
            {
                "job_id": f"matched:{trial}",
                "stage": "matched_tuning",
                "model": "capacity_st",
                "direction": "ir_to_raman",
                "seed": 42,
                "trial": trial,
                "config_path": str(generated_config),
                "output_dir": str(output),
                "evaluate_splits": ["val"],
                "operation": "train",
            }
        )
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    monkeypatch.setattr(
        "spectra_translator.campaign.subprocess.check_output",
        lambda *args, **kwargs: "12345\n",
    )

    message = resubmit_stage("matched_tuning", config_path)

    assert "checkpoint recoveries=1" in message
    assert "invalid tuning trials=1" in message
    recovery_manifest = manifest.parent / "matched_tuning_resubmit_001.jsonl"
    recovery_rows = [json.loads(line) for line in recovery_manifest.read_text().splitlines()]
    assert len(recovery_rows) == 1
    assert recovery_rows[0]["operation"] == "evaluate_existing"
    assert recovery_rows[0]["checkpoint"].endswith("best.pt")
    invalid_marker = Path(rows[1]["output_dir"]) / "invalid_trial.json"
    assert json.loads(invalid_marker.read_text())["state"] == "invalid"

    from spectra_translator.campaign import check_stage

    counts = check_stage("matched_tuning", config_path)
    assert counts == {"expected": 2, "complete": 0, "invalid": 1, "failed": 1, "incomplete": 0}


def test_tuning_budget_counts_terminal_invalid_trials_as_attempted():
    records = [
        {
            "model": "capacity_st",
            "direction": "ir_to_raman",
            "state": "complete" if trial < 9 else "invalid",
        }
        for trial in range(12)
    ]
    _audit_stage_design("matched_tuning", records)


def test_tuning_budget_requires_at_least_one_stable_trial():
    records = [
        {"model": "capacity_st", "direction": "ir_to_raman", "state": "invalid"}
        for _ in range(12)
    ]
    with pytest.raises(RuntimeError, match="No stable completed tuning trial"):
        _audit_stage_design("matched_tuning", records)


def test_robustness_evaluation_expands_checkpoints_into_clean_and_corrupted_profiles(tmp_path):
    config = campaign_config(tmp_path)
    campaign = yaml.safe_load(config.read_text())
    paths = {
        "manifests": Path(campaign["campaign"]["manifest_root"]),
        "configs": Path(campaign["campaign"]["config_root"]),
        "outputs": Path(campaign["campaign"]["output_root"]),
    }
    training_config = run_config(
        campaign,
        "st",
        "ir_to_raman",
        42,
        backbone=campaign["matched_backbone"],
    )
    training_config["metadata"]["training_mode"] = "clean"
    config_path = paths["configs"] / "robustness_source.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(yaml.safe_dump(training_config, sort_keys=False))
    output_dir = paths["outputs"] / "robustness_source"
    output_dir.mkdir(parents=True)
    (output_dir / "best.pt").write_bytes(b"checkpoint-placeholder")
    manifest_path = paths["manifests"] / "robustness.jsonl"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(
        json.dumps(
            {
                "job_id": "robustness:clean:st:ir_to_raman:42:0",
                "stage": "robustness",
                "model": "st",
                "direction": "ir_to_raman",
                "seed": 42,
                "config_path": str(config_path),
                "output_dir": str(output_dir),
            }
        )
        + "\n"
    )

    generated_manifest, slurm, count = generate_stage("robustness_evaluation", config)
    rows = [json.loads(line) for line in generated_manifest.read_text().splitlines()]
    assert count == 26
    assert {row["operation"] for row in rows} == {"evaluate_existing"}
    assert {row["training_mode"] for row in rows} == {"clean"}
    assert sum(row["profile"] == "clean" for row in rows) == 1
    assert "#SBATCH --array=0-25%" in slurm.read_text()
