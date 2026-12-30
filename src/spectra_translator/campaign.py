from __future__ import annotations

import itertools
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import yaml

from spectra_translator.config import load_config
from spectra_translator.provenance import assert_publication_neutral_path, canonical_hash, sha256_file
from spectra_translator.stability import assess_seed_diversity
from spectra_translator.utils import ensure_dir


DIRECTIONS = ("ir_to_raman", "raman_to_ir")
SEEDS = (42, 43, 44, 45, 46)
MATCHED_MODELS = (
    "st",
    "capacity_st",
    "null_cross_st",
    "element_presence_st",
    "element_count_st",
    "formula_count_st",
    "formula_cross_st",
    "fp_st",
    "smiles_st",
    "smiles_cross_st",
    "selfies_st",
    "selfies_cross_st",
    "peak_mask_st",
    "peak_mask_smiles_cross_st",
    "fp_only",
    "smiles_only",
)
OPTIMIZED_MODELS = (
    "st",
    "element_presence_st",
    "element_count_st",
    "formula_count_st",
    "fp_st",
    "smiles_st",
    "smiles_cross_st",
    "selfies_st",
    "selfies_cross_st",
)
CARRY_FORWARD_ROLES = ("st", "composition", "fingerprint", "pooled_string", "string_cross")
TARGETED_SPLITS = (
    "bemis_murcko_scaffold",
    "molecular_formula",
    "alcohol_holdout",
    "amine_holdout",
    "carbonyl_holdout",
    "carboxyl_holdout",
    "ether_holdout",
    "nitrile_holdout",
    "aromatic_holdout",
    "ring_holdout",
    "size_low_heavy_atoms_le_7",
    "size_high_heavy_atoms_ge_9",
    "heteroatom_rich_ge_3_holdout",
    "element_al_holdout",
    "element_b_holdout",
    "element_br_holdout",
    "element_cl_holdout",
    "element_f_holdout",
    "element_n_holdout",
    "element_o_holdout",
    "element_p_holdout",
    "element_s_holdout",
    "element_se_holdout",
    "element_si_holdout",
    "element_as_holdout",
)


@dataclass(frozen=True)
class Job:
    job_id: str
    stage: str
    model: str
    direction: str
    seed: int
    config_path: str
    output_dir: str
    evaluate_splits: tuple[str, ...]
    subgroup: str | None = None
    trial: int = 0
    operation: str = "train"
    checkpoint: str | None = None
    profile: str | None = None
    family: str | None = None
    training_mode: str | None = None

    def to_dict(self) -> dict[str, Any]:
        row = self.__dict__.copy()
        row["evaluate_splits"] = list(self.evaluate_splits)
        return row


def campaign_paths(config: dict[str, Any]) -> dict[str, Path]:
    cfg = config["campaign"]
    return {
        "outputs": Path(cfg.get("output_root", "outputs")),
        "configs": Path(cfg.get("config_root", "configs/generated")),
        "manifests": Path(cfg.get("manifest_root", "data/manifests")),
        "slurm": Path(cfg.get("slurm_root", "workflows/slurm/generated")),
    }


def generate_stage(stage: str, campaign_config: str | Path) -> tuple[Path, Path, int]:
    campaign = load_config(campaign_config)
    paths = campaign_paths(campaign)
    builders = {
        "preflight": _preflight_jobs,
        "backbone": _backbone_jobs,
        "matched_tuning": _matched_tuning_jobs,
        "matched_final": _matched_final_jobs,
        "optimized_tuning": _optimized_tuning_jobs,
        "optimized_final": _optimized_final_jobs,
        "fingerprint_sensitivity": _fingerprint_jobs,
        "fp_only_stability": _fp_only_stability_jobs,
        "generalization": _generalization_jobs,
        "robustness": _robustness_jobs,
        "robustness_evaluation": _robustness_evaluation_jobs,
    }
    if stage not in builders:
        raise ValueError(f"Unknown stage {stage!r}; choose from {sorted(builders)}")
    jobs = builders[stage](campaign)
    if not jobs:
        raise RuntimeError(f"Stage {stage} generated no jobs.")
    manifest = ensure_dir(paths["manifests"]) / f"{stage}.jsonl"
    with manifest.open("w", encoding="utf-8") as handle:
        for job in jobs:
            assert_publication_neutral_path(job.output_dir)
            handle.write(json.dumps(job.to_dict(), sort_keys=True) + "\n")
    slurm_paths = write_slurm_bundle(stage, manifest, len(jobs), campaign)
    slurm = slurm_paths[0]
    return manifest, slurm, len(jobs)


def _preflight_jobs(campaign: dict[str, Any]) -> list[Job]:
    jobs: list[Job] = []
    backbone = dict(campaign["matched_backbone"])
    preflight_specs: list[tuple[str, str, dict[str, Any]]] = []
    for model, direction, precision, physical_batch in itertools.product(
        ("smiles_cross_st", "selfies_cross_st"), DIRECTIONS, ("fp32", "bf16"), (64, 128, 256, 512)
    ):
        preflight_specs.append(
            ("microbatch", model, {"direction": direction, "precision": precision, "physical_batch_size": physical_batch})
        )
    for model, direction, seed, effective_batch in itertools.product(
        ("st", "fp_st", "smiles_cross_st"), DIRECTIONS, (42, 43, 44), (64, 128, 256, 512)
    ):
        preflight_specs.append(
            ("effective_batch", model, {"direction": direction, "seed": seed, "effective_batch_size": effective_batch})
        )
    for model, direction, seed, loss_name in itertools.product(
        ("st", "fp_st", "smiles_cross_st"), DIRECTIONS, (42, 43, 44), ("mse", "mse_cosine", "composite")
    ):
        preflight_specs.append(("loss", model, {"direction": direction, "seed": seed, "loss_name": loss_name}))
    for model, direction, seed, precision in itertools.product(
        ("st", "fp_st", "smiles_cross_st"), DIRECTIONS, (42, 43, 44), ("fp32", "bf16")
    ):
        preflight_specs.append(("precision", model, {"direction": direction, "seed": seed, "precision": precision}))
    for index, (kind, model, overrides) in enumerate(preflight_specs):
        direction = str(overrides.pop("direction"))
        seed = int(overrides.pop("seed", 42))
        cfg = run_config(campaign, model, direction, seed, backbone=backbone, **overrides)
        cfg["train"]["epochs"] = min(int(cfg["train"]["epochs"]), 2 if kind == "microbatch" else 120)
        if kind == "microbatch":
            cfg["train"]["early_stopping_patience"] = 2
        jobs.append(_write_job(campaign, "preflight", model, direction, seed, index, cfg, subgroup=kind))
    return jobs


def _backbone_jobs(campaign: dict[str, Any]) -> list[Job]:
    jobs: list[Job] = []
    for trial, backbone in enumerate(sobol_backbones(48)):
        for direction in DIRECTIONS:
            cfg = run_config(campaign, "st", direction, 42, backbone=backbone)
            jobs.append(_write_job(campaign, "backbone", "st", direction, 42, trial, cfg))
    return jobs


def _matched_tuning_jobs(campaign: dict[str, Any]) -> list[Job]:
    backbone = selected_backbone(campaign)
    capacity_backbone = match_capacity_backbone(campaign, backbone)
    jobs: list[Job] = []
    optimizer_grid = list(itertools.product((3e-5, 5e-5, 1e-4, 2e-4), (0.0, 1e-5, 1e-4)))
    for model in MATCHED_MODELS:
        active_backbone = capacity_backbone if model == "capacity_st" else backbone
        for direction in DIRECTIONS:
            for trial, (learning_rate, weight_decay) in enumerate(optimizer_grid):
                cfg = run_config(
                    campaign,
                    model,
                    direction,
                    42,
                    backbone=active_backbone,
                    learning_rate=learning_rate,
                    weight_decay=weight_decay,
                )
                jobs.append(_write_job(campaign, "matched_tuning", model, direction, 42, trial, cfg))
    return jobs


def _matched_final_jobs(campaign: dict[str, Any]) -> list[Job]:
    return _selected_final_jobs(campaign, "matched", MATCHED_MODELS)


def _optimized_tuning_jobs(campaign: dict[str, Any]) -> list[Job]:
    jobs: list[Job] = []
    for model in OPTIMIZED_MODELS:
        for direction in DIRECTIONS:
            for trial, parameters in enumerate(optimized_trials(model, 48, seed=42)):
                backbone = parameters.pop("backbone")
                cfg = run_config(campaign, model, direction, 42, backbone=backbone, **parameters)
                jobs.append(_write_job(campaign, "optimized_tuning", model, direction, 42, trial, cfg))
    return jobs


def _optimized_final_jobs(campaign: dict[str, Any]) -> list[Job]:
    return _selected_final_jobs(campaign, "optimized", OPTIMIZED_MODELS)


def _selected_final_jobs(campaign: dict[str, Any], family: str, models: Iterable[str]) -> list[Job]:
    table = Path(campaign["campaign"].get("output_root", "outputs")) / "tuning" / f"{family}_best.csv"
    if not table.exists():
        raise FileNotFoundError(f"Run `spectra-campaign collect --stage {family}_tuning` first: {table}")
    selected = pd.read_csv(table)
    jobs: list[Job] = []
    for model in models:
        for direction in DIRECTIONS:
            row = selected[(selected.model == model) & (selected.direction == direction)]
            if len(row) != 1:
                raise RuntimeError(f"Expected one selected {family} config for {model}/{direction}, found {len(row)}")
            base = load_config(row.iloc[0].config_path)
            for seed in SEEDS:
                cfg = json.loads(json.dumps(base))
                cfg["seed"] = seed
                jobs.append(_write_job(campaign, f"{family}_final", model, direction, seed, seed, cfg, final=True))
    return jobs


def _fingerprint_jobs(campaign: dict[str, Any]) -> list[Job]:
    selection_path = Path(campaign["campaign"].get("output_root", "outputs")) / "tuning" / "matched_best.csv"
    if not selection_path.exists():
        raise FileNotFoundError("Collect matched tuning before generating controlled fingerprint sensitivity jobs.")
    selected = pd.read_csv(selection_path)
    jobs: list[Job] = []
    trial = 0
    for radius, bits, direction, seed in itertools.product((1, 2, 3), (1024, 2048, 4096), DIRECTIONS, SEEDS):
        row = selected[(selected.model == "fp_st") & (selected.direction == direction)]
        if len(row) != 1:
            raise RuntimeError(f"Expected one matched FP-ST selection for {direction}, found {len(row)}")
        cfg = json.loads(json.dumps(load_config(row.iloc[0].config_path)))
        cfg["seed"] = seed
        cfg["data"]["structure_path"] = (
            f"{campaign['campaign']['processed_dir']}/features/fingerprints/r{radius}_b{bits}.npz"
        )
        cfg["metadata"].update({"fingerprint_radius": radius, "fingerprint_n_bits": bits})
        jobs.append(
            _write_job(
                campaign,
                "fingerprint_sensitivity",
                "fp_st",
                direction,
                seed,
                trial,
                cfg,
                subgroup=f"r{radius}_b{bits}",
                final=True,
            )
        )
        trial += 1
    return jobs


def _fp_only_stability_jobs(campaign: dict[str, Any]) -> list[Job]:
    """Repeat FP-only final runs with a lower learning rate and FP32 training."""
    selection_path = Path(campaign["campaign"].get("output_root", "outputs")) / "tuning" / "matched_best.csv"
    if not selection_path.exists():
        raise FileNotFoundError("Collect matched tuning before generating FP-only stability jobs.")
    selected = pd.read_csv(selection_path)
    jobs: list[Job] = []
    for direction in DIRECTIONS:
        row = selected[(selected.model == "fp_only") & (selected.direction == direction)]
        if len(row) != 1:
            raise RuntimeError(f"Expected one matched FP-only selection for {direction}, found {len(row)}")
        base = load_config(row.iloc[0].config_path)
        original_lr = float(base["train"]["lr"])
        stable_lr = lower_learning_rate(original_lr)
        for seed in SEEDS:
            cfg = json.loads(json.dumps(base))
            cfg["seed"] = seed
            cfg["train"]["precision"] = "fp32"
            cfg["train"]["lr"] = stable_lr
            cfg.setdefault("metadata", {}).update(
                {
                    "stability_confirmation": "fp_only_lower_lr_fp32",
                    "original_learning_rate": original_lr,
                    "stability_learning_rate": stable_lr,
                    "original_precision": str(base["train"].get("precision", "fp32")),
                    "stability_precision": "fp32",
                }
            )
            jobs.append(
                _write_job(
                    campaign,
                    "fp_only_stability",
                    "fp_only",
                    direction,
                    seed,
                    seed,
                    cfg,
                    subgroup="lower_lr_fp32",
                    final=True,
                )
            )
    return jobs


def lower_learning_rate(learning_rate: float) -> float:
    """Choose the next lower matched-grid rate, or halve the minimum rate."""
    grid = (3e-5, 5e-5, 1e-4, 2e-4)
    lower = [candidate for candidate in grid if candidate < learning_rate and not np.isclose(candidate, learning_rate)]
    return float(max(lower) if lower else learning_rate / 2.0)


def _generalization_jobs(campaign: dict[str, Any]) -> list[Job]:
    selected = carry_forward_models(campaign)
    jobs: list[Job] = []
    trial = 0
    for split_name, role, direction, seed in itertools.product(TARGETED_SPLITS, CARRY_FORWARD_ROLES, DIRECTIONS, SEEDS):
        model = selected[role]
        cfg = selected_model_config(campaign, model, direction)
        cfg["seed"] = seed
        cfg["data"]["split_indices_path"] = f"data/manifests/splits/{split_name}.npz"
        jobs.append(_write_job(campaign, "generalization", model, direction, seed, trial, cfg, subgroup=split_name, final=True))
        trial += 1
    return jobs


def _robustness_jobs(campaign: dict[str, Any]) -> list[Job]:
    selected = carry_forward_models(campaign)
    jobs: list[Job] = []
    trial = 0
    for role, direction, seed, training_mode in itertools.product(CARRY_FORWARD_ROLES, DIRECTIONS, SEEDS, ("clean", "augmented")):
        model = selected[role]
        cfg = selected_model_config(campaign, model, direction)
        cfg["seed"] = seed
        if training_mode == "augmented":
            cfg["data"]["source_augmentation"] = default_noise_augmentation()
        cfg["metadata"]["training_mode"] = training_mode
        jobs.append(_write_job(campaign, "robustness", model, direction, seed, trial, cfg, subgroup=training_mode, final=True))
        trial += 1
    return jobs


def _robustness_evaluation_jobs(campaign: dict[str, Any]) -> list[Job]:
    from spectra_translator.analysis.robustness import corruption_profiles

    training_manifest = campaign_paths(campaign)["manifests"] / "robustness.jsonl"
    if not training_manifest.exists():
        raise FileNotFoundError("Generate and complete robustness training before evaluation.")
    profiles = [{"name": "clean", "family": "reference", "config": None}, *corruption_profiles()]
    jobs: list[Job] = []
    trial = 0
    for training_row in read_manifest(training_manifest):
        checkpoint = Path(training_row["output_dir"]) / "best.pt"
        if not checkpoint.exists():
            raise FileNotFoundError(f"Robustness checkpoint is missing: {checkpoint}")
        base = load_config(training_row["config_path"])
        training_mode = str(base["metadata"]["training_mode"])
        for profile_spec in profiles:
            cfg = json.loads(json.dumps(base))
            cfg["data"].pop("source_augmentation", None)
            if profile_spec["config"] is None:
                cfg["data"].pop("source_perturbation", None)
            else:
                cfg["data"]["source_perturbation"] = profile_spec["config"]
            subgroup = f"{training_mode}__{profile_spec['name']}"
            jobs.append(
                _write_job(
                    campaign,
                    "robustness_evaluation",
                    training_row["model"],
                    training_row["direction"],
                    int(training_row["seed"]),
                    trial,
                    cfg,
                    subgroup=subgroup,
                    final=True,
                    operation="evaluate_existing",
                    checkpoint=str(checkpoint),
                    profile=str(profile_spec["name"]),
                    family=str(profile_spec["family"]),
                    training_mode=training_mode,
                )
            )
            trial += 1
    return jobs


def run_config(
    campaign: dict[str, Any],
    model: str,
    direction: str,
    seed: int,
    *,
    backbone: dict[str, Any],
    learning_rate: float = 5e-5,
    weight_decay: float = 0.0,
    precision: str | None = None,
    physical_batch_size: int | None = None,
    effective_batch_size: int | None = None,
    loss_name: str | None = None,
    fingerprint_radius: int = 2,
    fingerprint_n_bits: int = 2048,
    sequence_layers: int | None = None,
    sequence_max_length: int | None = None,
) -> dict[str, Any]:
    training = {**campaign["training"], **selected_protocol(campaign)}
    processed_dir = str(campaign["campaign"]["processed_dir"])
    if model == "capacity_st" and "capacity_target_parameters" not in backbone:
        backbone = match_capacity_backbone(campaign, backbone)
    model_cfg, data_extra = model_configuration(
        model,
        backbone,
        processed_dir=processed_dir,
        fingerprint_radius=fingerprint_radius,
        fingerprint_n_bits=fingerprint_n_bits,
        sequence_layers=sequence_layers,
        sequence_max_length=sequence_max_length,
    )
    physical = int(physical_batch_size or training["physical_batch_size"])
    effective = int(effective_batch_size or max(physical, int(training["effective_batch_size"])))
    config = {
        "seed": seed,
        "data": {
            "format": "qme14s_trainable",
            "processed_dir": processed_dir,
            "dataset_manifest_path": "data/manifests/canonical_split.json",
            "split_manifest_path": "data/manifests/canonical_split.json",
            **data_extra,
        },
        "task": {"direction": direction},
        "model": model_cfg,
        "loss": loss_configuration(loss_name or str(training.get("loss_name", "composite"))),
        "train": {
            "device": training.get("device", "cuda"),
            "precision": precision or training.get("precision", "fp32"),
            "physical_batch_size": physical,
            "effective_batch_size": effective,
            "epochs": int(training.get("epochs", 300)),
            "early_stopping_patience": int(training.get("early_stopping_patience", 20)),
            "num_workers": int(training.get("num_workers", 0)),
            "pin_memory": bool(training.get("pin_memory", True)),
            "gradient_clip_norm": float(training.get("gradient_clip_norm", 1.0)),
            "lr": float(learning_rate),
            "weight_decay": float(weight_decay),
        },
        "eval": {"peak_tolerance_cm1": 20.0, "store_predictions": True},
        "metadata": {
            "campaign": campaign["campaign"]["name"],
            "model": model,
            "direction": direction,
            "matched_estimands": matched_estimands(),
        },
    }
    _refresh_representation_metadata(config)
    return config


def _refresh_representation_metadata(config: dict[str, Any]) -> None:
    """Record molecular-input settings explicitly in every generated run config."""
    data = config.get("data", {})
    model = config.get("model", {})
    metadata = config.setdefault("metadata", {})

    structure_path = Path(str(data.get("structure_path", "")))
    fingerprint_match = re.fullmatch(r"r(\d+)_b(\d+)", structure_path.stem)
    if fingerprint_match:
        metadata.update(
            {
                "fingerprint_radius": int(fingerprint_match.group(1)),
                "fingerprint_n_bits": int(fingerprint_match.group(2)),
            }
        )
    if structure_path.parent.name == "composition" and structure_path.stem:
        metadata["composition_representation"] = structure_path.stem
        metadata["composition_layers"] = model.get("composition_layers")
        metadata["composition_max_length"] = model.get("composition_max_length")

    tokenizer = data.get("smiles_tokenizer")
    if isinstance(tokenizer, dict):
        metadata.update(
            {
                "sequence_representation": tokenizer.get("sequence_representation"),
                "sequence_max_length": tokenizer.get("max_length"),
                "sequence_vocabulary_size": tokenizer.get("vocabulary_size"),
                "sequence_null": bool(tokenizer.get("null_sequence", False)),
                "sequence_layers": model.get("smiles_layers"),
            }
        )


def model_configuration(
    name: str,
    backbone: dict[str, Any],
    *,
    processed_dir: str,
    fingerprint_radius: int,
    fingerprint_n_bits: int,
    sequence_layers: int | None,
    sequence_max_length: int | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    cfg = {key: backbone[key] for key in ("patch_size", "hidden_dim", "num_layers", "num_heads", "ff_dim", "dropout")}
    cfg["output_activation"] = "softplus"
    seq_layers = int(sequence_layers or backbone.get("sequence_layers", 2))
    seq_length = int(sequence_max_length or backbone.get("sequence_max_length", 192))
    data: dict[str, Any] = {}
    if name in {"st", "capacity_st", "peak_mask_st"}:
        cfg.update({"type": "patch_spectrum_only", "input_mode": "spectrum_only"})
    elif name in {"element_presence_st", "element_count_st", "formula_count_st"}:
        modes = {
            "element_presence_st": "element_presence",
            "element_count_st": "element_counts",
            "formula_count_st": "formula_counts",
        }
        cfg.update({"type": "patch_composition_token", "composition_layers": seq_layers, "composition_max_length": seq_length})
        data["structure_path"] = f"{processed_dir}/features/composition/{modes[name]}.npz"
    elif name == "formula_cross_st":
        cfg.update({"type": "patch_smiles_cross_token", "smiles_layers": seq_layers, "smiles_max_length": seq_length})
        data["smiles_tokenizer"] = sequence_tokenizer("formula", seq_length)
    elif name in {"fp_st", "fp_only"}:
        cfg.update({"type": "patch_fp_structure_only" if name == "fp_only" else "patch_fp_token", "structure_source": "fingerprint", "fusion": "token", "structure_hidden": [512, 256]})
        data["structure_path"] = f"{processed_dir}/features/fingerprints/r{fingerprint_radius}_b{fingerprint_n_bits}.npz"
    elif name in {"smiles_st", "selfies_st"}:
        representation = "selfies" if name.startswith("selfies") else "smiles"
        cfg.update(
            {
                "type": "patch_smiles_token",
                "structure_source": "smiles",
                "fusion": "token",
                "smiles_layers": seq_layers,
                "smiles_max_length": seq_length,
            }
        )
        data["smiles_tokenizer"] = sequence_tokenizer(representation, seq_length)
    elif name in {"smiles_cross_st", "selfies_cross_st", "null_cross_st", "peak_mask_smiles_cross_st"}:
        representation = "selfies" if name.startswith("selfies") else "smiles"
        cfg.update({"type": "patch_smiles_cross_token", "smiles_layers": seq_layers, "smiles_max_length": seq_length})
        data["smiles_tokenizer"] = sequence_tokenizer(representation, seq_length, null=name == "null_cross_st")
    elif name == "smiles_only":
        cfg.update({"type": "patch_smiles_structure_only", "smiles_layers": seq_layers, "smiles_max_length": seq_length})
        data["smiles_tokenizer"] = sequence_tokenizer("smiles", seq_length)
    else:
        raise ValueError(f"Unknown campaign model: {name}")
    if name in {"peak_mask_st", "peak_mask_smiles_cross_st"}:
        data["source_transform"] = {
            "enabled": True,
            "type": "peak_mask",
            "height": 0.05,
            "prominence": 0.02,
            "min_separation_cm1": 20.0,
        }
    return cfg, data


def sequence_tokenizer(representation: str, max_length: int, null: bool = False) -> dict[str, Any]:
    return {
        "enabled": True,
        "sequence_representation": representation,
        "max_length": max_length,
        "vocabulary_size": 256,
        "null_sequence": null,
    }


def loss_configuration(name: str) -> dict[str, float]:
    choices = {
        "mse": (0.0, 0.0, 0.0, 0.0),
        "mse_cosine": (0.1, 0.0, 0.0, 0.0),
        "composite": (0.1, 0.05, 0.02, 0.001),
    }
    if name not in choices:
        raise ValueError(f"Unknown loss {name!r}")
    cosine, cdf, derivative, smoothness = choices[name]
    return {
        "mse_weight": 1.0,
        "cosine_weight": cosine,
        "peak_weight": 0.0,
        "cdf_weight": cdf,
        "derivative_weight": derivative,
        "smoothness_weight": smoothness,
    }


def sobol_backbones(n: int) -> list[dict[str, Any]]:
    try:
        import torch

        points = torch.quasirandom.SobolEngine(6, scramble=True, seed=42).draw(n).cpu().numpy()
    except ImportError:
        points = np.random.default_rng(42).random((n, 6))
    choices = ((16, 32, 64), (256, 384, 512), (4, 6, 8), (4, 8), (2, 3, 4), (0.0, 0.1, 0.2))
    backbones = []
    for point in points:
        values = [option[min(int(value * len(option)), len(option) - 1)] for value, option in zip(point, choices)]
        patch, hidden, layers, heads, ff_ratio, dropout = values
        if hidden % heads:
            heads = 4
        backbones.append(
            {
                "patch_size": int(patch),
                "hidden_dim": int(hidden),
                "num_layers": int(layers),
                "num_heads": int(heads),
                "ff_dim": int(hidden * ff_ratio),
                "dropout": float(dropout),
                "sequence_max_length": 192,
                "sequence_layers": 2,
            }
        )
    return backbones


def optimized_trials(model: str, n: int, seed: int) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed + sum(map(ord, model)))
    backbones = sobol_backbones(n)
    learning_rates = (3e-5, 5e-5, 1e-4, 2e-4)
    weight_decays = (0.0, 1e-5, 1e-4)
    trials = []
    fp_grid = list(itertools.product((1, 2, 3), (1024, 2048, 4096)))
    for index, backbone in enumerate(backbones):
        row: dict[str, Any] = {
            "backbone": backbone,
            "learning_rate": float(learning_rates[index % len(learning_rates)]),
            "weight_decay": float(weight_decays[(index // len(learning_rates)) % len(weight_decays)]),
        }
        if model == "fp_st":
            row["fingerprint_radius"], row["fingerprint_n_bits"] = fp_grid[index % len(fp_grid)]
        if "smiles" in model or "selfies" in model:
            row["sequence_layers"] = int((2, 4, 6)[index % 3])
            row["sequence_max_length"] = int((96, 128, 192)[(index // 3) % 3])
        trials.append(row)
    rng.shuffle(trials)
    return trials


def selected_backbone(campaign: dict[str, Any]) -> dict[str, Any]:
    path = Path(campaign["campaign"].get("output_root", "outputs")) / "preflight" / "selected_backbone.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["backbone"]
    return dict(campaign["matched_backbone"])


def selected_protocol(campaign: dict[str, Any]) -> dict[str, Any]:
    path = Path(campaign["campaign"].get("output_root", "outputs")) / "preflight" / "selected_protocol.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def match_capacity_backbone(campaign: dict[str, Any], backbone: dict[str, Any]) -> dict[str, Any]:
    from spectra_translator.training import build_model

    target_cfg = {"model": model_configuration("smiles_cross_st", backbone, processed_dir="data", fingerprint_radius=2, fingerprint_n_bits=2048, sequence_layers=None, sequence_max_length=None)[0]}
    target = build_model(target_cfg, spectrum_length=700, structure_dim=0, smiles_vocab_size=256)
    target_count = sum(parameter.numel() for parameter in target.parameters())
    candidates: list[tuple[float, dict[str, Any], int]] = []
    for layers, ff_ratio, hidden in itertools.product(range(4, 13), (2, 3, 4), (256, 384, 512, 640)):
        if hidden % int(backbone["num_heads"]):
            continue
        candidate = {**backbone, "hidden_dim": hidden, "num_layers": layers, "ff_dim": hidden * ff_ratio}
        cfg = {"model": model_configuration("st", candidate, processed_dir="data", fingerprint_radius=2, fingerprint_n_bits=2048, sequence_layers=None, sequence_max_length=None)[0]}
        model = build_model(cfg, spectrum_length=700, structure_dim=0, smiles_vocab_size=0)
        count = sum(parameter.numel() for parameter in model.parameters())
        candidates.append((abs(count - target_count) / target_count, candidate, count))
    difference, selected, count = min(candidates, key=lambda item: item[0])
    if difference > 0.05:
        raise RuntimeError(f"Could not capacity-match ST within 5%; closest difference was {difference:.2%}.")
    return {**selected, "capacity_target_parameters": target_count, "capacity_parameters": count}


def _write_job(
    campaign: dict[str, Any],
    stage: str,
    model: str,
    direction: str,
    seed: int,
    trial: int,
    cfg: dict[str, Any],
    *,
    subgroup: str | None = None,
    final: bool = False,
    operation: str = "train",
    checkpoint: str | None = None,
    profile: str | None = None,
    family: str | None = None,
    training_mode: str | None = None,
) -> Job:
    _refresh_representation_metadata(cfg)
    paths = campaign_paths(campaign)
    parts = [stage]
    if subgroup:
        parts.append(subgroup)
    parts.extend([model, direction, f"seed_{seed}" if final else f"trial_{trial:03d}"])
    relative = Path(*parts)
    config_path = paths["configs"] / relative.with_suffix(".yaml")
    output_prefix = {
        "preflight": Path("preflight/runs"),
        "backbone": Path("preflight/backbone"),
        "matched_tuning": Path("tuning/matched"),
        "optimized_tuning": Path("tuning/optimized"),
        "matched_final": Path("final/matched"),
        "optimized_final": Path("final/optimized"),
        "fingerprint_sensitivity": Path("analyses/fingerprint_sensitivity/runs"),
        "fp_only_stability": Path("analyses/fp_only_stability/runs"),
        "generalization": Path("generalization"),
        "robustness": Path("robustness"),
        "robustness_evaluation": Path("robustness/evaluation"),
    }[stage]
    output_dir = paths["outputs"] / output_prefix / Path(*parts[1:])
    cfg["output_dir"] = str(output_dir)
    cfg.setdefault("metadata", {}).update({"stage": stage, "subgroup": subgroup, "trial": trial})
    ensure_dir(config_path.parent)
    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return Job(
        job_id=f"{stage}:{subgroup or 'all'}:{model}:{direction}:{seed}:{trial}",
        stage=stage,
        model=model,
        direction=direction,
        seed=seed,
        config_path=str(config_path),
        output_dir=str(output_dir),
        evaluate_splits=("test",) if operation == "evaluate_existing" else (("val", "test") if final else ("val",)),
        subgroup=subgroup,
        trial=trial,
        operation=operation,
        checkpoint=checkpoint,
        profile=profile,
        family=family,
        training_mode=training_mode,
    )


def write_slurm_bundle(stage: str, manifest: Path, n_jobs: int, campaign: dict[str, Any]) -> list[Path]:
    root = ensure_dir(campaign_paths(campaign)["slurm"])
    for stale in root.glob(f"{stage}*.sbatch"):
        stale.unlink()
    maximum = int(campaign["cluster"].get("max_array_size", 1000))
    paths: list[Path] = []
    for part, offset in enumerate(range(0, n_jobs, maximum)):
        count = min(maximum, n_jobs - offset)
        suffix = "" if n_jobs <= maximum else f"_part_{part + 1:03d}"
        path = root / f"{stage}{suffix}.sbatch"
        path.write_text(_slurm_script(stage, manifest, count, offset, campaign), encoding="utf-8")
        paths.append(path)
    parts_manifest = root / f"{stage}_parts.json"
    parts_manifest.write_text(
        json.dumps(
            {
                "stage": stage,
                "job_count": n_jobs,
                "parts": [
                    {"path": str(path), "offset": index * maximum, "count": min(maximum, n_jobs - index * maximum)}
                    for index, path in enumerate(paths)
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return paths


def _slurm_script(stage: str, manifest: Path, n_jobs: int, offset: int, campaign: dict[str, Any]) -> str:
    cluster = campaign["cluster"]
    account = f"#SBATCH --account={cluster['account']}\n" if cluster.get("account") else ""
    return f"""#!/bin/bash
#SBATCH --job-name=spectra_{stage}
#SBATCH --partition={cluster['partition']}
{account}#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task={cluster['cpus_per_task']}
#SBATCH --gpus-per-node={cluster['gpus_per_node']}
#SBATCH --mem={cluster['memory']}
#SBATCH --time={cluster['time']}
#SBATCH --array=0-{n_jobs - 1}%{cluster['max_parallel']}
#SBATCH --output=workflows/slurm/logs/{stage}_%A_%a.out
#SBATCH --error=workflows/slurm/logs/{stage}_%A_%a.err

module load anaconda3
source activate spectratrans

set -euo pipefail
mkdir -p workflows/slurm/logs
export OMP_NUM_THREADS="${{SLURM_CPUS_PER_TASK}}"
export MKL_NUM_THREADS="${{SLURM_CPUS_PER_TASK}}"
SPECTRA_INDEX_OFFSET={offset}
python -m spectra_translator.cli.run_manifest --manifest {manifest} --index "$((SLURM_ARRAY_TASK_ID + SPECTRA_INDEX_OFFSET))"
"""


def check_stage(stage: str, campaign_config: str | Path) -> dict[str, int]:
    campaign = load_config(campaign_config)
    manifest = campaign_paths(campaign)["manifests"] / f"{stage}.jsonl"
    rows = read_manifest(manifest)
    counts = {"expected": len(rows), "complete": 0, "invalid": 0, "failed": 0, "incomplete": 0}
    for row in rows:
        status_path = Path(row["output_dir"]) / "status.json"
        if not status_path.exists():
            counts["incomplete"] += 1
            continue
        status = json.loads(status_path.read_text(encoding="utf-8"))
        state = status.get("state")
        expected_hash = canonical_hash(load_config(row["config_path"]))
        current_config = status.get("config_sha256") == expected_hash
        metrics_complete = all(
            (Path(row["output_dir"]) / f"eval_{split}" / "metrics.json").exists()
            for split in row["evaluate_splits"]
        )
        if state == "complete" and current_config and metrics_complete:
            if stage == "fp_only_stability" and not _has_normal_termination(row):
                counts["failed"] += 1
            else:
                counts["complete"] += 1
        elif current_config and _invalid_tuning_trial(row, expected_hash) is not None:
            counts["invalid"] += 1
        elif state == "failed" and current_config:
            counts["failed"] += 1
        else:
            counts["incomplete"] += 1
    return counts


def _has_normal_termination(row: dict[str, Any]) -> bool:
    metadata_path = Path(row["output_dir"]) / "run_metadata.json"
    if not metadata_path.exists():
        return False
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    termination = metadata.get("termination") or {}
    return termination.get("reason") in {"validation_patience", "maximum_epochs"}


def collect_stage(stage: str, campaign_config: str | Path, allow_partial: bool = False) -> Path:
    campaign = load_config(campaign_config)
    paths = campaign_paths(campaign)
    manifest = paths["manifests"] / f"{stage}.jsonl"
    rows = read_manifest(manifest)
    records = []
    for row in rows:
        primary_split = _primary_metric_split(stage, row["evaluate_splits"])
        metrics_path = Path(row["output_dir"]) / f"eval_{primary_split}" / "metrics.json"
        status_path = Path(row["output_dir"]) / "status.json"
        status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
        expected_hash = canonical_hash(load_config(row["config_path"]))
        current_config = status.get("config_sha256") == expected_hash
        invalid = _invalid_tuning_trial(row, expected_hash) if current_config else None
        if invalid is not None:
            records.append(
                {
                    **row,
                    "state": "invalid",
                    "config_sha256": expected_hash,
                    "exception_type": status.get("exception_type"),
                    "message": status.get("message", invalid.get("reason", "")),
                    "invalid_reason": invalid.get("reason"),
                    "config": load_config(row["config_path"]),
                }
            )
            continue
        if not metrics_path.exists() or not status_path.exists():
            if stage == "preflight" and status.get("state") == "failed" and current_config:
                records.append({**row, "state": status.get("state"), "message": status.get("message", "")})
                continue
            if allow_partial:
                continue
            raise RuntimeError(f"Incomplete run: {row['job_id']}")
        if not current_config:
            if allow_partial:
                continue
            raise RuntimeError(f"Stale run from a different configuration: {row['job_id']}")
        if status.get("state") != "complete":
            if allow_partial:
                continue
            raise RuntimeError(f"Unsuccessful run: {row['job_id']} ({status.get('state')})")
        metrics_by_split = {
            split: json.loads(
                (Path(row["output_dir"]) / f"eval_{split}" / "metrics.json").read_text(
                    encoding="utf-8"
                )
            )
            for split in row["evaluate_splits"]
        }
        metrics = metrics_by_split[primary_split]
        split_metrics = {
            f"{split}_{key}": value
            for split, split_values in metrics_by_split.items()
            for key, value in split_values.items()
        }
        config = load_config(row["config_path"])
        metadata_path = Path(row["output_dir"]) / "run_metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
        termination = metadata.get("termination") or {}
        sequence_path = Path(row["output_dir"]) / f"eval_{primary_split}" / "sequence_metadata.json"
        sequence = json.loads(sequence_path.read_text(encoding="utf-8")) if sequence_path.exists() else {}
        config_metadata = config.get("metadata", {})
        records.append(
            {
                **row,
                **metrics,
                "metric_split": primary_split,
                **split_metrics,
                "state": "complete",
                "config_sha256": status.get("config_sha256"),
                "peak_gpu_memory_bytes": metadata.get("peak_gpu_memory_bytes"),
                "peak_gpu_memory_reserved_bytes": metadata.get("peak_gpu_memory_reserved_bytes"),
                "total_gpu_memory_bytes": metadata.get("total_gpu_memory_bytes"),
                "wall_time_seconds": metadata.get("wall_time_seconds"),
                "trainable_parameters": metadata.get("trainable_parameters"),
                "termination_reason": termination.get("reason"),
                "termination_epoch": termination.get("epoch"),
                "termination_exception_type": termination.get("exception_type"),
                "termination_message": termination.get("message"),
                "fingerprint_radius": config_metadata.get("fingerprint_radius"),
                "fingerprint_n_bits": config_metadata.get("fingerprint_n_bits"),
                "composition_representation": config_metadata.get("composition_representation"),
                "sequence_representation": config_metadata.get("sequence_representation"),
                "sequence_layers": config_metadata.get("sequence_layers"),
                "sequence_max_length": config_metadata.get("sequence_max_length"),
                "sequence_vocabulary_size": sequence.get(
                    "vocab_size", config_metadata.get("sequence_vocabulary_size")
                ),
                "sequence_max_observed_length": sequence.get("max_observed_length"),
                "sequence_mean_observed_length": sequence.get("mean_observed_length"),
                "sequence_truncation_rate": sequence.get("truncation_rate"),
                "sequence_null": sequence.get("null_sequence", config_metadata.get("sequence_null")),
                "config": config,
            }
        )
    summary_root = {
        "preflight": Path("preflight"),
        "backbone": Path("preflight"),
        "matched_tuning": Path("tuning"),
        "optimized_tuning": Path("tuning"),
        "matched_final": Path("final"),
        "optimized_final": Path("final"),
        "fingerprint_sensitivity": Path("analyses/fingerprint_sensitivity"),
        "fp_only_stability": Path("analyses/fp_only_stability"),
        "generalization": Path("generalization"),
        "robustness": Path("robustness"),
        "robustness_evaluation": Path("robustness"),
    }[stage]
    summary_dir = ensure_dir(paths["outputs"] / summary_root)
    full_path = summary_dir / f"{stage}_results.csv"
    _audit_stage_design(stage, records)
    pd.DataFrame([{key: value for key, value in row.items() if key != "config"} for row in records]).to_csv(full_path, index=False)
    if stage in {
        "matched_final",
        "optimized_final",
        "fingerprint_sensitivity",
        "fp_only_stability",
        "generalization",
        "robustness",
        "robustness_evaluation",
    }:
        seed_audit = _audit_seed_predictions(rows, allow_partial=allow_partial)
        (summary_dir / f"{stage}_seed_stability.json").write_text(
            json.dumps(seed_audit, indent=2) + "\n", encoding="utf-8"
        )
    if stage == "preflight":
        _select_preflight_protocol(records, summary_dir / "selected_protocol.json", campaign)
    if stage in {"matched_tuning", "optimized_tuning"}:
        family = stage.removesuffix("_tuning")
        frame = pd.DataFrame(records)
        complete_frame = frame[frame.state == "complete"].copy()
        selected_rows = []
        for (model, direction), group in complete_frame.groupby(["model", "direction"]):
            best = group.sort_values("rmse", ascending=True).iloc[0]
            selected_rows.append({"model": model, "direction": direction, "rmse": best.rmse, "config_path": best.config_path})
        pd.DataFrame(selected_rows).to_csv(summary_dir / f"{family}_best.csv", index=False)
        invalid_frame = frame[frame.state == "invalid"].drop(columns=["config"], errors="ignore")
        invalid_frame.to_csv(summary_dir / f"{family}_invalid_trials.csv", index=False)
    if stage == "backbone":
        frame = pd.DataFrame(records)
        means = frame.groupby("trial", as_index=False).rmse.mean().sort_values("rmse")
        best_trial = int(means.iloc[0].trial)
        best_config_path = frame[frame.trial == best_trial].iloc[0].config_path
        best_config = load_config(best_config_path)
        payload = {"selection_metric": "mean_validation_rmse_across_directions", "backbone": {key: best_config["model"][key] for key in ("patch_size", "hidden_dim", "num_layers", "num_heads", "ff_dim", "dropout")}}
        (summary_dir / "selected_backbone.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return full_path


def _primary_metric_split(stage: str, evaluate_splits: Iterable[str]) -> str:
    splits = tuple(evaluate_splits)
    if not splits:
        raise ValueError("A campaign row must define at least one evaluation split.")
    selection_stages = {"preflight", "backbone", "matched_tuning", "optimized_tuning"}
    preferred = "val" if stage in selection_stages else "test"
    if preferred in splits:
        return preferred
    return splits[0]


def _audit_stage_design(stage: str, records: list[dict[str, Any]]) -> None:
    frame = pd.DataFrame(records)
    complete = frame[frame.state == "complete"].copy()
    if stage == "backbone":
        counts = complete.groupby("direction").size()
        if set(counts.tolist()) != {48}:
            raise RuntimeError(f"Backbone budget mismatch: {counts.to_dict()}")
    if stage in {"matched_tuning", "optimized_tuning"}:
        expected = 12 if stage == "matched_tuning" else 48
        attempted = frame.groupby(["model", "direction"]).size()
        if not (attempted == expected).all():
            raise RuntimeError(
                f"Unequal attempted tuning budget in {stage}: "
                f"{attempted[attempted != expected].to_dict()}"
            )
        completed = complete.groupby(["model", "direction"]).size().reindex(attempted.index, fill_value=0)
        if (completed == 0).any():
            raise RuntimeError(
                f"No stable completed tuning trial in {stage}: "
                f"{completed[completed == 0].to_dict()}"
            )
    if stage == "fp_only_stability":
        if len(complete) != len(DIRECTIONS) * len(SEEDS):
            raise RuntimeError(
                f"Expected {len(DIRECTIONS) * len(SEEDS)} complete FP-only stability runs, found {len(complete)}."
            )
        for (model, direction), group in complete.groupby(["model", "direction"]):
            if model != "fp_only" or sorted(group.seed.astype(int).tolist()) != list(SEEDS):
                raise RuntimeError(f"FP-only stability seed set mismatch for {model}/{direction}")
            for _, row in group.iterrows():
                cfg = row["config"]
                if cfg["train"].get("precision") != "fp32":
                    raise RuntimeError("FP-only stability confirmation must use FP32.")
                if row.get("termination_reason") not in {"validation_patience", "maximum_epochs"}:
                    raise RuntimeError(
                        "FP-only stability confirmation did not terminate normally: "
                        f"{direction}/seed_{row['seed']} reason={row.get('termination_reason')!r}"
                    )
        return
    if stage != "matched_final":
        return
    for (model, direction), group in complete.groupby(["model", "direction"]):
        if sorted(group.seed.astype(int).tolist()) != list(SEEDS):
            raise RuntimeError(f"Matched seed set mismatch for {model}/{direction}")
    ordinary = complete[complete.model != "capacity_st"]
    protocol_invariants = set()
    backbone_invariants = set()
    for _, row in complete.iterrows():
        cfg = row["config"]
        protocol_invariants.add(
            (
                canonical_hash(cfg["loss"]),
                cfg["train"]["physical_batch_size"],
                cfg["train"]["effective_batch_size"],
                cfg["train"]["precision"],
            )
        )
    if len(protocol_invariants) != 1:
        raise RuntimeError("Matched-final loss, batch, or precision invariants differ across models.")
    for _, row in ordinary.iterrows():
        cfg = row["config"]
        backbone = {key: cfg["model"].get(key) for key in ("patch_size", "hidden_dim", "num_layers", "num_heads", "ff_dim", "dropout")}
        backbone_invariants.add(canonical_hash(backbone))
    if len(backbone_invariants) != 1:
        raise RuntimeError("Matched-final backbone invariants differ across non-capacity controls.")
    parameter_table = complete.groupby("model").trainable_parameters.first() if "trainable_parameters" in complete else None
    if parameter_table is not None and {"capacity_st", "smiles_cross_st"}.issubset(parameter_table.index):
        difference = abs(parameter_table.capacity_st - parameter_table.smiles_cross_st) / parameter_table.smiles_cross_st
        if difference > 0.05:
            raise RuntimeError(f"Capacity-matched ST differs from SMILESCross-ST by {difference:.2%}.")


def _audit_seed_predictions(rows: list[dict[str, Any]], *, allow_partial: bool) -> list[dict[str, Any]]:
    """Reject silently duplicated final predictions across nominally different seeds."""

    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        key = tuple(
            row.get(field)
            for field in ("model", "direction", "subgroup")
        )
        grouped.setdefault(key, []).append(row)
    audit_rows: list[dict[str, Any]] = []
    for key, group in grouped.items():
        if len({int(row["seed"]) for row in group}) < 2:
            continue
        seen: dict[str, int] = {}
        predictions: list[np.ndarray] = []
        for row in group:
            path = Path(row["output_dir"]) / "eval_test" / "pred.npy"
            if not path.exists():
                if allow_partial:
                    continue
                raise RuntimeError(f"Missing prediction array required for seed audit: {path}")
            digest = sha256_file(path)
            if digest in seen:
                raise RuntimeError(
                    f"Seed-invariant predictions detected for {key}: seeds {seen[digest]} and {row['seed']}"
                )
            seen[digest] = int(row["seed"])
            predictions.append(np.load(path, mmap_mode="r"))
        report = assess_seed_diversity(predictions)
        audit_rows.append(
            {
                "model": key[0],
                "direction": key[1],
                "subgroup": key[2],
                "seeds": sorted(int(row["seed"]) for row in group),
                **report,
            }
        )
        if not report["passed"]:
            raise RuntimeError(f"Numerically seed-invariant predictions detected for {key}: {report}")
    return audit_rows


def _select_preflight_protocol(
    records: list[dict[str, Any]], destination: Path, campaign: dict[str, Any]
) -> None:
    completed = [row for row in records if row.get("state") == "complete" and "rmse" in row]
    if not completed:
        raise RuntimeError("No successful preflight runs were available for protocol selection.")
    frame = pd.DataFrame(completed)

    precision_frame = frame[frame.subgroup == "precision"].copy()
    precision_frame["precision"] = precision_frame.config.map(lambda cfg: cfg["train"]["precision"])
    precision_means = precision_frame.groupby("precision").rmse.mean()
    precision = "fp32"
    if "bf16" in precision_means and "fp32" in precision_means:
        bf16_rows = precision_frame[precision_frame.precision == "bf16"]
        expected = 3 * len(DIRECTIONS) * 3
        paired_precision = precision_frame.pivot_table(
            index=["model", "direction", "seed"], columns="precision", values="rmse"
        ).dropna()
        paired_ratio = paired_precision["bf16"] / paired_precision["fp32"]
        if (
            len(bf16_rows) == expected
            and len(paired_ratio) == expected
            and precision_means["bf16"] <= 1.01 * precision_means["fp32"]
            and float(paired_ratio.groupby(level=[0, 1]).mean().max()) <= 1.01
        ):
            precision = "bf16"

    effective_frame = frame[frame.subgroup == "effective_batch"].copy()
    effective_frame["effective_batch_size"] = effective_frame.config.map(
        lambda cfg: cfg["train"]["effective_batch_size"]
    )
    effective_pivot = effective_frame.pivot(
        index=["model", "direction", "seed"], columns="effective_batch_size", values="rmse"
    ).sort_index(axis=1)
    expected_effective_rows = 3 * len(DIRECTIONS) * 3
    if len(effective_pivot) != expected_effective_rows or effective_pivot.isna().any().any():
        raise RuntimeError(
            "Effective-batch selection requires complete paired results for three models, "
            "two directions, three seeds, and every candidate batch."
        )
    effective_means = effective_pivot.mean(axis=0)
    effective_batch = int(effective_means.idxmin())
    selected_values = effective_pivot[effective_batch]
    effective_batch_audit = {}
    for candidate in effective_pivot.columns:
        relative = effective_pivot[candidate] / selected_values - 1.0
        effective_batch_audit[str(int(candidate))] = {
            "mean_validation_rmse": float(effective_means[candidate]),
            "mean_relative_rmse_change_vs_selected": float(relative.mean()),
            "worse_paired_comparisons": int((relative > 0).sum()),
            "paired_comparisons": int(len(relative)),
        }

    micro = frame[frame.subgroup == "microbatch"].copy()
    micro["precision"] = micro.config.map(lambda cfg: cfg["train"]["precision"])
    micro["physical_batch_size"] = micro.config.map(lambda cfg: cfg["train"]["physical_batch_size"])
    memory_column = (
        "peak_gpu_memory_reserved_bytes"
        if "peak_gpu_memory_reserved_bytes" in micro and micro.peak_gpu_memory_reserved_bytes.notna().any()
        else "peak_gpu_memory_bytes"
    )
    micro["memory_fraction_of_40gb"] = micro[memory_column] / float(40 * 1024**3)
    micro_stats = (
        micro[micro.precision == precision]
        .groupby("physical_batch_size")
        .agg(completed=("rmse", "count"), maximum_memory_fraction=("memory_fraction_of_40gb", "max"))
    )
    safe_batches = micro_stats[
        (micro_stats.completed == 4) & (micro_stats.maximum_memory_fraction <= 0.80)
    ].index
    physical_candidates = [int(value) for value in safe_batches if int(value) <= effective_batch]
    if not physical_candidates:
        raise RuntimeError(
            f"No physical microbatch at or below effective batch {effective_batch} passed the memory gate."
        )
    physical_batch = max(physical_candidates)

    loss_frame = frame[frame.subgroup == "loss"].copy()
    loss_frame["loss_name"] = loss_frame.config.map(lambda cfg: cfg["metadata"].get("loss_name", "composite"))
    # Older generated preflight configs may not carry the metadata field; infer from coefficients.
    loss_frame["loss_name"] = loss_frame.config.map(lambda cfg: identify_loss(cfg["loss"]))
    loss_counts = loss_frame.groupby("loss_name").size()
    if set(loss_counts.to_dict().values()) != {expected_effective_rows}:
        raise RuntimeError(f"Loss selection is incomplete: {loss_counts.to_dict()}")
    loss_name = str(loss_frame.groupby("loss_name").rmse.mean().idxmin())
    payload = {
        "precision": precision,
        "physical_batch_size": physical_batch,
        "effective_batch_size": effective_batch,
        "loss_name": loss_name,
        "selection_rules": {
            "bf16_validation_tolerance": 0.01,
            "minimum_gpu_memory_headroom": 0.20,
            "effective_batch_rule": "minimum mean validation RMSE across complete paired model-direction-seed comparisons",
            "physical_batch_rule": "largest memory-safe microbatch not exceeding the selected effective batch",
        },
        "effective_batch_audit": effective_batch_audit,
    }
    destination.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def identify_loss(config: dict[str, float]) -> str:
    if config.get("cdf_weight", 0.0) or config.get("derivative_weight", 0.0) or config.get("smoothness_weight", 0.0):
        return "composite"
    if config.get("cosine_weight", 0.0):
        return "mse_cosine"
    return "mse"


def read_manifest(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def submit_stage(stage: str, campaign_config: str | Path, dry_run: bool = False) -> str:
    campaign = load_config(campaign_config)
    parts_path = campaign_paths(campaign)["slurm"] / f"{stage}_parts.json"
    if not parts_path.exists():
        raise FileNotFoundError(f"Generate the stage first: {parts_path}")
    parts = json.loads(parts_path.read_text(encoding="utf-8"))["parts"]
    manifest = campaign_paths(campaign)["manifests"] / f"{stage}.jsonl"
    rows = read_manifest(manifest)
    if sum(int(part["count"]) for part in parts) != len(rows):
        raise RuntimeError("Slurm chunk/manifest job-count mismatch.")
    commands = [f"sbatch --parsable {part['path']}" for part in parts]
    if dry_run:
        return "\n".join(commands)
    job_ids = [subprocess.check_output(["sbatch", "--parsable", str(part["path"])], text=True).strip() for part in parts]
    return ",".join(job_ids)


def resubmit_stage(stage: str, campaign_config: str | Path, dry_run: bool = False) -> str:
    campaign = load_config(campaign_config)
    paths = campaign_paths(campaign)
    original = paths["manifests"] / f"{stage}.jsonl"
    rows = read_manifest(original)
    incomplete = []
    recovered = 0
    invalid = 0
    for row in rows:
        status_path = Path(row["output_dir"]) / "status.json"
        status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
        expected_hash = canonical_hash(load_config(row["config_path"]))
        metrics_complete = all(
            (Path(row["output_dir"]) / f"eval_{split}" / "metrics.json").exists()
            for split in row["evaluate_splits"]
        )
        needs_resubmission = (
            status.get("state") != "complete"
            or status.get("config_sha256") != expected_hash
            or not metrics_complete
        )
        if not needs_resubmission:
            continue
        if _invalid_tuning_trial(row, expected_hash) is not None:
            invalid += 1
            continue
        checkpoint_audit = None
        if stage in {"matched_tuning", "optimized_tuning"} and status.get("state") == "failed":
            checkpoint_audit = _audit_best_checkpoint(row, expected_hash)
        if checkpoint_audit is not None and checkpoint_audit["stability"].get("passed"):
            incomplete.append(
                {
                    **row,
                    "operation": "evaluate_existing",
                    "checkpoint": checkpoint_audit["checkpoint"],
                    "recovery_reason": "stable_best_checkpoint_after_failed_training",
                }
            )
            recovered += 1
            continue
        if checkpoint_audit is not None:
            invalid += 1
            if not dry_run:
                marker = {
                    "state": "invalid",
                    "job_id": row["job_id"],
                    "config_sha256": expected_hash,
                    "reason": "best_checkpoint_failed_prediction_stability_gate",
                    "original_exception_type": status.get("exception_type"),
                    "original_message": status.get("message"),
                    "checkpoint": checkpoint_audit["checkpoint"],
                    "checkpoint_stability": checkpoint_audit["stability"],
                }
                marker_path = Path(row["output_dir"]) / "invalid_trial.json"
                marker_path.write_text(json.dumps(marker, indent=2) + "\n", encoding="utf-8")
            continue
        incomplete.append(row)
    if not incomplete:
        return f"No rows require resubmission for {stage}; invalid tuning trials={invalid}."
    attempt = len(list(paths["manifests"].glob(f"{stage}_resubmit_*.jsonl"))) + 1
    label = f"{stage}_resubmit_{attempt:03d}"
    manifest = paths["manifests"] / f"{label}.jsonl"
    with manifest.open("w", encoding="utf-8") as handle:
        for row in incomplete:
            handle.write(
                json.dumps(
                    {**row, "resubmission_index": attempt, "resubmission_of": row["job_id"]}, sort_keys=True
                )
                + "\n"
            )
    scripts = write_slurm_bundle(label, manifest, len(incomplete), campaign)
    commands = [f"sbatch --parsable {path}" for path in scripts]
    if dry_run:
        summary = f"rows={len(incomplete)} checkpoint_recoveries={recovered} invalid_trials={invalid}"
        return summary + "\n" + "\n".join(commands)
    job_ids = [
        subprocess.check_output(["sbatch", "--parsable", str(path)], text=True).strip() for path in scripts
    ]
    return (
        f"Resubmitted {len(incomplete)} rows as {label} "
        f"(checkpoint recoveries={recovered}, invalid tuning trials={invalid}): "
        + ",".join(job_ids)
    )


def _invalid_tuning_trial(row: dict[str, Any], expected_hash: str) -> dict[str, Any] | None:
    if row.get("stage") not in {"matched_tuning", "optimized_tuning"}:
        return None
    marker_path = Path(row["output_dir"]) / "invalid_trial.json"
    if not marker_path.exists():
        return None
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    if marker.get("state") != "invalid" or marker.get("config_sha256") != expected_hash:
        return None
    return marker


def _audit_best_checkpoint(row: dict[str, Any], expected_hash: str) -> dict[str, Any] | None:
    checkpoint = Path(row["output_dir"]) / "best.pt"
    if not checkpoint.exists():
        return None
    try:
        import torch

        try:
            payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        except TypeError:
            payload = torch.load(checkpoint, map_location="cpu")
    except Exception:
        return None
    if canonical_hash(payload.get("config")) != expected_hash:
        return None
    stability = payload.get("stability")
    if not isinstance(stability, dict) or "passed" not in stability:
        return None
    return {"checkpoint": str(checkpoint), "stability": stability}


def selected_model_config(campaign: dict[str, Any], model: str, direction: str) -> dict[str, Any]:
    table = Path(campaign["campaign"].get("output_root", "outputs")) / "tuning" / "optimized_best.csv"
    frame = pd.read_csv(table)
    row = frame[(frame.model == model) & (frame.direction == direction)]
    if len(row) != 1:
        raise RuntimeError(f"No unique optimized selection for {model}/{direction}")
    return load_config(row.iloc[0].config_path)


def carry_forward_models(campaign: dict[str, Any]) -> dict[str, str]:
    path = Path(campaign["campaign"].get("output_root", "outputs")) / "analyses" / "carry_forward_models.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Create {path} after final analysis with keys {CARRY_FORWARD_ROLES}; selection must use validation results."
        )
    selected = json.loads(path.read_text(encoding="utf-8"))
    missing = set(CARRY_FORWARD_ROLES) - set(selected)
    if missing:
        raise ValueError(f"Missing carry-forward roles: {sorted(missing)}")
    return {key: str(selected[key]) for key in CARRY_FORWARD_ROLES}


def default_noise_augmentation() -> dict[str, Any]:
    return {
        "enabled": True,
        "clean_probability": 0.2,
        "additive_noise_std_max": 0.05,
        "baseline_drift_max": 0.10,
        "mask_window_width_cm1": [100.0, 500.0],
        "peak_dropout_fraction_max": 0.20,
        "peak_dropout_threshold": 0.25,
        "resolution_strides": [1, 2, 4],
        "clip": True,
    }


def matched_estimands() -> dict[str, str]:
    return {
        "composition": "formula_cross_st - null_cross_st",
        "connectivity": "string_cross - formula_cross_st",
        "fusion": "cross_attention - pooled_token",
        "capacity": "capacity_st - st",
        "architecture_only": "null_cross_st - capacity_st",
        "source_spectrum": "conditioned - structure_only",
    }
