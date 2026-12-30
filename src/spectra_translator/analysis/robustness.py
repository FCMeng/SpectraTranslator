from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from spectra_translator.analysis.common import analysis_dirs, run_rows
from spectra_translator.analysis.statistics import paired_bootstrap
from spectra_translator.metrics import full_spectrum_metrics_per_sample


def corruption_profiles() -> list[dict[str, Any]]:
    profiles: list[dict[str, Any]] = []
    for sigma in (0.01, 0.025, 0.05, 0.075, 0.10):
        profiles.append(profile(f"gaussian_{sigma:g}", "gaussian", {"name": "additive_gaussian_noise", "sigma": sigma}))
    families = {
        "baseline": [
            {"name": "baseline_drift", "amplitude": value, "degree": 2} for value in (0.02, 0.05, 0.10, 0.20)
        ],
        "shift": [
            {"name": "wavenumber_jitter", "max_shift_cm1": value} for value in (5.0, 10.0, 20.0, 40.0)
        ],
        "resolution": [
            {"name": "resolution_change", "fwhm_cm1": value} for value in (10.0, 25.0, 50.0, 100.0)
        ],
        "spikes": [
            {"name": "spike_artifacts", "num_spikes": value, "amplitude_range": [0.05, 0.20]}
            for value in (1, 3, 5, 10)
        ],
        "missing_window": [
            {"name": "missing_windows", "num_windows": 1, "width_cm1": value}
            for value in (50.0, 100.0, 250.0, 500.0)
        ],
    }
    for family, steps in families.items():
        for index, step in enumerate(steps, start=1):
            profiles.append(profile(f"{family}_{index}", family, step))
    if len(profiles) != 25:
        raise AssertionError(f"Expected 25 corruption profiles, got {len(profiles)}")
    return profiles


def profile(name: str, family: str, step: dict[str, Any]) -> dict[str, Any]:
    return {"name": name, "family": family, "config": {"enabled": True, "corruptions": [step], "clip": True}}


def analyze_robustness(config: dict[str, Any]) -> list[Path]:
    rows = run_rows(config, "robustness_evaluation")
    analysis_dir, tables_dir = analysis_dirs(config, "robustness")
    metric_rows = []
    sample_metrics: dict[str, np.ndarray] = {}
    for row in rows:
        eval_dir = Path(row["output_dir"]) / "eval_test"
        metrics = json.loads((eval_dir / "metrics.json").read_text(encoding="utf-8"))
        pred = np.load(eval_dir / "pred.npy")
        target = np.load(eval_dir / "target.npy")
        metric_rows.append(
            {
                "model": row["model"],
                "direction": row["direction"],
                "seed": row["seed"],
                "training_mode": row["training_mode"],
                "profile": row["profile"],
                "family": row["family"],
                **metrics,
            }
        )
        per_sample = full_spectrum_metrics_per_sample(pred, target)["rmse"]
        key = "__".join(
            [row["model"], row["direction"], str(row["seed"]), row["training_mode"], row["profile"]]
        )
        sample_metrics[key] = per_sample.astype(np.float32)
    metrics_table = pd.DataFrame(metric_rows)
    metrics_path = analysis_dir / "profile_metrics.csv"
    samples_path = analysis_dir / "per_sample_rmse.npz"
    metrics_table.to_csv(metrics_path, index=False)
    np.savez_compressed(samples_path, **sample_metrics)
    effect_rows = []
    for model in sorted(metrics_table.model.unique()):
        for direction in sorted(metrics_table.direction.unique()):
            for profile_name in sorted(metrics_table.profile.unique()):
                clean_trained = [
                    sample_metrics[f"{model}__{direction}__{seed}__clean__{profile_name}"]
                    for seed in (42, 43, 44, 45, 46)
                ]
                augmented = [
                    sample_metrics[f"{model}__{direction}__{seed}__augmented__{profile_name}"]
                    for seed in (42, 43, 44, 45, 46)
                ]
                result = paired_bootstrap(
                    np.mean(clean_trained, axis=0),
                    np.mean(augmented, axis=0),
                    n_bootstrap=int(config.get("bootstrap_replicates", 5000)),
                    seed=int(config.get("bootstrap_seed", 42)),
                )
                effect_rows.append({"model": model, "direction": direction, "profile": profile_name, **result})
    effects = pd.DataFrame(effect_rows)
    effects_path = analysis_dir / "augmentation_effects.csv"
    publication_path = tables_dir / "source_corruption_effects.csv"
    effects.to_csv(effects_path, index=False)
    effects.to_csv(publication_path, index=False)
    molecular_rows = []
    for training_mode in ("clean", "augmented"):
        for direction in sorted(metrics_table.direction.unique()):
            for model in sorted(value for value in metrics_table.model.unique() if value != "st"):
                for profile_name in sorted(metrics_table.profile.unique()):
                    reference = np.mean(
                        [sample_metrics[f"st__{direction}__{seed}__{training_mode}__{profile_name}"] for seed in (42, 43, 44, 45, 46)],
                        axis=0,
                    )
                    candidate = np.mean(
                        [sample_metrics[f"{model}__{direction}__{seed}__{training_mode}__{profile_name}"] for seed in (42, 43, 44, 45, 46)],
                        axis=0,
                    )
                    result = paired_bootstrap(
                        reference,
                        candidate,
                        n_bootstrap=int(config.get("bootstrap_replicates", 5000)),
                        seed=int(config.get("bootstrap_seed", 42)),
                    )
                    molecular_rows.append(
                        {
                            "model": model,
                            "direction": direction,
                            "training_mode": training_mode,
                            "profile": profile_name,
                            **result,
                        }
                    )
    molecular = pd.DataFrame(molecular_rows)
    molecular_path = analysis_dir / "molecular_prior_effects.csv"
    molecular_publication = tables_dir / "robust_molecular_prior_effects.csv"
    molecular.to_csv(molecular_path, index=False)
    molecular.to_csv(molecular_publication, index=False)

    profile_family = metrics_table[["profile", "family"]].drop_duplicates().set_index("profile").family.to_dict()
    family_rows = []
    family_profiles = {
        family: sorted(profile_name for profile_name, profile_family_name in profile_family.items() if profile_family_name == family)
        for family in sorted(set(profile_family.values()) - {"reference"})
    }
    family_profiles["all_corrupted"] = sorted(name for name in profile_family if name != "clean")
    for family, profile_names in family_profiles.items():
        for model in sorted(metrics_table.model.unique()):
            for direction in sorted(metrics_table.direction.unique()):
                clean_trained = np.mean(
                    [sample_metrics[f"{model}__{direction}__{seed}__clean__{name}"] for seed in (42, 43, 44, 45, 46) for name in profile_names],
                    axis=0,
                )
                augmented = np.mean(
                    [sample_metrics[f"{model}__{direction}__{seed}__augmented__{name}"] for seed in (42, 43, 44, 45, 46) for name in profile_names],
                    axis=0,
                )
                result = paired_bootstrap(
                    clean_trained,
                    augmented,
                    n_bootstrap=int(config.get("bootstrap_replicates", 5000)),
                    seed=int(config.get("bootstrap_seed", 42)),
                )
                family_rows.append(
                    {"effect": "augmentation", "model": model, "direction": direction, "family": family, **result}
                )
                if model != "st":
                    st_augmented = np.mean(
                        [sample_metrics[f"st__{direction}__{seed}__augmented__{name}"] for seed in (42, 43, 44, 45, 46) for name in profile_names],
                        axis=0,
                    )
                    molecular_result = paired_bootstrap(
                        st_augmented,
                        augmented,
                        n_bootstrap=int(config.get("bootstrap_replicates", 5000)),
                        seed=int(config.get("bootstrap_seed", 42)),
                    )
                    family_rows.append(
                        {"effect": "molecular_prior", "model": model, "direction": direction, "family": family, **molecular_result}
                    )
    family_table = pd.DataFrame(family_rows)
    family_path = analysis_dir / "corruption_family_effects.csv"
    family_publication = tables_dir / "corruption_family_effects.csv"
    family_table.to_csv(family_path, index=False)
    family_table.to_csv(family_publication, index=False)
    return [
        metrics_path,
        samples_path,
        effects_path,
        publication_path,
        molecular_path,
        molecular_publication,
        family_path,
        family_publication,
    ]
