from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("rdkit")

from spectra_translator.assets import build_assets


def write_csv(root: Path, relative: str, rows: list[dict]) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def test_all_publication_assets_build_from_machine_readable_results(tmp_path):
    directions = ("ir_to_raman", "raman_to_ir")
    write_csv(
        tmp_path,
        "analyses/frequency_scaffold/frequency_scaffold_baselines.csv",
        [
            {"direction": direction, "baseline": name, "rmse": value}
            for direction in directions
            for name, value in (
                ("copy_source", 0.30),
                ("unit_peak_positions", 0.25),
                ("frequency_conditioned_peak_intensity", 0.20),
            )
        ],
    )
    write_csv(
        tmp_path,
        "publication_assets/supplementary_data/source_structure_pathway_decomposition.csv",
        [
            {
                "direction": direction,
                "model": model,
                "evaluation": "normal_test_input",
                "rmse_mean": 0.19 - index * 0.01,
            }
            for direction in directions
            for index, model in enumerate(
                ("peak_mask_st", "fp_only", "st", "formula_cross_st", "fp_st", "smiles_cross_st")
            )
        ]
        + [
            {
                "direction": direction,
                "model": "smiles_cross_st",
                "evaluation": "source_zero_inference",
                "rmse_mean": 0.28,
            }
            for direction in directions
        ],
    )
    write_csv(
        tmp_path,
        "analyses/information_effects/paired_effects.csv",
        [
            {
                "direction": direction,
                "metric": "rmse",
                "estimand": estimand,
                "mean_effect": value,
                "ci95_low": value - 0.005,
                "ci95_high": value + 0.005,
            }
            for direction in directions
            for estimand, value in (("composition", 0.01), ("smiles_connectivity", 0.025))
        ],
    )
    write_csv(
        tmp_path,
        "publication_assets/supplementary_data/paired_molecular_information_effects.csv",
        [
            {
                "direction": direction,
                "metric": "rmse",
                "estimand": estimand,
                "mean_effect": value,
                "ci95_low": value - 0.005,
                "ci95_high": value + 0.005,
            }
            for direction in directions
            for estimand, value in (("composition", 0.01), ("smiles_connectivity", 0.025))
        ],
    )
    write_csv(
        tmp_path,
        "analyses/chemical_resolution/chemical_slice_effects.csv",
        [
            {
                "direction": direction,
                "model": model,
                "slice": slice_name,
                "value": value,
                "mean_rmse_gain_vs_st": 0.01 if value else -0.002,
            }
            for direction in directions
            for model in ("fp_st", "smiles_cross_st", "selfies_cross_st")
            for slice_name in ("approximately_centrosymmetric", "has_ring", "has_aromatic_atom")
            for value in (False, True)
        ],
    )
    write_csv(
        tmp_path,
        "analyses/chemical_resolution/continuous_chemical_effects.csv",
        [
            {
                "direction": direction,
                "model": "smiles_cross_st",
                "descriptor": descriptor,
                "quantile_bin": bin_index,
                "descriptor_mean": float(bin_index) / 4,
                "mean_rmse_gain_vs_st": 0.002 + 0.003 * bin_index,
            }
            for direction in directions
            for descriptor in ("target_only_peak_fraction", "target_spectral_entropy")
            for bin_index in range(4)
        ],
    )
    ranking = [
        {
            "model": model,
            "direction": direction,
            "n_queries": 100,
            "top1_accuracy": 0.25 + 0.1 * index,
            "mean_reciprocal_rank": 0.5,
            "normalized_rank": 0.2,
            "top5_accuracy": 0.8,
        }
        for direction in directions
        for index, model in enumerate(("formula_cross_st", "fp_st", "smiles_cross_st"))
    ]
    write_csv(tmp_path, "analyses/candidate_ranking/candidate_ranking_summary.csv", ranking)
    write_csv(tmp_path, "publication_assets/supplementary_data/same_formula_candidate_ranking.csv", ranking)
    write_csv(
        tmp_path,
        "analyses/candidate_ranking/candidate_ranks.csv.gz",
        [
            {
                "model": "smiles_cross_st",
                "direction": "ir_to_raman",
                "seed": 42,
                "formula": formula,
                "n_candidates": n_candidates,
                "rank": 1,
            }
            for formula, n_candidates in (("C2H6O", 2), ("C3H6O", 5), ("C4H8O", 9))
        ],
    )
    example_dir = tmp_path / "analyses/candidate_ranking"
    frequency = np.linspace(500, 4000, 32)
    source = np.exp(-((frequency - 1200) / 100) ** 2)
    target = np.exp(-((frequency - 1800) / 140) ** 2)
    np.savez_compressed(
        example_dir / "candidate_example_ir_to_raman.npz",
        formula=np.asarray("C2H6O"),
        candidate_smiles=np.asarray(["CCO", "COC"], dtype=object),
        scores=np.asarray([0.02, 0.05]),
        true_candidate=np.asarray(0),
        frequency=frequency,
        source=source,
        target=target,
        predictions=np.stack([target * 0.98, target * 0.8]),
        comparison_models=np.asarray(["st", "fp_st", "smiles_cross_st"], dtype=object),
        comparison_predictions=np.stack([target * 0.75, target * 0.9, target * 0.98]),
    )
    generalization = [
        {
            "split": split,
            "direction": direction,
            "model": model,
            "mean_effect": effect,
            "ci95_low": effect - 0.005,
            "ci95_high": effect + 0.005,
        }
        for split in ("bemis_murcko_scaffold", "alcohol_holdout")
        for direction in directions
        for model, effect in (("fp_st", 0.02), ("smiles_cross_st", -0.01))
    ]
    write_csv(tmp_path, "analyses/generalization/paired_rmse_effects.csv", generalization)
    write_csv(
        tmp_path,
        "analyses/generalization/scaffold_cluster_bootstrap_effects.csv",
        [
            {
                **row,
                "n_groups": 10,
                "n_seeds": 5,
                "resampling_unit": "training seed and complete Bemis-Murcko scaffold",
            }
            for row in generalization
            if row["split"] == "bemis_murcko_scaffold"
        ],
    )
    write_csv(
        tmp_path,
        "analyses/generalization/targeted_holdout_summary.csv",
        [
            {
                "model": model,
                "direction": direction,
                "unweighted_mean_effect": effect,
                "split_bootstrap_ci95_low": effect - 0.005,
                "split_bootstrap_ci95_high": effect + 0.005,
                "positive_holdout_count": 14,
                "n_targeted_holdouts": 24,
            }
            for direction in directions
            for model, effect in (("fp_st", 0.02), ("smiles_cross_st", -0.01))
        ],
    )
    write_csv(
        tmp_path,
        "publication_assets/supplementary_data/scaffold_cluster_bootstrap_effects.csv",
        [row for row in generalization if row["split"] == "bemis_murcko_scaffold"],
    )
    robustness = [
        {
            "profile": profile,
            "direction": direction,
            "model": model,
            "mean_effect": effect,
            "ci95_low": effect - 0.005,
            "ci95_high": effect + 0.005,
        }
        for profile in ("clean", "gaussian_0.05")
        for direction in directions
        for model, effect in (("st", 0.01), ("fp_st", 0.02))
    ]
    write_csv(tmp_path, "analyses/robustness/augmentation_effects.csv", robustness)
    write_csv(tmp_path, "publication_assets/supplementary_data/source_corruption_effects.csv", robustness)
    write_csv(
        tmp_path,
        "analyses/robustness/corruption_family_effects.csv",
        [
            {
                "effect": effect,
                "model": model,
                "direction": direction,
                "family": family,
                "mean_effect": 0.015,
                "ci95_low": 0.010,
                "ci95_high": 0.020,
            }
            for effect in ("augmentation", "molecular_prior")
            for model in (("st", "smiles_cross_st") if effect == "augmentation" else ("smiles_cross_st",))
            for direction in directions
            for family in ("all_corrupted", "gaussian", "shift")
        ],
    )
    write_csv(
        tmp_path,
        "analyses/robustness/profile_metrics.csv",
        [
            {
                "profile": profile,
                "training_mode": "augmented",
                "direction": direction,
                "model": model,
                "seed": seed,
                "rmse": 0.2,
            }
            for profile in ("clean", "gaussian_0.05", "shift_1")
            for direction in directions
            for model in ("st", "smiles_cross_st")
            for seed in (42, 43, 44, 45, 46)
        ],
    )
    write_csv(
        tmp_path,
        "analyses/fingerprint_sensitivity/controlled_radius_bits.csv",
        [
            {"direction": direction, "radius": radius, "n_bits": bits, "rmse_mean": 0.2 - radius * 0.01}
            for direction in directions
            for radius in (1, 2, 3)
            for bits in (1024, 2048, 4096)
        ],
    )
    write_csv(
        tmp_path,
        "analyses/valid_strings/valid_enumeration_summary.csv",
        [
            {
                "model": model,
                "direction": direction,
                "canonical_rmse_mean": 0.025,
                "randomized_rmse_mean": 0.030,
                "mean_degradation": 0.005,
            }
            for direction in directions
            for model in ("smiles_cross_st", "selfies_cross_st")
        ],
    )
    compute = [
        {
            "model": model,
            "direction": direction,
            "trainable_parameters": 1_000_000 + index * 100_000,
            "training_seconds_mean": 100 + index * 10,
        }
        for direction in directions
        for index, model in enumerate(("st", "fp_st", "smiles_cross_st"))
    ]
    write_csv(tmp_path, "publication_assets/supplementary_data/model_size_and_compute.csv", compute)
    write_csv(
        tmp_path,
        "analyses/practical_context/optimized_paired_effects_vs_st.csv",
        [
            {
                "model": model,
                "direction": direction,
                "mean_effect": 0.01,
                "ci95_low": 0.005,
                "ci95_high": 0.015,
            }
            for direction in directions
            for model in ("fp_st", "smiles_cross_st")
        ],
    )
    write_csv(
        tmp_path,
        "analyses/practical_context/optimized_seed_metrics.csv",
        [
            {"model": model, "direction": direction, "seed": seed, "rmse": 0.2 + 0.001 * seed}
            for direction in directions
            for model in ("st", "fp_st", "smiles_cross_st")
            for seed in (42, 43, 44, 45, 46)
        ],
    )
    write_csv(
        tmp_path,
        "analyses/hyperparameter_search/optimized_tuning.csv",
        [
            {"model": model, "direction": direction, "trial": trial, "validation_rmse": 0.2 + trial * 0.001}
            for direction in directions
            for model in ("st", "fp_st", "smiles_cross_st")
            for trial in range(4)
        ],
    )
    for model in ("smiles_cross_st", "selfies_cross_st"):
        for direction in directions:
            path = tmp_path / "analyses/attention" / model / direction / "seed_42_attention.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                path,
                sample_rows=np.asarray([0, 1]),
                token_mask=np.ones((2, 5), dtype=np.float32),
                averaged_attention=np.ones((2, 7, 5), dtype=np.float32) / 5,
                token_labels=np.asarray([["<cls>", "C", "C", "O", "<pad>"]] * 2, dtype=object),
            )

    representative_dir = tmp_path / "analyses/representative_performance"
    representative_dir.mkdir(parents=True, exist_ok=True)
    frequency = np.linspace(500, 4000, 32)
    np.savez_compressed(
        representative_dir / "representative_spectra.npz",
        ir_to_raman_frequency=frequency,
        ir_to_raman_source=np.sin(np.linspace(0, 4 * np.pi, 32)) ** 2,
        ir_to_raman_target=np.cos(np.linspace(0, 4 * np.pi, 32)) ** 2,
        ir_to_raman_prediction=np.cos(np.linspace(0, 4 * np.pi, 32)) ** 2 * 0.95,
        ir_to_raman_model=np.asarray("selfies_cross_st"),
        raman_to_ir_frequency=frequency,
        raman_to_ir_source=np.cos(np.linspace(0, 4 * np.pi, 32)) ** 2,
        raman_to_ir_target=np.sin(np.linspace(0, 4 * np.pi, 32)) ** 2,
        raman_to_ir_prediction=np.sin(np.linspace(0, 4 * np.pi, 32)) ** 2 * 0.94,
        raman_to_ir_model=np.asarray("fp_st"),
    )
    write_csv(
        tmp_path,
        "analyses/representative_performance/representative_selection.csv",
        [
            {
                "direction": direction,
                "model": "selfies_cross_st" if direction == "ir_to_raman" else "fp_st",
                "representative_seed": 44,
                "formula": "C2H6O",
                "selected_seed_rmse": 0.025,
            }
            for direction in directions
        ],
    )
    write_csv(
        tmp_path,
        "analyses/representative_performance/per_molecule_error_distributions.csv.gz",
        [
            {
                "direction": direction,
                "model": "selfies_cross_st" if direction == "ir_to_raman" else "fp_st",
                "sample_row": index,
                "five_seed_mean_rmse": 0.01 + 0.001 * index,
            }
            for direction in directions
            for index in range(100)
        ],
    )

    write_csv(
        tmp_path,
        "analyses/information_effects/per_sample_metrics.csv.gz",
        [
            {"model": model, "direction": direction, "seed": seed, "sample_row": row, "rmse": error + 0.0001 * row}
            for model, error in (("st", 0.03), ("selfies_cross_st", 0.025), ("smiles_cross_st", 0.026))
            for direction in directions
            for seed in (42, 43)
            for row in range(16)
        ],
    )
    write_csv(
        tmp_path,
        "analyses/chemical_resolution/per_molecule_chemical_effects.csv.gz",
        [
            {
                "sample_row": row,
                "direction": direction,
                "heteroatoms": row // 4,
                "target_only_peak_fraction": row / 16,
                "target_spectral_entropy": 3 + row / 16,
                "has_aromatic_atom": row % 2 == 0,
                "has_nitrile": row % 3 == 0,
                "is_halogenated": row % 4 == 0,
                "has_ring": row % 5 < 3,
                "has_carbonyl": row % 2 == 1,
                "has_amine": row % 3 == 1,
                "model": model,
                "approximately_centrosymmetric": row < 6,
                "rmse_gain_vs_st": 0.004 + 0.0001 * row,
            }
            for model in ("fp_st", "smiles_cross_st", "selfies_cross_st")
            for direction in directions
            for row in range(16)
        ],
    )
    outputs = build_assets({"output_root": str(tmp_path)})
    assert len([path for path in outputs if path.suffix == ".png"]) == 19
    assert all(path.exists() and path.stat().st_size > 0 for path in outputs)
