from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from spectra_translator.analysis.common import analysis_dirs, per_sample_frame, run_rows
from spectra_translator.config import load_config
from spectra_translator.data.features import require_rdkit
from spectra_translator.data.qme14s import read_qme14s_graphs
from spectra_translator.metrics import detect_distinct_peaks


FUNCTIONAL_GROUPS = {
    "alcohol": "[OX2H]",
    "amine": "[NX3;H2,H1;!$(NC=O)]",
    "carbonyl": "[CX3]=[OX1]",
    "carboxyl": "C(=O)[OX2H1]",
    "ether": "[OD2]([#6])[#6]",
    "nitrile": "[CX2]#N",
}
ATOMIC_MASSES = {
    1: 1.008,
    5: 10.81,
    6: 12.011,
    7: 14.007,
    8: 15.999,
    9: 18.998,
    13: 26.982,
    14: 28.085,
    15: 30.974,
    16: 32.06,
    17: 35.45,
    33: 74.922,
    34: 78.971,
    35: 79.904,
}


def inversion_symmetric(
    atomic_numbers: np.ndarray,
    coordinates: np.ndarray,
    atom_mask: np.ndarray,
    tolerance: float,
) -> bool:
    valid = np.asarray(atom_mask) > 0
    z = np.asarray(atomic_numbers, dtype=int)[valid]
    xyz = np.asarray(coordinates, dtype=float)[valid]
    if not len(z):
        return False
    masses = np.asarray([ATOMIC_MASSES.get(int(value), float(value)) for value in z], dtype=float)
    center = np.average(xyz, axis=0, weights=masses)
    reflected = 2.0 * center - xyz
    for element in np.unique(z):
        original_group = xyz[z == element]
        reflected_group = reflected[z == element]
        distances = np.linalg.norm(reflected_group[:, None, :] - original_group[None, :, :], axis=2)
        row, column = linear_sum_assignment(distances)
        if float(distances[row, column].max(initial=0.0)) > tolerance:
            return False
    return True


def annotate_molecules(
    data: np.lib.npyio.NpzFile,
    indices: np.ndarray,
    tolerances: list[float],
    atom_numbers: list[np.ndarray],
    coordinates: list[np.ndarray],
) -> pd.DataFrame:
    Chem, *_ = require_rdkit()
    from rdkit.Chem import rdMolDescriptors

    patterns = {name: Chem.MolFromSmarts(smarts) for name, smarts in FUNCTIONAL_GROUPS.items()}
    rows = []
    for local_row, index in enumerate(indices):
        smiles = str(data["smiles"][index])
        mol = Chem.MolFromSmiles(smiles)
        elements = [atom.GetSymbol() for atom in mol.GetAtoms()]
        row: dict[str, Any] = {
            "sample_row": local_row,
            "dataset_index": int(index),
            "smiles": smiles,
            "formula": rdMolDescriptors.CalcMolFormula(mol),
            "heavy_atoms": mol.GetNumHeavyAtoms(),
            "heteroatoms": sum(element not in {"C", "H"} for element in elements),
            "has_ring": bool(mol.GetRingInfo().NumRings()),
            "has_aromatic_atom": any(atom.GetIsAromatic() for atom in mol.GetAtoms()),
            "is_halogenated": any(element in {"F", "Cl", "Br", "I"} for element in elements),
        }
        row.update({f"has_{name}": bool(mol.HasSubstructMatch(pattern)) for name, pattern in patterns.items()})
        classifications = [
            inversion_symmetric(
                atom_numbers[local_row],
                coordinates[local_row],
                np.ones(len(atom_numbers[local_row]), dtype=np.float32),
                tol,
            )
            for tol in tolerances
        ]
        row["inversion_tolerance_stable"] = len(set(classifications)) == 1
        row["approximately_centrosymmetric"] = classifications[0] if len(set(classifications)) == 1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def geometry_for_indices(
    data: np.lib.npyio.NpzFile,
    indices: np.ndarray,
    campaign: dict[str, Any],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Return atomic numbers and optimized coordinates aligned to processed dataset indices."""
    atom_z = np.asarray(data["atom_z"])
    coords = np.asarray(data["coords"])
    atom_mask = np.asarray(data["atom_mask"])
    if (
        atom_z.ndim == 2
        and coords.ndim == 3
        and atom_mask.ndim == 2
        and atom_z.shape[0] > int(np.max(indices, initial=-1))
    ):
        numbers = [atom_z[index][atom_mask[index] > 0].astype(np.int64) for index in indices]
        positions = [coords[index][atom_mask[index] > 0].astype(np.float32) for index in indices]
        return numbers, positions

    data_config = load_config(campaign["campaign"]["data_config"])
    metadata_path = Path(data_config["data"]["qme14s_paths"]["metadata"])
    raw_indices = np.asarray(data["raw_indices"], dtype=np.int64)[indices]
    numbers, _, positions = read_qme14s_graphs(metadata_path, raw_indices, include_coords=True)
    if positions is None or len(numbers) != len(indices) or len(positions) != len(indices):
        raise RuntimeError("Could not recover QMe14S geometries for the chemical-resolution analysis.")
    return numbers, positions


def spectral_descriptors(
    source: np.ndarray,
    target: np.ndarray,
    frequency: np.ndarray,
    peak_config: dict[str, Any],
) -> pd.DataFrame:
    rows = []
    for sample_row, (source_row, target_row) in enumerate(zip(source, target)):
        source_peaks = detect_distinct_peaks(
            source_row,
            frequency,
            height=peak_config["height"],
            prominence=peak_config["prominence"],
            min_separation_cm1=peak_config["minimum_separation_cm1"],
        )
        target_peaks = detect_distinct_peaks(
            target_row,
            frequency,
            height=peak_config["height"],
            prominence=peak_config["prominence"],
            min_separation_cm1=peak_config["minimum_separation_cm1"],
        )
        overlap = sum(
            np.any(np.abs(frequency[source_peaks] - frequency[target_index]) <= 20.0) for target_index in target_peaks
        )
        probability = target_row / max(float(target_row.sum()), 1e-12)
        entropy = -float(np.sum(probability[probability > 0] * np.log(probability[probability > 0])))
        rows.append(
            {
                "sample_row": sample_row,
                "source_peak_count": len(source_peaks),
                "target_peak_count": len(target_peaks),
                "peak_overlap_fraction": overlap / max(len(target_peaks), 1),
                "target_only_peak_fraction": 1.0 - overlap / max(len(target_peaks), 1),
                "target_active_bin_fraction": float(np.mean(target_row >= 0.05)),
                "target_spectral_entropy": entropy,
                "target_intensity_concentration": float(np.sort(target_row)[-5:].sum() / max(target_row.sum(), 1e-12)),
            }
        )
    return pd.DataFrame(rows)


def analyze_chemical_resolution(config: dict[str, Any]) -> list[Path]:
    campaign = load_config(config.get("campaign_config", "configs/campaign.yaml"))
    data = np.load(Path(campaign["campaign"]["processed_dir"]) / "dataset.npz", allow_pickle=True)
    test_idx = np.asarray(data["test_idx"], dtype=int)
    tolerances = [
        float(config["symmetry"]["primary_tolerance_angstrom"]),
        *[float(value) for value in config["symmetry"]["sensitivity_tolerances_angstrom"]],
    ]
    atom_numbers, coordinates = geometry_for_indices(data, test_idx, campaign)
    annotations = annotate_molecules(data, test_idx, tolerances, atom_numbers, coordinates)
    rows = run_rows(config, "matched_final")
    metrics = pd.concat([per_sample_frame(row) for row in rows], ignore_index=True)
    analysis_dir, tables_dir = analysis_dirs(config, "chemical_resolution")
    outputs: list[Path] = []
    all_rows = []
    for direction in ("ir_to_raman", "raman_to_ir"):
        source_key, target_key = ("ir", "raman") if direction == "ir_to_raman" else ("raman", "ir")
        descriptors = spectral_descriptors(
            data[source_key][test_idx], data[target_key][test_idx], data["frequency"], config["peak_detection"]
        )
        molecular = annotations.merge(descriptors, on="sample_row")
        st = metrics[(metrics.direction == direction) & (metrics.model == "st")].groupby("sample_row").rmse.mean()
        for model in ("formula_cross_st", "fp_st", "smiles_cross_st", "selfies_cross_st"):
            candidate = metrics[(metrics.direction == direction) & (metrics.model == model)].groupby("sample_row").rmse.mean()
            common = st.index.intersection(candidate.index)
            block = molecular[molecular.sample_row.isin(common)].copy()
            block["direction"] = direction
            block["model"] = model
            block["st_mean_rmse"] = block.sample_row.map(st)
            block["conditioned_mean_rmse"] = block.sample_row.map(candidate)
            block["rmse_gain_vs_st"] = block.st_mean_rmse - block.conditioned_mean_rmse
            block["percentage_rmse_gain_vs_st"] = (
                100.0 * block.rmse_gain_vs_st / block.st_mean_rmse.replace(0.0, np.nan)
            )
            all_rows.append(block)
    detail = pd.concat(all_rows, ignore_index=True)
    detail_path = analysis_dir / "per_molecule_chemical_effects.csv.gz"
    detail.to_csv(detail_path, index=False, compression="gzip")
    outputs.append(detail_path)
    slice_rows = []
    slice_columns = [
        "approximately_centrosymmetric",
        "has_ring",
        "has_aromatic_atom",
        "is_halogenated",
        *[f"has_{name}" for name in FUNCTIONAL_GROUPS],
    ]
    for column in slice_columns:
        for keys, group in detail.dropna(subset=[column]).groupby(["direction", "model", column]):
            direction, model, value = keys
            slice_rows.append(
                {
                    "direction": direction,
                    "model": model,
                    "slice": column,
                    "value": value,
                    "n_molecules": len(group),
                    "st_mean_molecule_rmse": group.st_mean_rmse.mean(),
                    "conditioned_mean_molecule_rmse": group.conditioned_mean_rmse.mean(),
                    "mean_rmse_gain_vs_st": group.rmse_gain_vs_st.mean(),
                    "percentage_rmse_gain_vs_st": (
                        100.0 * group.rmse_gain_vs_st.mean() / group.st_mean_rmse.mean()
                    ),
                    "median_rmse_gain_vs_st": group.rmse_gain_vs_st.median(),
                    "positive_gain_fraction": np.mean(group.rmse_gain_vs_st > 0),
                }
            )
    summary = pd.DataFrame(slice_rows)
    summary_path = analysis_dir / "chemical_slice_effects.csv"
    publication_path = tables_dir / "chemistry_resolved_effects.csv"
    summary.to_csv(summary_path, index=False)
    summary.to_csv(publication_path, index=False)
    outputs.extend([summary_path, publication_path])
    continuous_rows = []
    continuous_columns = (
        "target_only_peak_fraction",
        "target_spectral_entropy",
        "target_active_bin_fraction",
        "target_intensity_concentration",
        "heavy_atoms",
        "heteroatoms",
    )
    for (direction, model), group in detail.groupby(["direction", "model"]):
        for column in continuous_columns:
            finite = group[
                [
                    column,
                    "st_mean_rmse",
                    "conditioned_mean_rmse",
                    "rmse_gain_vs_st",
                ]
            ].dropna().copy()
            if finite.empty:
                continue
            finite["quantile_bin"] = pd.qcut(
                finite[column], q=min(4, finite[column].nunique()), labels=False, duplicates="drop"
            )
            for quantile_bin, block in finite.groupby("quantile_bin"):
                continuous_rows.append(
                    {
                        "direction": direction,
                        "model": model,
                        "descriptor": column,
                        "quantile_bin": int(quantile_bin),
                        "n_molecules": len(block),
                        "descriptor_mean": block[column].mean(),
                        "st_mean_molecule_rmse": block.st_mean_rmse.mean(),
                        "conditioned_mean_molecule_rmse": block.conditioned_mean_rmse.mean(),
                        "mean_rmse_gain_vs_st": block.rmse_gain_vs_st.mean(),
                        "percentage_rmse_gain_vs_st": (
                            100.0 * block.rmse_gain_vs_st.mean() / block.st_mean_rmse.mean()
                        ),
                        "positive_gain_fraction": np.mean(block.rmse_gain_vs_st > 0),
                    }
                )
    continuous = pd.DataFrame(continuous_rows)
    continuous_path = analysis_dir / "continuous_chemical_effects.csv"
    continuous_publication = tables_dir / "spectral_complexity_effects.csv"
    continuous.to_csv(continuous_path, index=False)
    continuous.to_csv(continuous_publication, index=False)
    outputs.extend([continuous_path, continuous_publication])
    return outputs
