from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from spectra_translator.campaign import TARGETED_SPLITS
from spectra_translator.data.features import require_rdkit
from spectra_translator.data.splits import canonical_smiles, make_split
from spectra_translator.provenance import canonical_hash
from spectra_translator.utils import ensure_dir


GROUP_SMARTS = {
    "alcohol_holdout": "[OX2H]",
    "amine_holdout": "[NX3;H2,H1;!$(NC=O)]",
    "carbonyl_holdout": "[CX3]=[OX1]",
    "carboxyl_holdout": "C(=O)[OX2H1]",
    "ether_holdout": "[OD2]([#6])[#6]",
    "nitrile_holdout": "[CX2]#N",
    "aromatic_holdout": "a",
    "ring_holdout": "[R]",
}


def generate_generalization_splits(
    dataset_path: str | Path,
    output_dir: str | Path,
    *,
    seed: int = 42,
    minimum_holdout: int = 500,
) -> pd.DataFrame:
    data = np.load(dataset_path, allow_pickle=True)
    smiles = data["smiles"].astype(str).tolist()
    Chem, *_ = require_rdkit()
    from rdkit.Chem import rdMolDescriptors
    from rdkit.Chem.Scaffolds import MurckoScaffold

    mols = [Chem.MolFromSmiles(value) for value in smiles]
    if any(mol is None for mol in mols):
        raise ValueError("Invalid SMILES encountered while constructing generalization splits.")
    formulas = [rdMolDescriptors.CalcMolFormula(mol) for mol in mols]
    scaffolds = [MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False) for mol in mols]
    splits: dict[str, dict[str, np.ndarray]] = {
        "bemis_murcko_scaffold": make_split(smiles, "scaffold", 0.8, 0.1, 0.1, seed),
        "molecular_formula": grouped_label_split(formulas, 0.8, 0.1, seed),
    }
    holdout_masks: dict[str, np.ndarray] = {}
    for name, smarts in GROUP_SMARTS.items():
        pattern = Chem.MolFromSmarts(smarts)
        mask = np.asarray([mol.HasSubstructMatch(pattern) for mol in mols], dtype=bool)
        splits[name] = holdout_split(mask, smiles, seed, minimum_holdout)
        holdout_masks[name] = mask
    heavy_atoms = np.asarray([mol.GetNumHeavyAtoms() for mol in mols], dtype=int)
    for name, mask in (
        ("size_low_heavy_atoms_le_7", heavy_atoms <= 7),
        ("size_high_heavy_atoms_ge_9", heavy_atoms >= 9),
    ):
        splits[name] = holdout_split(mask, smiles, seed, minimum_holdout)
        holdout_masks[name] = mask
    heteroatom_count = np.asarray(
        [sum(atom.GetSymbol() not in {"C", "H"} for atom in mol.GetAtoms()) for mol in mols], dtype=int
    )
    splits["heteroatom_rich_ge_3_holdout"] = holdout_split(
        heteroatom_count >= 3, smiles, seed, minimum_holdout
    )
    holdout_masks["heteroatom_rich_ge_3_holdout"] = heteroatom_count >= 3
    for element in ("Al", "As", "B", "Br", "Cl", "F", "N", "O", "P", "S", "Se", "Si"):
        mask = np.asarray(
            [any(atom.GetSymbol() == element for atom in mol.GetAtoms()) for mol in mols], dtype=bool
        )
        splits[f"element_{element.lower()}_holdout"] = holdout_split(mask, smiles, seed, minimum_holdout)
        holdout_masks[f"element_{element.lower()}_holdout"] = mask

    missing = set(TARGETED_SPLITS) - set(splits)
    extra = set(splits) - set(TARGETED_SPLITS)
    if missing or extra:
        raise RuntimeError(f"Generalization split definition mismatch; missing={sorted(missing)}, extra={sorted(extra)}")

    output = ensure_dir(output_dir)
    rows: list[dict[str, Any]] = []
    canonical = np.asarray(canonical_smiles(smiles), dtype=object)
    for name in TARGETED_SPLITS:
        split = splits[name]
        path = output / f"{name}.npz"
        np.savez_compressed(path, **{f"{part}_idx": split[part] for part in ("train", "val", "test")})
        row: dict[str, Any] = {
            "split": name,
            "train_size": len(split["train"]),
            "val_size": len(split["val"]),
            "test_size": len(split["test"]),
            "indices_sha256": canonical_hash({part: split[part].tolist() for part in split}),
            "canonical_train_test_overlap": len(set(canonical[split["train"]]) & set(canonical[split["test"]])),
            "train_unique_formulae": len({formulas[int(index)] for index in split["train"]}),
            "val_unique_formulae": len({formulas[int(index)] for index in split["val"]}),
            "test_unique_formulae": len({formulas[int(index)] for index in split["test"]}),
            "train_unique_scaffolds": len({scaffolds[int(index)] for index in split["train"]}),
            "val_unique_scaffolds": len({scaffolds[int(index)] for index in split["val"]}),
            "test_unique_scaffolds": len({scaffolds[int(index)] for index in split["test"]}),
            "train_heavy_atoms_mean": float(heavy_atoms[split["train"]].mean()),
            "val_heavy_atoms_mean": float(heavy_atoms[split["val"]].mean()),
            "test_heavy_atoms_mean": float(heavy_atoms[split["test"]].mean()),
            "train_element_molecule_counts": json.dumps(element_molecule_counts(mols, split["train"]), sort_keys=True),
            "val_element_molecule_counts": json.dumps(element_molecule_counts(mols, split["val"]), sort_keys=True),
            "test_element_molecule_counts": json.dumps(element_molecule_counts(mols, split["test"]), sort_keys=True),
            "validation_construction": "canonical-SMILES-grouped split of the non-held-out pool with seed 42",
        }
        if name in holdout_masks:
            row["heldout_category_train_count"] = int(holdout_masks[name][split["train"]].sum())
            row["heldout_category_val_count"] = int(holdout_masks[name][split["val"]].sum())
            row["heldout_category_test_count"] = int(holdout_masks[name][split["test"]].sum())
        else:
            row["heldout_category_train_count"] = np.nan
            row["heldout_category_val_count"] = np.nan
            row["heldout_category_test_count"] = np.nan
        if name in GROUP_SMARTS:
            row.update({"rule_type": "SMARTS holdout", "rule": GROUP_SMARTS[name]})
        elif name == "bemis_murcko_scaffold":
            row.update({"rule_type": "group-disjoint", "rule": "Bemis-Murcko scaffold, chirality excluded"})
            row["validation_construction"] = "Bemis-Murcko-scaffold-grouped 80/10/10 split with seed 42"
        elif name == "molecular_formula":
            row.update({"rule_type": "group-disjoint", "rule": "exact RDKit molecular formula"})
            row["validation_construction"] = "exact-formula-grouped 80/10/10 split with seed 42"
        elif name.startswith("element_"):
            row.update({"rule_type": "element holdout", "rule": name.split("_")[1]})
        elif name == "heteroatom_rich_ge_3_holdout":
            row.update({"rule_type": "composition holdout", "rule": ">=3 non-C/H atoms"})
        else:
            row.update({"rule_type": "molecular-size holdout", "rule": name})
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(output / "split_definitions.csv", index=False)
    overlap_rows = []
    for left_index, left in enumerate(TARGETED_SPLITS):
        left_test = set(map(int, splits[left]["test"]))
        for right in TARGETED_SPLITS[left_index:]:
            right_test = set(map(int, splits[right]["test"]))
            overlap_rows.append(
                {
                    "split_a": left,
                    "split_b": right,
                    "test_overlap_count": len(left_test & right_test),
                    "test_jaccard": len(left_test & right_test) / max(len(left_test | right_test), 1),
                }
            )
    pd.DataFrame(overlap_rows).to_csv(output / "split_test_overlap.csv", index=False)
    (output / "split_provenance.json").write_text(
        json.dumps(
            {
                "seed": seed,
                "minimum_holdout": minimum_holdout,
                "n_hard_splits": len(TARGETED_SPLITS),
                "principal_split": "bemis_murcko_scaffold",
                "targeted_holdouts": len(TARGETED_SPLITS) - 1,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if table.canonical_train_test_overlap.any():
        raise RuntimeError("Canonical-SMILES leakage detected in generalization splits.")
    audited_holdouts = table.dropna(subset=["heldout_category_train_count"])
    if (audited_holdouts.heldout_category_train_count != 0).any():
        raise RuntimeError("A targeted holdout category is present in its training partition.")
    return table


def grouped_label_split(labels: list[str], train_size: float, val_size: float, seed: int) -> dict[str, np.ndarray]:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, label in enumerate(labels):
        groups[label].append(index)
    rng = np.random.default_rng(seed)
    grouped = list(groups.values())
    grouped.sort(key=lambda group: (-len(group), rng.random()))
    n = len(labels)
    train_cutoff = int(round(train_size * n))
    val_cutoff = train_cutoff + int(round(val_size * n))
    partitions: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    for group in grouped:
        if len(partitions["train"]) + len(group) <= train_cutoff or not partitions["train"]:
            partitions["train"].extend(group)
        elif len(partitions["train"]) + len(partitions["val"]) + len(group) <= val_cutoff or not partitions["val"]:
            partitions["val"].extend(group)
        else:
            partitions["test"].extend(group)
    return {key: np.asarray(sorted(value), dtype=np.int64) for key, value in partitions.items()}


def holdout_split(mask: np.ndarray, smiles: list[str], seed: int, minimum_holdout: int) -> dict[str, np.ndarray]:
    test = np.flatnonzero(mask)
    complement = np.flatnonzero(~mask)
    if len(test) < minimum_holdout or len(complement) < minimum_holdout:
        raise ValueError(f"Holdout is too small: test={len(test)}, complement={len(complement)}")
    internal = make_split([smiles[int(i)] for i in complement], "random_canonical_smiles", 0.9, 0.1, 0.0, seed)
    return {
        "train": np.asarray(sorted(complement[internal["train"]]), dtype=np.int64),
        "val": np.asarray(sorted(complement[internal["val"]]), dtype=np.int64),
        "test": np.asarray(sorted(test), dtype=np.int64),
    }


def element_molecule_counts(molecules: list[Any], indices: np.ndarray) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for index in indices:
        for element in {atom.GetSymbol() for atom in molecules[int(index)].GetAtoms()}:
            counts[element] += 1
    return dict(counts)
