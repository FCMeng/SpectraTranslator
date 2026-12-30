from __future__ import annotations

from collections import Counter
from typing import List, Sequence, Tuple

import numpy as np


DESCRIPTOR_NAMES = [
    "MolWt",
    "MolLogP",
    "TPSA",
    "NumHDonors",
    "NumHAcceptors",
    "RingCount",
    "NumAromaticRings",
    "NumRotatableBonds",
    "FractionCSP3",
    "HeavyAtomCount",
]


def require_rdkit():
    try:
        from rdkit import Chem
        from rdkit.Chem import Crippen, Descriptors, Lipinski, rdFingerprintGenerator, rdMolDescriptors
    except ImportError as exc:
        raise ImportError(
            "RDKit is required for fingerprints, descriptors, and scaffold splits. "
            "Install with: pip install -e '.[chem]'"
        ) from exc
    return Chem, rdFingerprintGenerator, Crippen, Descriptors, Lipinski, rdMolDescriptors


def morgan_fingerprints(smiles: List[str], radius: int, n_bits: int) -> np.ndarray:
    Chem, rdFingerprintGenerator, *_ = require_rdkit()
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    fps = np.zeros((len(smiles), n_bits), dtype=np.float32)
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Invalid SMILES at row {i}: {smi}")
        fp = generator.GetFingerprint(mol)
        arr = np.zeros((n_bits,), dtype=np.int8)
        from rdkit import DataStructs

        DataStructs.ConvertToNumpyArray(fp, arr)
        fps[i] = arr
    return fps


def rdkit_descriptors(smiles: List[str]) -> Tuple[np.ndarray, List[str]]:
    Chem, _, Crippen, Descriptors, Lipinski, rdMolDescriptors = require_rdkit()
    rows = []
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Invalid SMILES at row {i}: {smi}")
        rows.append(
            [
                Descriptors.MolWt(mol),
                Crippen.MolLogP(mol),
                rdMolDescriptors.CalcTPSA(mol),
                Lipinski.NumHDonors(mol),
                Lipinski.NumHAcceptors(mol),
                rdMolDescriptors.CalcNumRings(mol),
                rdMolDescriptors.CalcNumAromaticRings(mol),
                Lipinski.NumRotatableBonds(mol),
                rdMolDescriptors.CalcFractionCSP3(mol),
                mol.GetNumHeavyAtoms(),
            ]
        )
    arr = np.asarray(rows, dtype=np.float32)
    arr[~np.isfinite(arr)] = np.nan
    return arr, DESCRIPTOR_NAMES


def molecular_composition_features(
    smiles: Sequence[str],
    mode: str,
    elements: Sequence[str] | None = None,
) -> tuple[np.ndarray, list[str], list[str]]:
    """Build element/formula-only molecular feature controls from SMILES."""
    if mode not in {"element_presence", "element_counts", "formula_counts"}:
        raise ValueError(
            f"Unknown composition feature mode={mode!r}; expected element_presence, element_counts, or formula_counts."
        )
    observed = list(elements) if elements is not None else infer_composition_elements(smiles, mode)
    rows = []
    for i, smi in enumerate(smiles):
        counts = _composition_counts(smi, mode, row_index=i)
        values = np.asarray([counts.get(element, 0) for element in observed], dtype=np.float32)
        if mode == "element_presence":
            values = (values > 0).astype(np.float32)
        rows.append(values)
    names = [f"{mode}:{element}" for element in observed]
    if rows:
        arr = np.vstack(rows).astype(np.float32)
    else:
        arr = np.empty((0, len(observed)), dtype=np.float32)
    return arr, names, observed


def infer_composition_elements(smiles: Sequence[str], mode: str) -> list[str]:
    elements: set[str] = set()
    for i, smi in enumerate(smiles):
        elements.update(_composition_counts(smi, mode, row_index=i))
    return sorted(elements)


def _composition_counts(smi: str, mode: str, row_index: int) -> Counter[str]:
    Chem, *_ = require_rdkit()
    mol = Chem.MolFromSmiles(str(smi))
    if mol is None:
        raise ValueError(f"Invalid SMILES at row {row_index}: {smi}")
    if mode == "formula_counts":
        mol = Chem.AddHs(mol)
    return Counter(atom.GetSymbol() for atom in mol.GetAtoms())


def standardize_train_val_test(
    train: np.ndarray, val: np.ndarray, test: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = np.nanmean(train, axis=0, keepdims=True)
    std = np.nanstd(train, axis=0, keepdims=True)
    mean[~np.isfinite(mean)] = 0.0
    std[~np.isfinite(std) | (std == 0)] = 1.0

    def transform(x: np.ndarray) -> np.ndarray:
        x = x.copy()
        inds = ~np.isfinite(x)
        if inds.any():
            x[inds] = np.take(mean.squeeze(0), np.where(inds)[1])
        return ((x - mean) / std).astype(np.float32)

    return transform(train), transform(val), transform(test), mean.squeeze(0), std.squeeze(0)
