from __future__ import annotations

from collections import defaultdict
from typing import Dict, List

import numpy as np

from spectra_translator.data.features import require_rdkit


def make_split(
    smiles: List[str],
    split: str,
    train_size: float,
    val_size: float,
    test_size: float,
    seed: int,
) -> Dict[str, np.ndarray]:
    total = train_size + val_size + test_size
    if not np.isclose(total, 1.0):
        raise ValueError(f"Split fractions must sum to 1.0, got {total}")
    if split == "random":
        return random_split(len(smiles), train_size, val_size, seed)
    if split in {"random_canonical_smiles", "random_smiles_grouped"}:
        return grouped_smiles_split(smiles, train_size, val_size, seed, canonical=(split == "random_canonical_smiles"))
    if split == "scaffold":
        return scaffold_split(smiles, train_size, val_size)
    raise ValueError(f"Unknown split: {split}")


def random_split(n: int, train_size: float, val_size: float, seed: int) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    indices = rng.permutation(n)
    train_end = int(round(train_size * n))
    val_end = train_end + int(round(val_size * n))
    train_idx = indices[:train_end]
    val_idx = indices[train_end:val_end]
    test_idx = indices[val_end:]
    return {"train": np.sort(train_idx), "val": np.sort(val_idx), "test": np.sort(test_idx)}


def grouped_smiles_split(
    smiles: List[str],
    train_size: float,
    val_size: float,
    seed: int,
    canonical: bool = True,
) -> Dict[str, np.ndarray]:
    labels = canonical_smiles(smiles) if canonical else [str(smi) for smi in smiles]
    groups: dict[str, list[int]] = defaultdict(list)
    for index, label in enumerate(labels):
        groups[label].append(index)

    rng = np.random.default_rng(seed)
    grouped_indices = list(groups.values())
    rng.shuffle(grouped_indices)
    grouped_indices.sort(key=lambda group: (-len(group), rng.random()))

    n = len(smiles)
    train_cutoff = int(round(train_size * n))
    val_cutoff = train_cutoff + int(round(val_size * n))
    train_idx: list[int] = []
    val_idx: list[int] = []
    test_idx: list[int] = []
    for group in grouped_indices:
        if len(train_idx) + len(group) <= train_cutoff or not train_idx:
            train_idx.extend(group)
        elif len(train_idx) + len(val_idx) + len(group) <= val_cutoff or not val_idx:
            val_idx.extend(group)
        else:
            test_idx.extend(group)
    return {
        "train": np.asarray(sorted(train_idx), dtype=np.int64),
        "val": np.asarray(sorted(val_idx), dtype=np.int64),
        "test": np.asarray(sorted(test_idx), dtype=np.int64),
    }


def canonical_smiles(smiles: List[str]) -> List[str]:
    Chem, *_ = require_rdkit()
    labels = []
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Invalid SMILES at row {i}: {smi}")
        labels.append(Chem.MolToSmiles(mol, canonical=True))
    return labels


def scaffold_split(smiles: List[str], train_size: float, val_size: float) -> Dict[str, np.ndarray]:
    Chem, *_ = require_rdkit()
    from rdkit.Chem.Scaffolds import MurckoScaffold

    groups: dict[str, list[int]] = defaultdict(list)
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Invalid SMILES at row {i}: {smi}")
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        groups[scaffold].append(i)

    scaffold_sets = sorted(groups.values(), key=lambda x: (len(x), x[0]), reverse=True)
    n = len(smiles)
    train_cutoff = train_size * n
    val_cutoff = (train_size + val_size) * n
    train_idx: list[int] = []
    val_idx: list[int] = []
    test_idx: list[int] = []
    for group in scaffold_sets:
        if len(train_idx) + len(group) <= train_cutoff:
            train_idx.extend(group)
        elif len(train_idx) + len(val_idx) + len(group) <= val_cutoff:
            val_idx.extend(group)
        else:
            test_idx.extend(group)
    return {
        "train": np.asarray(sorted(train_idx), dtype=np.int64),
        "val": np.asarray(sorted(val_idx), dtype=np.int64),
        "test": np.asarray(sorted(test_idx), dtype=np.int64),
    }
