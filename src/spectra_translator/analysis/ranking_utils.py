from __future__ import annotations

from collections import defaultdict

import numpy as np

from spectra_translator.data.features import require_rdkit


def average_tie_rank(scores: np.ndarray, true_index: int, tolerance: float = 1e-12) -> tuple[float, float]:
    metrics = tie_aware_rank_metrics(scores, true_index, tolerance=tolerance)
    return metrics["average_rank"], metrics["fractional_top1"]


def tie_aware_rank_metrics(
    scores: np.ndarray,
    true_index: int,
    *,
    top_k: int = 5,
    tolerance: float = 1e-12,
) -> dict[str, float]:
    """Return expectations over all orderings within the true candidate's tie block."""

    scores = np.asarray(scores, dtype=float)
    true_score = scores[true_index]
    better = int(np.sum(scores < true_score - tolerance))
    tied = int(np.sum(np.abs(scores - true_score) <= tolerance))
    ranks = np.arange(better + 1, better + tied + 1, dtype=float)
    fractional_top1 = 1.0 / tied if better == 0 else 0.0
    return {
        "average_rank": float(np.mean(ranks)),
        "fractional_top1": float(fractional_top1),
        "expected_reciprocal_rank": float(np.mean(1.0 / ranks)),
        "top_k_probability": float(np.mean(ranks <= int(top_k))),
        "better_candidates": float(better),
        "tied_candidates": float(tied),
    }


def unique_formula_groups(
    smiles: list[str],
) -> tuple[dict[str, list[int]], dict[int, str], dict[str, int]]:
    """Return same-formula groups with one representative per unique connectivity."""
    Chem, *_ = require_rdkit()
    from rdkit.Chem import rdMolDescriptors

    representatives: dict[str, dict[str, int]] = defaultdict(dict)
    canonical_by_row: dict[int, str] = {}
    raw_group_sizes: dict[str, int] = defaultdict(int)
    for row, value in enumerate(smiles):
        molecule = Chem.MolFromSmiles(value)
        if molecule is None:
            raise ValueError(f"Invalid SMILES in candidate-ranking set: {value!r}")
        formula = rdMolDescriptors.CalcMolFormula(molecule)
        canonical = Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
        canonical_by_row[row] = canonical
        raw_group_sizes[formula] += 1
        representatives[formula].setdefault(canonical, row)
    groups = {
        formula: sorted(rows.values())
        for formula, rows in representatives.items()
    }
    return groups, canonical_by_row, dict(raw_group_sizes)


def candidate_similarity_summary(
    canonical_by_row: dict[int, str],
    candidates: list[int],
    true_row: int,
) -> dict[str, float]:
    """Summarize Morgan similarity between the query and alternative candidates."""
    Chem, rdFingerprintGenerator, *_ = require_rdkit()
    from rdkit import DataStructs

    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    true_molecule = Chem.MolFromSmiles(canonical_by_row[true_row])
    true_fingerprint = generator.GetFingerprint(true_molecule)
    similarities = []
    for candidate in candidates:
        if candidate == true_row:
            continue
        molecule = Chem.MolFromSmiles(canonical_by_row[candidate])
        fingerprint = generator.GetFingerprint(molecule)
        similarities.append(float(DataStructs.TanimotoSimilarity(true_fingerprint, fingerprint)))
    if not similarities:
        return {
            "mean_candidate_tanimoto_to_query": np.nan,
            "maximum_candidate_tanimoto_to_query": np.nan,
        }
    return {
        "mean_candidate_tanimoto_to_query": float(np.mean(similarities)),
        "maximum_candidate_tanimoto_to_query": float(np.max(similarities)),
    }
