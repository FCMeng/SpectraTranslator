import numpy as np
import pytest
import yaml

from spectra_translator.analysis import chemistry
from spectra_translator.analysis.chemistry import geometry_for_indices, inversion_symmetric
from spectra_translator.analysis.ranking_utils import (
    average_tie_rank,
    candidate_similarity_summary,
    tie_aware_rank_metrics,
    unique_formula_groups,
)


def test_inversion_classifier_on_synthetic_geometry():
    z = np.array([6, 6])
    mask = np.ones(2)
    centrosymmetric = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    assert inversion_symmetric(z, centrosymmetric, mask, 0.05)
    asymmetric = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.3, 0.2, 0.0]])
    assert not inversion_symmetric(np.array([6, 6, 8]), asymmetric, np.ones(3), 0.05)


def test_tie_aware_candidate_rank():
    rank, top1 = average_tie_rank(np.array([0.1, 0.1, 0.3]), true_index=1)
    assert rank == 1.5
    assert top1 == 0.5
    metrics = tie_aware_rank_metrics(np.array([0.1, 0.1, 0.3]), true_index=1)
    assert metrics["expected_reciprocal_rank"] == 0.75
    assert metrics["top_k_probability"] == 1.0


def test_tie_aware_top5_probability_and_mrr_for_complete_tie():
    metrics = tie_aware_rank_metrics(np.zeros(10), true_index=4, top_k=5)
    assert metrics["average_rank"] == 5.5
    assert metrics["fractional_top1"] == 0.1
    assert np.isclose(metrics["expected_reciprocal_rank"], np.sum(1.0 / np.arange(1, 11)) / 10)
    assert metrics["top_k_probability"] == 0.5


def test_formula_groups_keep_one_representative_per_unique_connectivity():
    pytest.importorskip("rdkit")
    groups, canonical_by_row, raw_sizes = unique_formula_groups(
        ["CCO", "OCC", "COC", "CCN"]
    )
    assert groups["C2H6O"] == [0, 2]
    assert raw_sizes["C2H6O"] == 3
    assert canonical_by_row[0] == canonical_by_row[1]
    assert canonical_by_row[0] != canonical_by_row[2]


def test_candidate_similarity_excludes_the_true_structure():
    pytest.importorskip("rdkit")
    summary = candidate_similarity_summary(
        {0: "CCO", 1: "COC", 2: "c1ccccc1"},
        [0, 1, 2],
        0,
    )
    assert 0.0 <= summary["mean_candidate_tanimoto_to_query"] <= 1.0
    assert summary["maximum_candidate_tanimoto_to_query"] < 1.0


def test_geometry_falls_back_to_qme14s_metadata(tmp_path, monkeypatch):
    data_config = tmp_path / "data.yaml"
    data_config.write_text(
        yaml.safe_dump({"data": {"qme14s_paths": {"metadata": "raw/metadata.h5"}}}),
        encoding="utf-8",
    )
    data = {
        "atom_z": np.zeros((0, 0), dtype=np.int64),
        "atom_mask": np.zeros((0, 0), dtype=np.float32),
        "coords": np.zeros((0, 0, 3), dtype=np.float32),
        "raw_indices": np.array([10, 11, 12], dtype=np.int64),
    }

    def fake_reader(path, raw_indices, include_coords):
        assert str(path) == "raw/metadata.h5"
        assert raw_indices.tolist() == [12, 10]
        assert include_coords
        numbers = [np.array([6, 8]), np.array([6, 6])]
        positions = [np.zeros((2, 3), dtype=np.float32), np.ones((2, 3), dtype=np.float32)]
        return numbers, [np.zeros((2, 2)), np.zeros((2, 2))], positions

    monkeypatch.setattr(chemistry, "read_qme14s_graphs", fake_reader)
    numbers, positions = geometry_for_indices(
        data,
        np.array([2, 0], dtype=np.int64),
        {"campaign": {"data_config": str(data_config)}},
    )
    assert [row.tolist() for row in numbers] == [[6, 8], [6, 6]]
    assert len(positions) == 2
