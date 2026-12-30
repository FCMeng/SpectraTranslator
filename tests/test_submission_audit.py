from __future__ import annotations

import numpy as np
import pandas as pd

from spectra_translator.analysis.submission_audit import (
    _headroom_row,
    _quality_components,
    _unknown_token_row,
    classify_mode_dataset_path,
)


def test_headroom_row_reports_absolute_and_percentage_improvement():
    frame = pd.DataFrame(
        {
            "st_mean_rmse": [0.10, 0.20],
            "conditioned_mean_rmse": [0.08, 0.15],
            "absolute_improvement": [0.02, 0.05],
        }
    )
    row = _headroom_row(
        frame,
        direction="ir_to_raman",
        model="selfies_cross_st",
        descriptor="heteroatoms",
        level="quantile_4",
    )
    assert np.isclose(row["st_mean_molecule_rmse"], 0.15)
    assert np.isclose(row["conditioned_mean_molecule_rmse"], 0.115)
    assert np.isclose(row["absolute_improvement"], 0.035)
    assert np.isclose(row["percentage_improvement"], 100.0 * 0.035 / 0.15)


def test_unknown_token_audit_uses_training_vocabulary_only():
    rows = [["C", "O"], ["C", "N"], ["Se"]]
    result = _unknown_token_row(
        "smiles",
        "element_se_holdout",
        "test",
        rows,
        np.asarray([1, 2]),
        {"C", "O"},
    )
    assert result["unknown_tokens"] == 2
    assert result["non_special_tokens"] == 3
    assert result["molecules_with_unknown"] == 2


def test_quality_components_distinguish_zero_and_edge_artifact():
    frequency = np.asarray([500.0, 600.0, 800.0], dtype=np.float32)
    spectra = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.2, 0.0],
            [0.0, 0.1, 1.0],
        ],
        dtype=np.float32,
    )
    result = _quality_components(
        spectra,
        frequency,
        {
            "near_zero_threshold": 1e-12,
            "low_frequency_max_cm1": 700.0,
            "edge_max_norm_threshold": 0.95,
            "low_frequency_area_threshold": 0.35,
        },
    )
    assert result["exact_zero"].tolist() == [True, False, False]
    assert result["edge"].tolist() == [False, True, False]
    assert result["failed"].tolist() == [True, True, False]


def test_mode_dataset_classifier_requires_mode_specific_names():
    assert classify_mode_dataset_path("frequency") == ["harmonic_frequency"]
    assert "normal_mode_displacement" in classify_mode_dataset_path(
        "vibration/normal_mode_displacements"
    )
    assert "ir_mode_intensity" in classify_mode_dataset_path("properties/ir_intensity")
    assert "raman_mode_activity" in classify_mode_dataset_path("properties/raman_activity")
    assert classify_mode_dataset_path("pos") == []
    assert classify_mode_dataset_path("dedipole") == ["dipole_derivative"]
    assert classify_mode_dataset_path("depolar") == ["polarizability_derivative"]
    assert classify_mode_dataset_path("Hij") == ["hessian"]
    assert classify_mode_dataset_path("dipole") == []
    assert classify_mode_dataset_path("polar") == []
