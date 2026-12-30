import pandas as pd
import pytest

from spectra_translator.analysis.additional_comparisons import (
    ADDITIONAL_CONTRASTS,
    additional_effects,
    ranking_differences,
)

RMSE = {"st": 0.030, "capacity_st": 0.0295, "null_cross_st": 0.031, "formula_cross_st": 0.028, "formula_count_st": 0.027, "fp_st": 0.024, "peak_mask_st": 0.055}


def metric_table():
    return pd.DataFrame(
        {"model": model, "direction": "ir_to_raman", "seed": seed, "sample_row": row, "rmse": rmse + 0.001 * row}
        for model, rmse in RMSE.items()
        for seed in (42, 43)
        for row in range(6)
    )


def test_positive_effect_means_lower_candidate_error():
    effects = additional_effects(metric_table(), n_bootstrap=50, seed=1).set_index("estimand").mean_effect
    for reference, candidate, estimand in ADDITIONAL_CONTRASTS:
        assert effects[estimand] == pytest.approx(RMSE[reference] - RMSE[candidate])


def test_unpaired_molecules_are_rejected():
    metrics = metric_table()
    with pytest.raises(ValueError, match="Unpaired"):
        additional_effects(metrics[~((metrics.model == "fp_st") & (metrics.sample_row == 0))], n_bootstrap=50, seed=1)


def test_ranking_difference_is_candidate_minus_reference():
    top1 = {"fp_only": 0.5, "fp_st": 1.0, "smiles_only": 1.0, "smiles_cross_st": 0.0}
    ranks = pd.DataFrame(
        {
            "model": model,
            "direction": "ir_to_raman",
            "seed": 42,
            "true_sample_row": row,
            "formula": "C2H6O" if row < 2 else "C3H6O",
            "fractional_top1": value,
        }
        for model, value in top1.items()
        for row in range(4)
    )
    result = ranking_differences(ranks, n_bootstrap=50, seed=1).set_index("candidate").top1_difference
    assert result["fp_st"] == pytest.approx(0.5)
    assert result["smiles_cross_st"] == pytest.approx(-1.0)
