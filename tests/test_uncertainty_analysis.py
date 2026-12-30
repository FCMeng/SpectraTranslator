import numpy as np
import pandas as pd
import pytest

from spectra_translator.analysis.statistics import (
    grouped_bootstrap_mean,
    hierarchical_grouped_paired_bootstrap,
    hierarchical_paired_bootstrap,
)


def test_hierarchical_paired_bootstrap_is_deterministic_and_tracks_seed_signs():
    reference = np.asarray([[0.5, 0.6], [0.4, 0.5], [0.3, 0.4]])
    candidate = reference - 0.1
    first = hierarchical_paired_bootstrap(reference, candidate, n_bootstrap=200, seed=7)
    second = hierarchical_paired_bootstrap(reference, candidate, n_bootstrap=200, seed=7)
    assert first == second
    assert np.isclose(first["mean_effect"], 0.1)
    assert first["positive_seed_count"] == 2
    assert first["sign_consistent"]
    assert first["ci95_low"] > 0


def test_grouped_bootstrap_resamples_complete_groups():
    values = np.asarray([0.0, 0.0, 1.0, 1.0, 1.0])
    groups = np.asarray(["a", "a", "b", "b", "b"])
    result = grouped_bootstrap_mean(values, groups, n_bootstrap=200, seed=11)
    assert np.isclose(result["mean"], 0.6)
    assert result["n_groups"] == 2
    assert result["n_observations"] == 5


def test_hierarchical_grouped_bootstrap_reports_group_and_seed_counts():
    deltas = np.asarray(
        [
            [0.1, 0.2],
            [0.1, 0.2],
            [0.3, 0.4],
            [0.3, 0.4],
        ]
    )
    groups = np.asarray(["a", "a", "b", "b"])
    result = hierarchical_grouped_paired_bootstrap(
        deltas,
        groups,
        n_bootstrap=200,
        seed=13,
    )
    assert result["n_groups"] == 2
    assert result["n_seeds"] == 2
    assert result["positive_seed_count"] == 2
    assert result["ci95_low"] > 0


def test_candidate_bootstrap_shares_group_samples_between_seeds():
    from spectra_translator.analysis.candidate_ranking import hierarchical_candidate_bootstrap

    rng = np.random.default_rng(0)
    one = pd.DataFrame({"seed": 42, "formula": [f"C{k}" for k in range(60)], "hit": rng.random(60)})
    # Five identical seeds add no information about the groups, so the interval must not shrink.
    five = pd.concat([one.assign(seed=seed) for seed in range(42, 47)], ignore_index=True)
    single, repeated = (
        hierarchical_candidate_bootstrap(frame, "hit", n_bootstrap=4000, seed=1) for frame in (one, five)
    )
    width = [value["ci95_high"] - value["ci95_low"] for value in (single, repeated)]
    assert width[1] == pytest.approx(width[0], rel=0.1)


def test_t_quantile_follows_the_number_of_observations():
    from spectra_translator.assets import _t_quantile_975

    assert _t_quantile_975(4) == pytest.approx(2.7764, abs=1e-3)
    assert _t_quantile_975(43) == pytest.approx(2.0167, abs=1e-3)
