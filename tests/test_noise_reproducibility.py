import numpy as np

from spectra_translator.noise import apply_source_corruption_config


def test_training_corruption_rng_is_reproducible_but_changes_between_calls():
    source = np.ones(32, dtype=np.float32) * 0.5
    frequency = np.linspace(500.0, 4000.0, source.size, dtype=np.float32)
    config = {
        "enabled": True,
        "clean_probability": 0.0,
        "additive_noise_std_max": 0.05,
        "baseline_drift_max": 0.1,
        "clip": True,
    }
    first_rng = np.random.default_rng(42)
    second_rng = np.random.default_rng(42)
    first_sequence = [
        apply_source_corruption_config(source, frequency, config, rng=first_rng)
        for _ in range(2)
    ]
    second_sequence = [
        apply_source_corruption_config(source, frequency, config, rng=second_rng)
        for _ in range(2)
    ]
    assert np.array_equal(first_sequence[0], second_sequence[0])
    assert np.array_equal(first_sequence[1], second_sequence[1])
    assert not np.array_equal(first_sequence[0], first_sequence[1])
