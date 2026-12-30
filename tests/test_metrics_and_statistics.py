import numpy as np

from spectra_translator.analysis.statistics import paired_bootstrap
from spectra_translator.metrics import _one_to_one_peak_matches, detect_distinct_peaks


def test_distinct_peak_detection_and_one_to_one_matching():
    frequency = np.linspace(500, 4000, 700)
    spectrum = np.zeros(700)
    spectrum[[100, 300, 500]] = [1.0, 0.8, 0.6]
    peaks = detect_distinct_peaks(spectrum, frequency)
    assert peaks.tolist() == [100, 300, 500]
    matches = _one_to_one_peak_matches(peaks, np.array([101, 299, 600]), frequency, 20.0)
    assert len(matches) == 2


def test_paired_bootstrap_is_deterministic_and_positive():
    reference = np.linspace(0.2, 0.4, 100)
    candidate = reference - 0.05
    first = paired_bootstrap(reference, candidate, n_bootstrap=500, seed=7)
    second = paired_bootstrap(reference, candidate, n_bootstrap=500, seed=7)
    assert first == second
    assert first["ci95_low"] > 0
