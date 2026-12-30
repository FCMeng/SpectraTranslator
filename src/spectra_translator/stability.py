from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class StabilityReport:
    passed: bool
    finite: bool
    prediction_std: float
    molecule_mean_std: float
    active_fraction: float
    maximum: float
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def assess_predictions(
    predictions: np.ndarray,
    *,
    minimum_prediction_std: float = 1e-7,
    minimum_molecule_mean_std: float = 1e-8,
    minimum_active_fraction: float = 1e-5,
    maximum_allowed: float = 10.0,
) -> StabilityReport:
    values = np.asarray(predictions, dtype=np.float64)
    finite = bool(np.isfinite(values).all())
    prediction_std = float(np.nanstd(values))
    molecule_mean_std = float(np.nanstd(np.nanmean(values, axis=1))) if values.ndim == 2 else 0.0
    active_fraction = float(np.nanmean(values > 1e-8))
    maximum = float(np.nanmax(values)) if values.size else float("nan")
    reasons: list[str] = []
    if not finite:
        reasons.append("nonfinite_predictions")
    if prediction_std < minimum_prediction_std:
        reasons.append("collapsed_global_variance")
    if molecule_mean_std < minimum_molecule_mean_std:
        reasons.append("collapsed_between_molecule_variance")
    if active_fraction < minimum_active_fraction:
        reasons.append("near_zero_predictions")
    if not np.isfinite(maximum) or maximum > maximum_allowed:
        reasons.append("prediction_amplitude_out_of_range")
    return StabilityReport(
        passed=not reasons,
        finite=finite,
        prediction_std=prediction_std,
        molecule_mean_std=molecule_mean_std,
        active_fraction=active_fraction,
        maximum=maximum,
        reasons=tuple(reasons),
    )


def assess_seed_diversity(seed_predictions: list[np.ndarray], minimum_pairwise_delta: float = 1e-9) -> dict[str, object]:
    deltas: list[float] = []
    for left in range(len(seed_predictions)):
        for right in range(left + 1, len(seed_predictions)):
            deltas.append(float(np.mean(np.abs(seed_predictions[left] - seed_predictions[right]))))
    minimum = min(deltas) if deltas else float("nan")
    return {
        "passed": bool(not deltas or minimum > minimum_pairwise_delta),
        "minimum_pairwise_mean_absolute_delta": minimum,
        "pairwise_deltas": deltas,
    }
