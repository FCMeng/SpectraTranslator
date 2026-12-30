from __future__ import annotations

from typing import Dict

import numpy as np


DEFAULT_PEAK_HEIGHT = 0.05
DEFAULT_PEAK_PROMINENCE = 0.02
DEFAULT_PEAK_SEPARATION_CM1 = 20.0


def full_spectrum_metrics(pred: np.ndarray, target: np.ndarray) -> Dict[str, float]:
    diff = pred - target
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff**2)))
    cosine = _cosine(pred, target)
    pearson = _pearson(pred, target)
    return {"mae": mae, "rmse": rmse, "cosine_similarity": cosine, "pearson": pearson}


def full_spectrum_metrics_per_sample(pred: np.ndarray, target: np.ndarray) -> dict[str, np.ndarray]:
    pred = np.asarray(pred, dtype=float)
    target = np.asarray(target, dtype=float)
    if pred.shape != target.shape or pred.ndim != 2:
        raise ValueError("pred and target must be aligned two-dimensional arrays")
    difference = pred - target
    numerator = np.sum(pred * target, axis=1)
    denominator = np.linalg.norm(pred, axis=1) * np.linalg.norm(target, axis=1)
    pred_centered = pred - pred.mean(axis=1, keepdims=True)
    target_centered = target - target.mean(axis=1, keepdims=True)
    pearson_denominator = np.linalg.norm(pred_centered, axis=1) * np.linalg.norm(target_centered, axis=1)
    return {
        "mae": np.mean(np.abs(difference), axis=1),
        "rmse": np.sqrt(np.mean(difference**2, axis=1)),
        "cosine_similarity": numerator / np.where(denominator == 0, 1.0, denominator),
        "pearson": np.sum(pred_centered * target_centered, axis=1)
        / np.where(pearson_denominator == 0, 1.0, pearson_denominator),
    }


def peak_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    frequency: np.ndarray,
    top_k: int,
    tolerance_cm1: float,
) -> Dict[str, float]:
    pred_peaks = np.argsort(pred, axis=1)[:, -top_k:]
    target_peaks = np.argsort(target, axis=1)[:, -top_k:]
    pred_freq = frequency[pred_peaks]
    target_freq = frequency[target_peaks]

    position_errors = []
    intensity_errors = []
    recalls = []
    for row in range(pred.shape[0]):
        row_errors = []
        row_intensity_errors = []
        row_hits = 0
        for target_idx in target_peaks[row]:
            target_f = frequency[target_idx]
            nearest_pred_local = int(np.argmin(np.abs(pred_freq[row] - target_f)))
            pred_idx = pred_peaks[row, nearest_pred_local]
            freq_error = abs(float(frequency[pred_idx] - target_f))
            row_errors.append(freq_error)
            denom = max(abs(float(target[row, target_idx])), 1e-8)
            row_intensity_errors.append(abs(float(pred[row, pred_idx] - target[row, target_idx])) / denom)
            if freq_error <= tolerance_cm1:
                row_hits += 1
        position_errors.extend(row_errors)
        intensity_errors.extend(row_intensity_errors)
        recalls.append(row_hits / top_k)

    return {
        "topk_peak_position_mae": float(np.mean(position_errors)),
        "topk_peak_intensity_relative_mae": float(np.mean(intensity_errors)),
        "topk_peak_recall": float(np.mean(recalls)),
    }


def all_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    frequency: np.ndarray,
    top_k: int,
    tolerance_cm1: float,
) -> Dict[str, float]:
    metrics = full_spectrum_metrics(pred, target)
    metrics.update(peak_metrics(pred, target, frequency, top_k, tolerance_cm1))
    metrics.update(distinct_peak_metrics(pred, target, frequency, match_tolerance_cm1=tolerance_cm1))
    return metrics


def detect_distinct_peaks(
    spectrum: np.ndarray,
    frequency: np.ndarray,
    *,
    height: float = DEFAULT_PEAK_HEIGHT,
    prominence: float = DEFAULT_PEAK_PROMINENCE,
    min_separation_cm1: float = DEFAULT_PEAK_SEPARATION_CM1,
) -> np.ndarray:
    """Detect separated local maxima on an independently normalized spectrum."""

    values = np.asarray(spectrum, dtype=float)
    frequency = np.asarray(frequency, dtype=float)
    if values.ndim != 1 or frequency.ndim != 1 or values.size != frequency.size:
        raise ValueError("spectrum and frequency must be aligned one-dimensional arrays")
    if values.size < 3 or not np.isfinite(values).all() or float(values.max(initial=0.0)) <= 0:
        return np.empty(0, dtype=np.int64)

    scale = float(values.max())
    candidates = np.flatnonzero(
        (values[1:-1] >= values[:-2])
        & (values[1:-1] >= values[2:])
        & (values[1:-1] >= height * scale)
    ) + 1
    if candidates.size == 0:
        return candidates.astype(np.int64)

    prominent: list[int] = []
    for index in candidates:
        if _peak_prominence(values, int(index)) >= prominence * scale:
            prominent.append(int(index))

    # Retain the strongest peak first, suppressing nearby lower maxima.
    selected: list[int] = []
    for index in sorted(prominent, key=lambda idx: (-float(values[idx]), idx)):
        if all(abs(float(frequency[index] - frequency[other])) >= min_separation_cm1 for other in selected):
            selected.append(index)
    return np.asarray(sorted(selected), dtype=np.int64)


def _peak_prominence(values: np.ndarray, index: int) -> float:
    height = float(values[index])
    left_min = height
    for position in range(index - 1, -1, -1):
        if float(values[position]) > height:
            break
        left_min = min(left_min, float(values[position]))
    right_min = height
    for position in range(index + 1, len(values)):
        if float(values[position]) > height:
            break
        right_min = min(right_min, float(values[position]))
    return height - max(left_min, right_min)


def distinct_peak_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    frequency: np.ndarray,
    *,
    height: float = DEFAULT_PEAK_HEIGHT,
    prominence: float = DEFAULT_PEAK_PROMINENCE,
    min_separation_cm1: float = DEFAULT_PEAK_SEPARATION_CM1,
    match_tolerance_cm1: float = 20.0,
    active_threshold: float = 0.05,
) -> Dict[str, float]:
    rows = distinct_peak_metrics_per_sample(
        pred,
        target,
        frequency,
        height=height,
        prominence=prominence,
        min_separation_cm1=min_separation_cm1,
        match_tolerance_cm1=match_tolerance_cm1,
        active_threshold=active_threshold,
    )
    return {name: float(np.nanmean(values)) for name, values in rows.items()}


def distinct_peak_metrics_per_sample(
    pred: np.ndarray,
    target: np.ndarray,
    frequency: np.ndarray,
    *,
    height: float = DEFAULT_PEAK_HEIGHT,
    prominence: float = DEFAULT_PEAK_PROMINENCE,
    min_separation_cm1: float = DEFAULT_PEAK_SEPARATION_CM1,
    match_tolerance_cm1: float = 20.0,
    active_threshold: float = 0.05,
) -> dict[str, np.ndarray]:
    pred = np.asarray(pred, dtype=float)
    target = np.asarray(target, dtype=float)
    frequency = np.asarray(frequency, dtype=float)
    if pred.shape != target.shape or pred.ndim != 2 or pred.shape[1] != frequency.size:
        raise ValueError("pred, target, and frequency have incompatible shapes")

    names = (
        "distinct_peak_precision",
        "distinct_peak_recall",
        "distinct_peak_f1",
        "matched_peak_position_mae_cm1",
        "matched_peak_height_mae",
        "matched_peak_area_relative_mae",
        "active_bin_mae",
        "pred_peak_count",
        "target_peak_count",
    )
    out = {name: np.full(pred.shape[0], np.nan, dtype=float) for name in names}
    for row in range(pred.shape[0]):
        pred_peaks = detect_distinct_peaks(
            pred[row], frequency, height=height, prominence=prominence, min_separation_cm1=min_separation_cm1
        )
        target_peaks = detect_distinct_peaks(
            target[row], frequency, height=height, prominence=prominence, min_separation_cm1=min_separation_cm1
        )
        matches = _one_to_one_peak_matches(pred_peaks, target_peaks, frequency, match_tolerance_cm1)
        tp = len(matches)
        precision = tp / len(pred_peaks) if len(pred_peaks) else float(len(target_peaks) == 0)
        recall = tp / len(target_peaks) if len(target_peaks) else float(len(pred_peaks) == 0)
        out["distinct_peak_precision"][row] = precision
        out["distinct_peak_recall"][row] = recall
        out["distinct_peak_f1"][row] = 2.0 * precision * recall / max(precision + recall, 1e-12)
        out["pred_peak_count"][row] = len(pred_peaks)
        out["target_peak_count"][row] = len(target_peaks)
        if matches:
            out["matched_peak_position_mae_cm1"][row] = np.mean(
                [abs(float(frequency[pred_idx] - frequency[target_idx])) for pred_idx, target_idx in matches]
            )
            out["matched_peak_height_mae"][row] = np.mean(
                [abs(float(pred[row, pred_idx] - target[row, target_idx])) for pred_idx, target_idx in matches]
            )
            area_errors = []
            for pred_idx, target_idx in matches:
                mask = np.abs(frequency - frequency[target_idx]) <= match_tolerance_cm1
                pred_area = float(np.trapz(pred[row, mask], frequency[mask]))
                target_area = float(np.trapz(target[row, mask], frequency[mask]))
                area_errors.append(abs(pred_area - target_area) / max(abs(target_area), 1e-8))
            out["matched_peak_area_relative_mae"][row] = float(np.mean(area_errors))
        active = target[row] >= active_threshold
        out["active_bin_mae"][row] = float(np.mean(np.abs(pred[row, active] - target[row, active]))) if active.any() else 0.0
    return out


def _one_to_one_peak_matches(
    pred_peaks: np.ndarray,
    target_peaks: np.ndarray,
    frequency: np.ndarray,
    tolerance_cm1: float,
) -> list[tuple[int, int]]:
    pred = np.asarray(sorted(int(value) for value in pred_peaks), dtype=int)
    target = np.asarray(sorted(int(value) for value in target_peaks), dtype=int)
    # For ordered one-dimensional peaks, an optimal non-crossing matching exists.
    # Dynamic programming maximizes match count, then minimizes total position error.
    states: list[list[tuple[int, float, tuple[tuple[int, int], ...]]]] = [
        [(0, 0.0, ()) for _ in range(len(target) + 1)] for _ in range(len(pred) + 1)
    ]

    def better(
        left: tuple[int, float, tuple[tuple[int, int], ...]],
        right: tuple[int, float, tuple[tuple[int, int], ...]],
    ) -> tuple[int, float, tuple[tuple[int, int], ...]]:
        return left if (left[0], -left[1]) >= (right[0], -right[1]) else right

    for i in range(1, len(pred) + 1):
        for j in range(1, len(target) + 1):
            best = better(states[i - 1][j], states[i][j - 1])
            distance = abs(float(frequency[pred[i - 1]] - frequency[target[j - 1]]))
            if distance <= tolerance_cm1:
                prior = states[i - 1][j - 1]
                matched = (prior[0] + 1, prior[1] + distance, prior[2] + ((int(pred[i - 1]), int(target[j - 1])),))
                best = better(best, matched)
            states[i][j] = best
    return list(states[-1][-1][2])


def _cosine(pred: np.ndarray, target: np.ndarray) -> float:
    numerator = np.sum(pred * target, axis=1)
    denom = np.linalg.norm(pred, axis=1) * np.linalg.norm(target, axis=1)
    denom = np.where(denom == 0, 1.0, denom)
    return float(np.mean(numerator / denom))


def _pearson(pred: np.ndarray, target: np.ndarray) -> float:
    pred_centered = pred - np.mean(pred, axis=1, keepdims=True)
    target_centered = target - np.mean(target, axis=1, keepdims=True)
    return _cosine(pred_centered, target_centered)
