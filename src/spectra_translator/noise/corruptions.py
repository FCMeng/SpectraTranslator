from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

try:  # Torch is optional for standalone analysis utilities.
    import torch
except Exception:  # pragma: no cover - exercised only when torch is unavailable.
    torch = None  # type: ignore[assignment]


ArrayLike = Any


def additive_gaussian_noise(
    spectra: ArrayLike,
    sigma: float,
    *,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
    clip: bool = True,
) -> ArrayLike:
    """Add zero-mean Gaussian noise to source spectra only.

    ``sigma`` is interpreted in normalized intensity units. This function is
    intended for corrupting model inputs; target spectra should remain clean.
    """

    arr, meta = _to_numpy_2d(spectra)
    out = arr + _rng(seed, rng).normal(0.0, float(sigma), size=arr.shape).astype(np.float32)
    return _restore(_clip01(out) if clip else out, meta)


def multiplicative_noise(
    spectra: ArrayLike,
    sigma: float,
    *,
    mode: str = "lognormal",
    seed: int | None = None,
    rng: np.random.Generator | None = None,
    clip: bool = True,
) -> ArrayLike:
    """Multiply source spectra by random intensity noise.

    ``mode="lognormal"`` uses factors with expectation near one; ``mode="gaussian"``
    uses factors ``1 + N(0, sigma)`` clipped at zero before multiplication.
    Targets should not be passed through this function.
    """

    arr, meta = _to_numpy_2d(spectra)
    gen = _rng(seed, rng)
    sigma = float(sigma)
    if mode == "lognormal":
        factors = gen.lognormal(mean=-0.5 * sigma * sigma, sigma=sigma, size=arr.shape).astype(np.float32)
    elif mode == "gaussian":
        factors = np.maximum(0.0, 1.0 + gen.normal(0.0, sigma, size=arr.shape)).astype(np.float32)
    else:
        raise ValueError("multiplicative_noise mode must be 'lognormal' or 'gaussian'.")
    out = arr * factors
    return _restore(_clip01(out) if clip else out, meta)


def baseline_drift(
    spectra: ArrayLike,
    amplitude: float,
    *,
    degree: int = 2,
    num_components: int | None = None,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
    clip: bool = True,
) -> ArrayLike:
    """Add smooth baseline drift to source spectra.

    Polynomial drift is used by default. If ``num_components`` is provided,
    sinusoidal components are used instead. The generated drift is normalized
    per spectrum to the requested maximum absolute ``amplitude``.
    """

    arr, meta = _to_numpy_2d(spectra)
    gen = _rng(seed, rng)
    x = np.linspace(-1.0, 1.0, arr.shape[1], dtype=np.float32)
    drift = np.zeros_like(arr, dtype=np.float32)
    amplitude = float(amplitude)
    if num_components is not None:
        for k in range(1, int(num_components) + 1):
            phase = gen.uniform(0.0, 2.0 * np.pi, size=(arr.shape[0], 1)).astype(np.float32)
            coeff = gen.normal(0.0, 1.0, size=(arr.shape[0], 1)).astype(np.float32)
            drift += coeff * np.sin(k * np.pi * (x[None, :] + 1.0) + phase)
    else:
        degree = max(int(degree), 1)
        for k in range(1, degree + 1):
            coeff = gen.normal(0.0, 1.0, size=(arr.shape[0], 1)).astype(np.float32)
            drift += coeff * (x[None, :] ** k)
    scale = np.maximum(np.max(np.abs(drift), axis=1, keepdims=True), 1e-8)
    drift = drift / scale * gen.uniform(0.25 * amplitude, amplitude, size=(arr.shape[0], 1)).astype(np.float32)
    out = arr + drift
    return _restore(_clip01(out) if clip else out, meta)


def wavenumber_jitter(
    spectra: ArrayLike,
    *,
    frequency: ArrayLike | None = None,
    shift_cm1: float | Sequence[float] | None = None,
    max_shift_cm1: float | None = None,
    fill_value: float = 0.0,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
    clip: bool = True,
) -> ArrayLike:
    """Shift/interpolate source spectra along the wavenumber axis.

    Positive shifts move spectral features to higher wavenumber by evaluating
    ``input(frequency - shift)``. Values outside the original grid are filled
    with ``fill_value``; the default is ``0.0``.
    """

    arr, meta = _to_numpy_2d(spectra)
    freq = _frequency_array(frequency, arr.shape[1])
    gen = _rng(seed, rng)
    if shift_cm1 is not None:
        shifts = np.asarray(shift_cm1, dtype=np.float32)
        if shifts.ndim == 0:
            shifts = np.full(arr.shape[0], float(shifts), dtype=np.float32)
        elif shifts.shape[0] != arr.shape[0]:
            raise ValueError("shift_cm1 sequence length must match batch size.")
    elif max_shift_cm1 is not None:
        shifts = gen.uniform(-float(max_shift_cm1), float(max_shift_cm1), size=arr.shape[0]).astype(np.float32)
    else:
        raise ValueError("Provide shift_cm1 or max_shift_cm1 for wavenumber_jitter.")
    out = np.vstack(
        [
            np.interp(freq, freq + float(shift), row, left=float(fill_value), right=float(fill_value)).astype(np.float32)
            for row, shift in zip(arr, shifts)
        ]
    )
    return _restore(_clip01(out) if clip else out, meta)


def resolution_change(
    spectra: ArrayLike,
    *,
    sigma_points: float | None = None,
    fwhm_cm1: float | None = None,
    frequency: ArrayLike | None = None,
    clip: bool = True,
) -> ArrayLike:
    """Smooth/broaden source spectra with a Gaussian convolution kernel."""

    arr, meta = _to_numpy_2d(spectra)
    if sigma_points is None:
        if fwhm_cm1 is None:
            raise ValueError("Provide sigma_points or fwhm_cm1 for resolution_change.")
        freq = _frequency_array(frequency, arr.shape[1])
        step = float(np.median(np.diff(freq))) if freq.size > 1 else 1.0
        sigma_points = float(fwhm_cm1) / max(step * 2.354820045, 1e-8)
    sigma = float(sigma_points)
    if sigma <= 0:
        out = arr.copy()
    else:
        radius = max(1, int(np.ceil(4.0 * sigma)))
        x = np.arange(-radius, radius + 1, dtype=np.float32)
        kernel = np.exp(-0.5 * (x / sigma) ** 2)
        kernel = (kernel / kernel.sum()).astype(np.float32)
        padded = np.pad(arr, ((0, 0), (radius, radius)), mode="edge")
        out = np.vstack([np.convolve(row, kernel, mode="valid").astype(np.float32) for row in padded])
    return _restore(_clip01(out) if clip else out, meta)


def spike_artifacts(
    spectra: ArrayLike,
    *,
    spike_probability: float | None = None,
    num_spikes: int | None = None,
    amplitude_range: Sequence[float] = (0.05, 0.2),
    width_points: int = 1,
    signed: bool = False,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
    clip: bool = True,
) -> ArrayLike:
    """Add sparse spike artifacts to source spectra."""

    arr, meta = _to_numpy_2d(spectra)
    gen = _rng(seed, rng)
    out = arr.copy()
    low, high = float(amplitude_range[0]), float(amplitude_range[-1])
    width = max(int(width_points), 1)
    kernel = _spike_kernel(width)
    radius = len(kernel) // 2
    for row_idx in range(out.shape[0]):
        if num_spikes is None:
            count = int(np.count_nonzero(gen.random(out.shape[1]) < float(spike_probability or 0.0)))
        else:
            count = int(num_spikes)
        if count <= 0:
            continue
        positions = gen.integers(0, out.shape[1], size=count)
        amplitudes = gen.uniform(low, high, size=count)
        if signed:
            amplitudes *= gen.choice(np.asarray([-1.0, 1.0]), size=count)
        for pos, amp in zip(positions, amplitudes):
            left = max(0, int(pos) - radius)
            right = min(out.shape[1], int(pos) + radius + 1)
            k_left = radius - (int(pos) - left)
            k_right = k_left + (right - left)
            out[row_idx, left:right] += float(amp) * kernel[k_left:k_right]
    return _restore(_clip01(out) if clip else out, meta)


def missing_windows(
    spectra: ArrayLike,
    *,
    num_windows: int,
    width_points: int | Sequence[int] | None = None,
    width_cm1: float | Sequence[float] | None = None,
    frequency: ArrayLike | None = None,
    fill_value: float = 0.0,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
    return_mask: bool = False,
    clip: bool = True,
) -> ArrayLike | tuple[ArrayLike, ArrayLike]:
    """Mask one or more contiguous source-spectrum windows.

    Returns an observed-value mask when ``return_mask=True``. Mask values are
    one for retained points and zero for filled/missing points.
    """

    arr, meta = _to_numpy_2d(spectra)
    gen = _rng(seed, rng)
    out = arr.copy()
    mask = np.ones_like(arr, dtype=np.float32)
    for row_idx in range(out.shape[0]):
        for _ in range(int(num_windows)):
            width = _sample_width_points(width_points, width_cm1, frequency, arr.shape[1], gen)
            width = min(max(width, 1), arr.shape[1])
            start = int(gen.integers(0, arr.shape[1] - width + 1))
            out[row_idx, start : start + width] = float(fill_value)
            mask[row_idx, start : start + width] = 0.0
    restored = _restore(_clip01(out) if clip else out, meta)
    if return_mask:
        return restored, _restore(mask, meta)
    return restored


def combined_corruption(
    spectra: ArrayLike,
    steps: Sequence[Mapping[str, Any]],
    *,
    frequency: ArrayLike | None = None,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
    clip: bool = True,
) -> ArrayLike:
    """Apply a configured list of source-spectrum corruptions in order."""

    gen = _rng(seed, rng)
    out: ArrayLike = _copy_like(spectra)
    for step in steps:
        name = str(step.get("name", step.get("type", "")))
        params = {key: _resolve_random_value(value, gen, key=key) for key, value in step.items() if key not in {"name", "type"}}
        if name == "additive_gaussian_noise":
            out = additive_gaussian_noise(out, rng=gen, clip=clip, **params)
        elif name == "multiplicative_noise":
            out = multiplicative_noise(out, rng=gen, clip=clip, **params)
        elif name == "baseline_drift":
            out = baseline_drift(out, rng=gen, clip=clip, **params)
        elif name == "wavenumber_jitter":
            out = wavenumber_jitter(out, frequency=params.pop("frequency", frequency), rng=gen, clip=clip, **params)
        elif name == "resolution_change":
            out = resolution_change(out, frequency=params.pop("frequency", frequency), clip=clip, **params)
        elif name == "spike_artifacts":
            out = spike_artifacts(out, rng=gen, clip=clip, **params)
        elif name == "missing_windows":
            out = missing_windows(out, frequency=params.pop("frequency", frequency), rng=gen, clip=clip, **params)
        else:
            raise ValueError(f"Unknown source corruption step: {name}")
    return out


def apply_source_corruption_config(
    spectra: ArrayLike,
    frequency: ArrayLike | None,
    cfg: Mapping[str, Any] | None,
    *,
    seed: int | None = None,
    split: str = "test",
    rng: np.random.Generator | None = None,
) -> ArrayLike:
    """Apply configured corruptions to source spectra only.

    This adapter is used by datasets and evaluation jobs. It intentionally
    leaves target spectra outside the call path, so targets remain clean.
    """

    if not cfg or not bool(cfg.get("enabled", False)):
        return _copy_like(spectra)
    gen = _rng(_split_seed(seed, split), rng)
    if float(cfg.get("clean_probability", 0.0) or 0.0) > 0 and gen.random() < float(cfg.get("clean_probability", 0.0)):
        return _copy_like(spectra)
    if cfg.get("corruptions"):
        return combined_corruption(spectra, cfg["corruptions"], frequency=frequency, rng=gen, clip=bool(cfg.get("clip", True)))

    out: ArrayLike = _copy_like(spectra)
    clip = bool(cfg.get("clip", True))
    if cfg.get("intensity_scale") is not None:
        out = _restore(_to_numpy_2d(out)[0] * float(cfg["intensity_scale"]), _to_numpy_2d(out)[1])
    noise_std = float(cfg.get("additive_noise_std", 0.0) or 0.0)
    noise_max = float(cfg.get("additive_noise_std_max", 0.0) or 0.0)
    if noise_max > 0:
        noise_std = float(gen.uniform(0.0, noise_max))
    if noise_std > 0:
        out = additive_gaussian_noise(out, noise_std, rng=gen, clip=clip)
    for low, high, std in cfg.get("localized_noise_windows", []) or []:
        out = _localized_noise(out, frequency, float(low), float(high), float(std), gen, clip)
    drift = float(cfg.get("baseline_drift", 0.0) or 0.0)
    drift_max = float(cfg.get("baseline_drift_max", 0.0) or 0.0)
    if drift_max > 0:
        drift = float(gen.uniform(0.0, drift_max))
    if drift > 0:
        out = baseline_drift(out, amplitude=drift, degree=1, rng=gen, clip=clip)
    for low, high in cfg.get("mask_windows", []) or []:
        out = _fixed_mask_window(out, frequency, float(low), float(high), fill_value=0.0, clip=clip)
    width_cfg = cfg.get("mask_window_width_cm1")
    if width_cfg:
        out = missing_windows(out, num_windows=1, width_cm1=width_cfg, frequency=frequency, rng=gen, clip=clip)
    for low, high, factor in cfg.get("attenuate_windows", []) or []:
        out = _attenuate_window(out, frequency, float(low), float(high), float(factor), clip)
    dropout = float(cfg.get("peak_dropout_fraction", 0.0) or 0.0)
    dropout_max = float(cfg.get("peak_dropout_fraction_max", 0.0) or 0.0)
    if dropout_max > 0:
        dropout = float(gen.uniform(0.0, dropout_max))
    if dropout > 0:
        out = _peak_dropout(out, dropout, float(cfg.get("peak_dropout_threshold", 0.25)), gen, clip)
    for window in cfg.get("localized_peak_dropout_windows", []) or []:
        low, high = sorted([float(window[0]), float(window[1])])
        out = _localized_peak_dropout(
            out,
            frequency,
            low,
            high,
            float(window[2]),
            float(window[3]) if len(window) > 3 else float(cfg.get("peak_dropout_threshold", 0.25)),
            gen,
            clip,
        )
    strides = cfg.get("resolution_strides") or cfg.get("resolution_stride")
    if strides:
        if isinstance(strides, Sequence) and not isinstance(strides, (str, bytes)):
            stride = int(gen.choice(np.asarray(list(strides), dtype=int)))
        else:
            stride = int(strides)
        if stride > 1:
            out = _resolution_stride(out, stride, clip)
    return out


def _to_numpy_2d(x: ArrayLike) -> tuple[np.ndarray, dict[str, Any]]:
    is_torch = torch is not None and isinstance(x, torch.Tensor)
    if is_torch:
        arr = x.detach().cpu().numpy().astype(np.float32, copy=True)
        meta = {"torch": True, "device": x.device, "dtype": x.dtype, "squeeze": x.ndim == 1}
    else:
        arr = np.asarray(x, dtype=np.float32).copy()
        meta = {"torch": False, "dtype": getattr(x, "dtype", np.float32), "squeeze": arr.ndim == 1}
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f"Expected spectrum shape [n_points] or [batch, n_points], got {arr.shape}")
    return arr, meta


def _restore(arr: np.ndarray, meta: Mapping[str, Any]) -> ArrayLike:
    out = arr[0] if meta.get("squeeze") else arr
    if meta.get("torch"):
        assert torch is not None
        return torch.as_tensor(out, dtype=meta["dtype"], device=meta["device"])
    return out.astype(meta.get("dtype", np.float32), copy=False)


def _copy_like(x: ArrayLike) -> ArrayLike:
    arr, meta = _to_numpy_2d(x)
    return _restore(arr.copy(), meta)


def _rng(seed: int | None, rng: np.random.Generator | None) -> np.random.Generator:
    return rng if rng is not None else np.random.default_rng(seed)


def _split_seed(seed: int | None, split: str) -> int | None:
    if seed is None:
        return None
    offsets = {"train": 0, "val": 10_000, "test": 20_000}
    return int(seed) + offsets.get(split, 30_000)


def _clip01(arr: np.ndarray) -> np.ndarray:
    return np.clip(arr, 0.0, 1.0).astype(np.float32, copy=False)


def _frequency_array(frequency: ArrayLike | None, n_points: int) -> np.ndarray:
    if frequency is None:
        return np.linspace(502.0, 3998.0, n_points, dtype=np.float32)
    arr = np.asarray(frequency.detach().cpu().numpy() if torch is not None and isinstance(frequency, torch.Tensor) else frequency, dtype=np.float32)
    if arr.ndim != 1 or arr.shape[0] != n_points:
        raise ValueError(f"Frequency grid must have shape [{n_points}], got {arr.shape}")
    return arr


def _sample_width_points(
    width_points: int | Sequence[int] | None,
    width_cm1: float | Sequence[float] | None,
    frequency: ArrayLike | None,
    n_points: int,
    gen: np.random.Generator,
) -> int:
    if width_points is not None:
        value = _resolve_random_value(width_points, gen)
        return int(round(float(value)))
    if width_cm1 is None:
        raise ValueError("Provide width_points or width_cm1 for missing_windows.")
    value_cm1 = float(_resolve_random_value(width_cm1, gen))
    freq = _frequency_array(frequency, n_points)
    step = float(np.median(np.diff(freq))) if freq.size > 1 else 1.0
    return int(round(value_cm1 / max(step, 1e-8)))


def _resolve_random_value(value: Any, gen: np.random.Generator, *, key: str = "") -> Any:
    if key in {"amplitude_range"}:
        return value
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, dict)) and len(value) == 2:
        left, right = value[0], value[1]
        if isinstance(left, (int, float)) and isinstance(right, (int, float)):
            return float(gen.uniform(float(left), float(right)))
    return value


def _spike_kernel(width: int) -> np.ndarray:
    if width <= 1:
        return np.ones(1, dtype=np.float32)
    radius = max(width // 2, 1)
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    sigma = max(width / 2.354820045, 1e-6)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    return (kernel / kernel.max()).astype(np.float32)


def _localized_noise(out: ArrayLike, frequency: ArrayLike | None, low: float, high: float, std: float, gen: np.random.Generator, clip: bool) -> ArrayLike:
    arr, meta = _to_numpy_2d(out)
    freq = _frequency_array(frequency, arr.shape[1])
    mask = (freq >= min(low, high)) & (freq <= max(low, high))
    arr[:, mask] += gen.normal(0.0, std, size=(arr.shape[0], int(mask.sum()))).astype(np.float32)
    return _restore(_clip01(arr) if clip else arr, meta)


def _fixed_mask_window(out: ArrayLike, frequency: ArrayLike | None, low: float, high: float, fill_value: float, clip: bool) -> ArrayLike:
    arr, meta = _to_numpy_2d(out)
    freq = _frequency_array(frequency, arr.shape[1])
    arr[:, (freq >= min(low, high)) & (freq <= max(low, high))] = fill_value
    return _restore(_clip01(arr) if clip else arr, meta)


def _attenuate_window(out: ArrayLike, frequency: ArrayLike | None, low: float, high: float, factor: float, clip: bool) -> ArrayLike:
    arr, meta = _to_numpy_2d(out)
    freq = _frequency_array(frequency, arr.shape[1])
    arr[:, (freq >= min(low, high)) & (freq <= max(low, high))] *= factor
    return _restore(_clip01(arr) if clip else arr, meta)


def _peak_dropout(out: ArrayLike, fraction: float, threshold: float, gen: np.random.Generator, clip: bool) -> ArrayLike:
    arr, meta = _to_numpy_2d(out)
    row_max = np.maximum(np.max(arr, axis=1, keepdims=True), 1e-8)
    candidate = arr >= row_max * threshold
    drop = gen.random(arr.shape) < fraction
    arr[candidate & drop] = 0.0
    return _restore(_clip01(arr) if clip else arr, meta)


def _localized_peak_dropout(
    out: ArrayLike,
    frequency: ArrayLike | None,
    low: float,
    high: float,
    fraction: float,
    threshold: float,
    gen: np.random.Generator,
    clip: bool,
) -> ArrayLike:
    arr, meta = _to_numpy_2d(out)
    freq = _frequency_array(frequency, arr.shape[1])
    mask = (freq >= low) & (freq <= high)
    row_max = np.maximum(np.max(arr, axis=1, keepdims=True), 1e-8)
    values = arr[:, mask].copy()
    candidate = values >= row_max * threshold
    drop = gen.random(values.shape) < fraction
    values[candidate & drop] = 0.0
    arr[:, mask] = values
    return _restore(_clip01(arr) if clip else arr, meta)


def _resolution_stride(out: ArrayLike, stride: int, clip: bool) -> ArrayLike:
    arr, meta = _to_numpy_2d(out)
    coarse_x = np.arange(0, arr.shape[1], stride)
    full_x = np.arange(arr.shape[1])
    coarse = arr[:, ::stride]
    smoothed = np.vstack([np.interp(full_x, coarse_x, row).astype(np.float32) for row in coarse])
    return _restore(_clip01(smoothed) if clip else smoothed, meta)
