from __future__ import annotations

from pathlib import Path
from typing import Any, Dict
import csv
import io
import zipfile

import numpy as np
import pandas as pd

from spectra_translator.data.features import morgan_fingerprints, rdkit_descriptors, standardize_train_val_test
from spectra_translator.data.spectra import (
    IR_CANDIDATES,
    RAMAN_CANDIDATES,
    SMILES_CANDIDATES,
    columns_with_prefix,
    infer_column,
    normalize_spectra,
    resample_spectra,
    read_spectrum_frame,
)
from spectra_translator.data.splits import canonical_smiles, make_split
from spectra_translator.utils import ensure_dir, save_json


DEFAULT_QUALITY_FILTER = {
    "enabled": True,
    "edge_max_norm_threshold": 0.95,
    "low_frequency_max_cm1": 700.0,
    "low_frequency_area_threshold": 0.35,
    "drop_if_either_modality_fails": True,
    "near_zero_threshold": 1e-12,
}


def preprocess_csv(config: Dict[str, Any]) -> Path:
    if config["data"].get("format") == "qm9s_native":
        return preprocess_qm9s_native(config)
    if config["data"].get("format") == "qme14s_external":
        from spectra_translator.data.qme14s import preprocess_qme14s_external

        return preprocess_qme14s_external(config)
    if config["data"].get("format") in {"qme14s_trainable", "qme14s"}:
        from spectra_translator.data.qme14s import preprocess_qme14s_trainable

        return preprocess_qme14s_trainable(config)

    data_cfg = config["data"]
    feature_cfg = config.get("features", {})
    out_dir = ensure_dir(data_cfg["processed_dir"])
    raw_path = Path(data_cfg["raw_path"])
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw QM9S CSV not found: {raw_path}")

    df = pd.read_csv(raw_path)
    max_samples = data_cfg.get("max_samples")
    if max_samples:
        df = df.head(int(max_samples)).copy()

    columns_cfg = data_cfg.get("columns", {})
    smiles_col = infer_column(df.columns, columns_cfg.get("smiles"), SMILES_CANDIDATES)
    if smiles_col is None:
        raise ValueError("Could not infer SMILES column. Set data.columns.smiles in the config.")

    ir_col = infer_column(df.columns, columns_cfg.get("ir"), IR_CANDIDATES)
    raman_col = infer_column(df.columns, columns_cfg.get("raman"), RAMAN_CANDIDATES)
    ir_prefix_cols = columns_with_prefix(df.columns, columns_cfg.get("ir_prefix", "ir_"))
    raman_prefix_cols = columns_with_prefix(df.columns, columns_cfg.get("raman_prefix", "raman_"))

    smiles = df[smiles_col].astype(str).tolist()
    ir = read_spectrum_frame(df, ir_col, ir_prefix_cols)
    raman = read_spectrum_frame(df, raman_col, raman_prefix_cols)
    if ir.shape != raman.shape:
        raise ValueError(f"IR and Raman spectra must have the same shape, got {ir.shape} and {raman.shape}")

    normalization = data_cfg.get("normalization", "max")
    frequency = _frequency_axis(df, columns_cfg, ir.shape[1])
    smiles, ir, raman, raw_indices, quality_metadata = _apply_quality_filter(
        smiles=smiles,
        ir=ir,
        raman=raman,
        frequency=frequency,
        data_cfg=data_cfg,
        raw_indices=df.index.to_numpy(),
    )
    smiles, ir, raman, raw_indices, dedup_metadata = _apply_canonical_smiles_deduplication(
        smiles, ir, raman, raw_indices, data_cfg
    )
    ir, raman, frequency = _postprocess_spectra(ir, raman, frequency, data_cfg)

    split = make_split(
        smiles=smiles,
        split=data_cfg.get("split", "random"),
        train_size=float(data_cfg.get("train_size", 0.8)),
        val_size=float(data_cfg.get("val_size", 0.1)),
        test_size=float(data_cfg.get("test_size", 0.1)),
        seed=int(config.get("seed", 42)),
    )
    split, train_subset_metadata = _apply_train_subset(split, data_cfg, int(config.get("seed", 42)))

    fp_cfg = feature_cfg.get("fingerprint", {})
    desc_cfg = feature_cfg.get("descriptors", {})
    fingerprint = np.empty((len(smiles), 0), dtype=np.float32)
    if fp_cfg.get("enabled", True):
        fingerprint = morgan_fingerprints(
            smiles,
            radius=int(fp_cfg.get("radius", 2)),
            n_bits=int(fp_cfg.get("n_bits", 2048)),
        )

    descriptors = np.empty((len(smiles), 0), dtype=np.float32)
    descriptor_names: list[str] = []
    descriptor_mean = np.empty((0,), dtype=np.float32)
    descriptor_std = np.empty((0,), dtype=np.float32)
    if desc_cfg.get("enabled", False):
        descriptors_raw, descriptor_names = rdkit_descriptors(smiles)
        train_desc, val_desc, test_desc, descriptor_mean, descriptor_std = standardize_train_val_test(
            descriptors_raw[split["train"]],
            descriptors_raw[split["val"]],
            descriptors_raw[split["test"]],
        )
        descriptors = np.zeros_like(descriptors_raw, dtype=np.float32)
        descriptors[split["train"]] = train_desc
        descriptors[split["val"]] = val_desc
        descriptors[split["test"]] = test_desc

    np.savez_compressed(
        out_dir / "dataset.npz",
        smiles=np.asarray(smiles, dtype=object),
        ir=ir,
        raman=raman,
        fingerprint=fingerprint,
        descriptors=descriptors,
        frequency=frequency,
        train_idx=split["train"],
        val_idx=split["val"],
        test_idx=split["test"],
        descriptor_mean=descriptor_mean,
        descriptor_std=descriptor_std,
    )
    save_json(
        {
            "raw_path": str(raw_path),
            "n_samples": len(smiles),
            "spectrum_length": int(ir.shape[1]),
            "normalization": normalization,
            "quality_filter": quality_metadata,
            "canonical_smiles_deduplication": dedup_metadata,
            "resample_step": data_cfg.get("resample_step"),
            "resample_method": data_cfg.get("resample_method", "mean"),
            "smiles_column": smiles_col,
            "ir_column": ir_col,
            "raman_column": raman_col,
            "ir_prefix_columns": ir_prefix_cols,
            "raman_prefix_columns": raman_prefix_cols,
            "split_sizes": {k: int(len(v)) for k, v in split.items()},
            "train_subset": train_subset_metadata,
            "fingerprint_dim": int(fingerprint.shape[1]),
            "descriptor_names": descriptor_names,
        },
        out_dir / "metadata.json",
    )
    return out_dir / "dataset.npz"


def preprocess_qm9s_native(config: Dict[str, Any]) -> Path:
    data_cfg = config["data"]
    feature_cfg = config.get("features", {})
    out_dir = ensure_dir(data_cfg["processed_dir"])
    paths = data_cfg.get("qm9s_paths", {})
    csv_zip_path = Path(paths.get("csv_zip", "data/raw/qm9s/qm9s_csv.zip"))
    ir_path = Path(paths.get("ir_broadened", "data/raw/qm9s/ir_boraden.csv"))
    raman_path = Path(paths.get("raman_broadened", "data/raw/qm9s/raman_boraden.csv"))
    for path in (csv_zip_path, ir_path, raman_path):
        if not path.exists():
            raise FileNotFoundError(f"QM9S native file not found: {path}")

    max_samples = data_cfg.get("max_samples")
    max_samples_int = int(max_samples) if max_samples else None
    smiles = read_qm9s_smiles_from_zip(csv_zip_path, max_samples=max_samples_int)
    ir, frequency = read_broadened_csv(ir_path, max_samples=max_samples_int)
    raman, raman_frequency = read_broadened_csv(raman_path, max_samples=max_samples_int)
    if len(smiles) != len(ir) or len(smiles) != len(raman):
        raise ValueError(f"Mismatched QM9S lengths: smiles={len(smiles)} ir={len(ir)} raman={len(raman)}")
    if not np.array_equal(frequency, raman_frequency):
        raise ValueError("IR and Raman broadened frequency axes differ.")

    raw_indices = np.arange(len(smiles), dtype=np.int64)
    smiles, ir, raman, raw_indices, quality_metadata = _apply_quality_filter(
        smiles=smiles,
        ir=ir,
        raman=raman,
        frequency=frequency,
        data_cfg=data_cfg,
        raw_indices=raw_indices,
    )
    smiles, ir, raman, raw_indices, dedup_metadata = _apply_canonical_smiles_deduplication(
        smiles, ir, raman, raw_indices, data_cfg
    )
    ir, raman, frequency = _postprocess_spectra(ir, raman, frequency, data_cfg)

    split = make_split(
        smiles=smiles,
        split=data_cfg.get("split", "random"),
        train_size=float(data_cfg.get("train_size", 0.8)),
        val_size=float(data_cfg.get("val_size", 0.1)),
        test_size=float(data_cfg.get("test_size", 0.1)),
        seed=int(config.get("seed", 42)),
    )
    split, train_subset_metadata = _apply_train_subset(split, data_cfg, int(config.get("seed", 42)))

    fp_cfg = feature_cfg.get("fingerprint", {})
    desc_cfg = feature_cfg.get("descriptors", {})
    fingerprint = np.empty((len(smiles), 0), dtype=np.float32)
    if fp_cfg.get("enabled", True):
        fingerprint = morgan_fingerprints(
            smiles,
            radius=int(fp_cfg.get("radius", 2)),
            n_bits=int(fp_cfg.get("n_bits", 2048)),
        )

    descriptors = np.empty((len(smiles), 0), dtype=np.float32)
    descriptor_names: list[str] = []
    descriptor_mean = np.empty((0,), dtype=np.float32)
    descriptor_std = np.empty((0,), dtype=np.float32)
    if desc_cfg.get("enabled", False):
        descriptors_raw, descriptor_names = rdkit_descriptors(smiles)
        train_desc, val_desc, test_desc, descriptor_mean, descriptor_std = standardize_train_val_test(
            descriptors_raw[split["train"]],
            descriptors_raw[split["val"]],
            descriptors_raw[split["test"]],
        )
        descriptors = np.zeros_like(descriptors_raw, dtype=np.float32)
        descriptors[split["train"]] = train_desc
        descriptors[split["val"]] = val_desc
        descriptors[split["test"]] = test_desc

    graph_arrays = empty_geometry_arrays()

    np.savez_compressed(
        out_dir / "dataset.npz",
        smiles=np.asarray(smiles, dtype=object),
        ir=ir,
        raman=raman,
        fingerprint=fingerprint,
        descriptors=descriptors,
        frequency=frequency,
        train_idx=split["train"],
        val_idx=split["val"],
        test_idx=split["test"],
        descriptor_mean=descriptor_mean,
        descriptor_std=descriptor_std,
        **graph_arrays,
    )
    save_json(
        {
            "format": "qm9s_native",
            "csv_zip": str(csv_zip_path),
            "ir_broadened": str(ir_path),
            "raman_broadened": str(raman_path),
            "n_samples": len(smiles),
            "spectrum_length": int(ir.shape[1]),
            "frequency_min": float(frequency[0]),
            "frequency_max": float(frequency[-1]),
            "normalization": data_cfg.get("normalization", "max"),
            "quality_filter": quality_metadata,
            "canonical_smiles_deduplication": dedup_metadata,
            "resample_step": data_cfg.get("resample_step"),
            "resample_method": data_cfg.get("resample_method", "mean"),
            "split_sizes": {k: int(len(v)) for k, v in split.items()},
            "train_subset": train_subset_metadata,
            "fingerprint_dim": int(fingerprint.shape[1]),
            "descriptor_names": descriptor_names,
            "graph_type": config.get("model", {}).get("type"),
        },
        out_dir / "metadata.json",
    )
    return out_dir / "dataset.npz"


def _apply_train_subset(
    split: dict[str, np.ndarray],
    data_cfg: dict[str, Any],
    seed: int,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    fraction = data_cfg.get("train_subset_fraction")
    if fraction is None:
        return split, {"enabled": False}
    fraction = float(fraction)
    if not 0 < fraction <= 1:
        raise ValueError(f"train_subset_fraction must be in (0, 1], got {fraction}")
    train_idx = np.asarray(split["train"], dtype=np.int64)
    if fraction >= 1:
        return split, {"enabled": True, "fraction": fraction, "original_train_size": int(len(train_idx))}

    rng = np.random.default_rng(seed)
    keep_count = max(1, int(round(len(train_idx) * fraction)))
    selected = np.sort(rng.choice(train_idx, size=keep_count, replace=False))
    reduced = dict(split)
    reduced["train"] = selected.astype(np.int64)
    return reduced, {
        "enabled": True,
        "fraction": fraction,
        "original_train_size": int(len(train_idx)),
        "subset_train_size": int(len(selected)),
        "seed": int(seed),
    }


def empty_geometry_arrays() -> dict[str, np.ndarray]:
    """Return the empty placeholders that keep the layout of the archived dataset file."""
    return {
        "atom_z": np.zeros((0, 0), dtype=np.int64),
        "atom_mask": np.zeros((0, 0), dtype=np.float32),
        "adjacency": np.zeros((0, 0, 0), dtype=np.float32),
        "coords": np.zeros((0, 0, 3), dtype=np.float32),
    }


def _apply_canonical_smiles_deduplication(
    smiles: list[str],
    ir: np.ndarray,
    raman: np.ndarray,
    raw_indices: np.ndarray,
    data_cfg: Dict[str, Any],
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    cfg = data_cfg.get("canonical_smiles_deduplication") or {}
    enabled = bool(cfg.get("enabled", False))
    metadata: dict[str, Any] = {
        "enabled": enabled,
        "input_count": int(len(smiles)),
        "removed_count": 0,
        "kept_count": int(len(smiles)),
        "keep_policy": str(cfg.get("keep", "first")),
        "removed_raw_indices_preview": [],
    }
    if not enabled:
        return smiles, ir, raman, raw_indices, metadata
    keep_policy = str(cfg.get("keep", "first")).lower()
    if keep_policy != "first":
        raise ValueError(f"Unsupported canonical_smiles_deduplication.keep={keep_policy!r}; only 'first' is supported.")

    canonical = canonical_smiles(smiles)
    seen: set[str] = set()
    keep_mask = np.zeros((len(smiles),), dtype=bool)
    for idx, label in enumerate(canonical):
        if label in seen:
            continue
        seen.add(label)
        keep_mask[idx] = True
    if not np.any(keep_mask):
        raise ValueError("Canonical SMILES deduplication removed every molecule.")

    removed_raw_indices = raw_indices[~keep_mask]
    metadata.update(
        {
            "unique_canonical_smiles": int(len(seen)),
            "removed_count": int((~keep_mask).sum()),
            "kept_count": int(keep_mask.sum()),
            "removed_raw_indices_preview": [_json_scalar(v) for v in removed_raw_indices[:20]],
        }
    )
    filtered_smiles = [smi for smi, keep in zip(smiles, keep_mask) if keep]
    return filtered_smiles, ir[keep_mask], raman[keep_mask], raw_indices[keep_mask], metadata


def _apply_quality_filter(
    smiles: list[str],
    ir: np.ndarray,
    raman: np.ndarray,
    frequency: np.ndarray,
    data_cfg: Dict[str, Any],
    raw_indices: np.ndarray,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    cfg = _quality_filter_config(data_cfg)
    ir_mask = detect_noisy_spectra(ir, frequency, cfg)
    raman_mask = detect_noisy_spectra(raman, frequency, cfg)
    if cfg["drop_if_either_modality_fails"]:
        drop_mask = ir_mask | raman_mask
    else:
        drop_mask = ir_mask & raman_mask
    keep_mask = ~drop_mask
    dropped_indices = raw_indices[drop_mask]
    metadata = {
        "enabled": bool(cfg["enabled"]),
        "edge_max_norm_threshold": float(cfg["edge_max_norm_threshold"]),
        "low_frequency_max_cm1": float(cfg["low_frequency_max_cm1"]),
        "low_frequency_area_threshold": float(cfg["low_frequency_area_threshold"]),
        "drop_if_either_modality_fails": bool(cfg["drop_if_either_modality_fails"]),
        "near_zero_threshold": float(cfg["near_zero_threshold"]),
        "ir_flagged_count": int(ir_mask.sum()),
        "raman_flagged_count": int(raman_mask.sum()),
        "dropped_count": int(drop_mask.sum()),
        "kept_count": int(keep_mask.sum()),
        "dropped_raw_indices_preview": [_json_scalar(v) for v in dropped_indices[:20]],
        "raw_ir_exact_zero_max_count": int(np.sum(np.max(np.abs(ir), axis=1) == 0.0)),
        "raw_raman_exact_zero_max_count": int(np.sum(np.max(np.abs(raman), axis=1) == 0.0)),
        "raw_ir_near_zero_max_count": int(
            np.sum(np.max(np.abs(ir), axis=1) <= float(cfg["near_zero_threshold"]))
        ),
        "raw_raman_near_zero_max_count": int(
            np.sum(np.max(np.abs(raman), axis=1) <= float(cfg["near_zero_threshold"]))
        ),
        "raw_ir_nonfinite_spectrum_count": int(np.sum(~np.isfinite(ir).all(axis=1))),
        "raw_raman_nonfinite_spectrum_count": int(np.sum(~np.isfinite(raman).all(axis=1))),
    }
    if not cfg["enabled"]:
        return smiles, ir, raman, raw_indices, metadata
    if not np.any(keep_mask):
        raise ValueError("Quality filter removed every molecule.")
    filtered_smiles = [smi for smi, keep in zip(smiles, keep_mask) if keep]
    return filtered_smiles, ir[keep_mask], raman[keep_mask], raw_indices[keep_mask], metadata


def detect_noisy_spectra(spectra: np.ndarray, frequency: np.ndarray, cfg: Dict[str, Any]) -> np.ndarray:
    if not cfg.get("enabled", False):
        return np.zeros((spectra.shape[0],), dtype=bool)
    spectra = np.asarray(spectra, dtype=np.float32)
    finite = np.isfinite(spectra).all(axis=1)
    max_abs = np.max(np.abs(spectra), axis=1)
    near_zero = max_abs <= float(cfg["near_zero_threshold"])
    valid = finite & ~near_zero

    normalized = np.zeros_like(spectra, dtype=np.float32)
    normalized[valid] = spectra[valid] / max_abs[valid, None]
    low_mask = frequency <= float(cfg["low_frequency_max_cm1"])
    abs_normalized = np.abs(normalized)
    total_area = np.sum(abs_normalized, axis=1)
    low_area = np.zeros((spectra.shape[0],), dtype=np.float32)
    nonzero_area = total_area > float(cfg["near_zero_threshold"])
    low_area[nonzero_area] = np.sum(abs_normalized[nonzero_area][:, low_mask], axis=1) / total_area[nonzero_area]

    max_index = np.argmax(normalized, axis=1)
    edge_artifact = (
        valid
        & (max_index == 0)
        & (normalized[:, 0] >= float(cfg["edge_max_norm_threshold"]))
        & (low_area > float(cfg["low_frequency_area_threshold"]))
    )
    return (~finite) | near_zero | edge_artifact


def _quality_filter_config(data_cfg: Dict[str, Any]) -> Dict[str, Any]:
    cfg = DEFAULT_QUALITY_FILTER.copy()
    cfg.update(data_cfg.get("quality_filter") or {})
    return cfg


def _json_scalar(value: object) -> object:
    if isinstance(value, np.generic):
        return value.item()
    return value


def read_broadened_csv(path: Path, max_samples: int | None) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(path, index_col=0, nrows=max_samples)
    frequency = df.columns.astype(np.float32).to_numpy()
    spectra = df.to_numpy(dtype=np.float32)
    return spectra, frequency


def read_qm9s_smiles_from_zip(path: Path, max_samples: int | None) -> list[str]:
    smiles: list[str] = []
    with zipfile.ZipFile(path) as zf:
        names = sorted(name for name in zf.namelist() if name.endswith(".csv"))
        if max_samples is not None:
            names = names[:max_samples]
        for name in names:
            with zf.open(name) as raw:
                text = io.TextIOWrapper(raw, encoding="utf-8", newline="")
                reader = csv.reader(text)
                next(reader)
                first_data_row = next(reader)
                if len(first_data_row) < 4:
                    raise ValueError(f"Unexpected QM9S CSV row in {name}: {first_data_row}")
                smiles.append(first_data_row[3])
    return smiles


def _frequency_axis(df: pd.DataFrame, columns_cfg: Dict[str, Any], length: int) -> np.ndarray:
    frequency_col = columns_cfg.get("frequency")
    if frequency_col:
        from spectra_translator.data.spectra import parse_spectrum_cell

        if frequency_col not in df.columns:
            raise ValueError(f"Configured frequency column '{frequency_col}' not found.")
        freq = parse_spectrum_cell(df[frequency_col].iloc[0])
        if len(freq) != length:
            raise ValueError(f"Frequency axis length {len(freq)} does not match spectrum length {length}.")
        return freq.astype(np.float32)
    return np.arange(length, dtype=np.float32)


def _postprocess_spectra(
    ir: np.ndarray, raman: np.ndarray, frequency: np.ndarray, data_cfg: Dict[str, Any]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    resample_step = data_cfg.get("resample_step")
    resample_method = data_cfg.get("resample_method", "mean")
    original_frequency = frequency.astype(np.float32, copy=False)
    ir, resampled_frequency = resample_spectra(ir, original_frequency, resample_step, resample_method)
    raman, raman_frequency = resample_spectra(raman, original_frequency, resample_step, resample_method)
    if not np.array_equal(resampled_frequency, raman_frequency):
        raise ValueError("IR and Raman resampled frequency axes differ.")
    normalization = data_cfg.get("normalization", "max")
    ir = normalize_spectra(ir, normalization)
    raman = normalize_spectra(raman, normalization)
    return ir, raman, resampled_frequency
