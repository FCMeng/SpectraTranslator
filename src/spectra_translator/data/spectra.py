from __future__ import annotations

import ast
import re
from typing import Iterable, List, Optional

import numpy as np
import pandas as pd


SMILES_CANDIDATES = ("smiles", "SMILES", "canonical_smiles", "mol", "smi")
IR_CANDIDATES = ("ir", "IR", "ir_spectrum", "infrared", "infrared_spectrum")
RAMAN_CANDIDATES = ("raman", "Raman", "raman_spectrum")


def infer_column(columns: Iterable[str], explicit: Optional[str], candidates: Iterable[str]) -> Optional[str]:
    columns = list(columns)
    if explicit:
        if explicit not in columns:
            raise ValueError(f"Configured column '{explicit}' not found in CSV.")
        return explicit
    lower_to_original = {c.lower(): c for c in columns}
    for candidate in candidates:
        found = lower_to_original.get(candidate.lower())
        if found:
            return found
    return None


def columns_with_prefix(columns: Iterable[str], prefix: Optional[str]) -> List[str]:
    if not prefix:
        return []
    matched = [c for c in columns if c.startswith(prefix)]
    return sorted(matched, key=_natural_key)


def parse_spectrum_cell(value: object) -> np.ndarray:
    if isinstance(value, (list, tuple, np.ndarray)):
        return np.asarray(value, dtype=np.float32)
    if pd.isna(value):
        raise ValueError("Encountered NaN spectrum cell.")
    text = str(value).strip()
    if not text:
        raise ValueError("Encountered empty spectrum cell.")
    if text[0] in "[(":
        parsed = ast.literal_eval(text)
        return np.asarray(parsed, dtype=np.float32)
    parts = re.split(r"[\s,;]+", text)
    return np.asarray([float(p) for p in parts if p], dtype=np.float32)


def read_spectrum_frame(df: pd.DataFrame, single_col: Optional[str], prefix_cols: List[str]) -> np.ndarray:
    if single_col:
        spectra = [parse_spectrum_cell(v) for v in df[single_col].tolist()]
        lengths = {len(x) for x in spectra}
        if len(lengths) != 1:
            raise ValueError(f"Spectrum column '{single_col}' has inconsistent lengths: {sorted(lengths)[:10]}")
        return np.stack(spectra).astype(np.float32)
    if prefix_cols:
        return df[prefix_cols].to_numpy(dtype=np.float32)
    raise ValueError("Could not find spectrum data. Configure a spectrum column or prefix.")


def normalize_spectra(spectra: np.ndarray, method: str) -> np.ndarray:
    spectra = spectra.astype(np.float32, copy=True)
    if method == "none":
        return spectra
    if method == "max":
        denom = np.max(np.abs(spectra), axis=1, keepdims=True)
    elif method == "area":
        denom = np.sum(np.abs(spectra), axis=1, keepdims=True)
    else:
        raise ValueError(f"Unknown spectrum normalization method: {method}")
    denom[denom == 0] = 1.0
    return spectra / denom


def resample_spectra(
    spectra: np.ndarray,
    frequency: np.ndarray,
    step: int | None,
    method: str = "mean",
) -> tuple[np.ndarray, np.ndarray]:
    if step is None or int(step) <= 1:
        return spectra.astype(np.float32, copy=False), frequency.astype(np.float32, copy=False)
    step = int(step)
    if method not in {"mean", "max"}:
        raise ValueError(f"Unknown resample method: {method}")
    spectra_bins = []
    frequency_bins = []
    for start in range(0, spectra.shape[1], step):
        end = min(start + step, spectra.shape[1])
        chunk = spectra[:, start:end]
        if method == "mean":
            spectra_bins.append(np.mean(chunk, axis=1))
        else:
            spectra_bins.append(np.max(chunk, axis=1))
        frequency_bins.append(float(np.mean(frequency[start:end])))
    return (
        np.stack(spectra_bins, axis=1).astype(np.float32),
        np.asarray(frequency_bins, dtype=np.float32),
    )


def _natural_key(text: str) -> list[object]:
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", text)]
