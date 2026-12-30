from __future__ import annotations

import hashlib
import json
import re
import shutil
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from spectra_translator.data.features import (
    molecular_composition_features,
    morgan_fingerprints,
    rdkit_descriptors,
    standardize_train_val_test,
)
from spectra_translator.data.preprocess import (
    _apply_quality_filter,
    _postprocess_spectra,
    empty_geometry_arrays,
    read_broadened_csv,
    read_qm9s_smiles_from_zip,
)
from spectra_translator.data.splits import canonical_smiles, make_split
from spectra_translator.utils import ensure_dir, save_json


FIGSHARE_API = "https://api.figshare.com/v2"
DEFAULT_QME14S_FILES = {
    "ir": ("IR_broaden.csv", "IR_broaden.zip", "IR_broadened.csv", "ir_broaden.csv", "ir_boraden.csv"),
    "raman": ("Raman_broaden.csv", "Raman_broaden.zip", "RAMAN_broaden.csv", "raman_broaden.csv", "raman_boraden.csv"),
    "metadata": ("OPT_186102.h5", "opt_186102.h5"),
}
SMILES_KEYWORDS = ("smiles", "smi", "canonical")


def download_qme14s(config: dict[str, Any]) -> Path:
    qme_cfg = config.get("qme14s", config)
    out_dir = ensure_dir(qme_cfg.get("raw_dir", "data/raw/qme14s"))
    files = _resolve_download_files(qme_cfg)
    provenance = {
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": _source_metadata(qme_cfg),
        "files": [],
    }
    for file_info in files:
        url = file_info["url"]
        filename = file_info.get("filename") or Path(urllib.parse.urlparse(url).path).name
        if not filename:
            raise ValueError(f"Could not infer filename for URL: {url}")
        destination = out_dir / filename
        _download_url(url, destination)
        stat = destination.stat()
        provenance["files"].append(
            {
                "filename": filename,
                "url": url,
                "bytes": int(stat.st_size),
                "sha256": sha256_file(destination),
            }
        )
    save_json(provenance, out_dir / "download_provenance.json")
    return out_dir / "download_provenance.json"


def preprocess_qme14s_external(config: dict[str, Any]) -> Path:
    data_cfg = config["data"]
    out_dir = ensure_dir(data_cfg["processed_dir"])
    loaded = _load_qme14s_processed_inputs(config)
    raw_dir = loaded["raw_dir"]
    qme_paths = loaded["qme_paths"]
    smiles = loaded["smiles"]
    ir = loaded["ir"]
    raman = loaded["raman"]
    frequency = loaded["frequency"]
    raw_indices = loaded["raw_indices"]
    quality_metadata = loaded["quality_metadata"]
    alignment_metadata = loaded["alignment_metadata"]
    raw_grid_metadata = loaded["raw_grid_metadata"]

    qme_canonical = np.asarray(canonical_smiles(smiles), dtype=object)
    qm9s_canonical = _load_qm9s_canonical_smiles(data_cfg.get("qm9s_reference", {}))
    overlap_mask = np.isin(qme_canonical, np.asarray(sorted(qm9s_canonical), dtype=object))
    selection = str(data_cfg.get("selection", "novel")).lower()
    if selection == "novel":
        test_idx = np.flatnonzero(~overlap_mask).astype(np.int64)
    elif selection == "overlap":
        test_idx = np.flatnonzero(overlap_mask).astype(np.int64)
    elif selection == "all":
        test_idx = np.arange(len(smiles), dtype=np.int64)
    else:
        raise ValueError(f"Unknown QMe14S selection={selection!r}; expected 'novel', 'overlap', or 'all'.")
    if len(test_idx) == 0:
        raise ValueError(f"QMe14S selection {selection!r} produced an empty test split.")

    fp_cfg = config.get("features", {}).get("fingerprint", {})
    fingerprint = np.empty((len(smiles), 0), dtype=np.float32)
    if fp_cfg.get("enabled", True):
        fingerprint = morgan_fingerprints(
            smiles,
            radius=int(fp_cfg.get("radius", 2)),
            n_bits=int(fp_cfg.get("n_bits", 2048)),
        )
    descriptor_bundle = _build_qme14s_descriptor_features(config, smiles, split=None)

    train_idx = np.asarray([], dtype=np.int64)
    val_idx = np.asarray([], dtype=np.int64)
    np.savez_compressed(
        out_dir / "dataset.npz",
        smiles=np.asarray(smiles, dtype=object),
        canonical_smiles=qme_canonical,
        raw_indices=raw_indices.astype(np.int64),
        ir=ir,
        raman=raman,
        fingerprint=fingerprint,
        descriptors=descriptor_bundle["descriptors"],
        frequency=frequency,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        descriptor_mean=descriptor_bundle["descriptor_mean"],
        descriptor_std=descriptor_bundle["descriptor_std"],
        qm9s_overlap=overlap_mask,
    )

    overlap_table = pd.DataFrame(
        {
            "dataset_index": np.arange(len(smiles), dtype=np.int64),
            "raw_index": raw_indices,
            "smiles": smiles,
            "canonical_smiles": qme_canonical,
            "overlaps_qm9s": overlap_mask,
            "selected_for_test": np.isin(np.arange(len(smiles), dtype=np.int64), test_idx),
        }
    )
    overlap_table.to_csv(out_dir / "qme14s_overlap_summary.csv", index=False)
    save_json(
        {
            "format": "qme14s_external",
            "selection": selection,
            "raw_dir": str(raw_dir),
            "ir_broadened": str(qme_paths["ir"]),
            "raman_broadened": str(qme_paths["raman"]),
            "metadata": str(qme_paths["metadata"]),
            "n_samples": int(len(smiles)),
            "test_size": int(len(test_idx)),
            "qm9s_overlap_count": int(overlap_mask.sum()),
            "qme14s_novel_count": int((~overlap_mask).sum()),
            "spectrum_length": int(ir.shape[1]),
            "frequency_min": float(frequency[0]),
            "frequency_max": float(frequency[-1]),
            "normalization": data_cfg.get("normalization", "max"),
            "static_spectrum_alignment": alignment_metadata,
            "quality_filter": quality_metadata,
            "resample_step": data_cfg.get("resample_step"),
            "resample_method": data_cfg.get("resample_method", "mean"),
            "target_frequency": data_cfg.get("target_frequency"),
            "raw_frequency_grid": raw_grid_metadata,
            "fingerprint_dim": int(fingerprint.shape[1]),
            "descriptor_names": descriptor_bundle["descriptor_names"],
            "composition_features": descriptor_bundle["composition_metadata"],
        },
        out_dir / "metadata.json",
    )
    return out_dir / "dataset.npz"


def preprocess_qme14s_trainable(config: dict[str, Any]) -> Path:
    data_cfg = config["data"]
    out_dir = ensure_dir(data_cfg["processed_dir"])
    loaded = _load_qme14s_processed_inputs(config)
    raw_dir = loaded["raw_dir"]
    qme_paths = loaded["qme_paths"]
    smiles = loaded["smiles"]
    ir = loaded["ir"]
    raman = loaded["raman"]
    frequency = loaded["frequency"]
    raw_indices = loaded["raw_indices"]
    quality_metadata = loaded["quality_metadata"]
    alignment_metadata = loaded["alignment_metadata"]
    raw_grid_metadata = loaded["raw_grid_metadata"]

    split_indices_path = data_cfg.get("split_indices_path")
    if split_indices_path:
        split = _load_explicit_split_indices(Path(split_indices_path), n_samples=len(smiles))
    else:
        split = make_split(
            smiles=smiles,
            split=data_cfg.get("split", "random_canonical_smiles"),
            train_size=float(data_cfg.get("train_size", 0.8)),
            val_size=float(data_cfg.get("val_size", 0.1)),
            test_size=float(data_cfg.get("test_size", 0.1)),
            seed=int(data_cfg.get("split_seed", config.get("seed", 42))),
        )

    qme_canonical = np.asarray(canonical_smiles(smiles), dtype=object)
    qm9s_canonical = _load_qm9s_canonical_smiles(data_cfg.get("qm9s_reference", {}))
    overlap_mask = np.isin(qme_canonical, np.asarray(sorted(qm9s_canonical), dtype=object))

    fp_cfg = config.get("features", {}).get("fingerprint", {})
    fingerprint = np.empty((len(smiles), 0), dtype=np.float32)
    if fp_cfg.get("enabled", True):
        fingerprint = morgan_fingerprints(
            smiles,
            radius=int(fp_cfg.get("radius", 2)),
            n_bits=int(fp_cfg.get("n_bits", 2048)),
        )

    descriptor_bundle = _build_qme14s_descriptor_features(config, smiles, split=split)

    graph_arrays = empty_geometry_arrays()

    np.savez_compressed(
        out_dir / "dataset.npz",
        smiles=np.asarray(smiles, dtype=object),
        canonical_smiles=qme_canonical,
        raw_indices=raw_indices.astype(np.int64),
        ir=ir,
        raman=raman,
        fingerprint=fingerprint,
        descriptors=descriptor_bundle["descriptors"],
        frequency=frequency,
        train_idx=split["train"],
        val_idx=split["val"],
        test_idx=split["test"],
        descriptor_mean=descriptor_bundle["descriptor_mean"],
        descriptor_std=descriptor_bundle["descriptor_std"],
        qm9s_overlap=overlap_mask,
        **graph_arrays,
    )

    overlap_table = pd.DataFrame(
        {
            "dataset_index": np.arange(len(smiles), dtype=np.int64),
            "raw_index": raw_indices,
            "smiles": smiles,
            "canonical_smiles": qme_canonical,
            "overlaps_qm9s": overlap_mask,
            "split": _split_labels(len(smiles), split),
        }
    )
    overlap_table.to_csv(out_dir / "qme14s_overlap_summary.csv", index=False)
    save_json(
        {
            "format": "qme14s_trainable",
            "raw_dir": str(raw_dir),
            "ir_broadened": str(qme_paths["ir"]),
            "raman_broadened": str(qme_paths["raman"]),
            "metadata": str(qme_paths["metadata"]),
            "n_samples": int(len(smiles)),
            "split": data_cfg.get("split", "random_canonical_smiles"),
            "split_indices_path": str(split_indices_path) if split_indices_path else None,
            "split_seed": int(data_cfg.get("split_seed", config.get("seed", 42))),
            "split_sizes": {key: int(len(value)) for key, value in split.items()},
            "qm9s_overlap_count": int(overlap_mask.sum()),
            "qme14s_novel_count": int((~overlap_mask).sum()),
            "spectrum_length": int(ir.shape[1]),
            "frequency_min": float(frequency[0]),
            "frequency_max": float(frequency[-1]),
            "normalization": data_cfg.get("normalization", "max"),
            "static_spectrum_alignment": alignment_metadata,
            "quality_filter": quality_metadata,
            "resample_step": data_cfg.get("resample_step"),
            "resample_method": data_cfg.get("resample_method", "mean"),
            "target_frequency": data_cfg.get("target_frequency"),
            "raw_frequency_grid": raw_grid_metadata,
            "fingerprint_dim": int(fingerprint.shape[1]),
            "descriptor_names": descriptor_bundle["descriptor_names"],
            "composition_features": descriptor_bundle["composition_metadata"],
            "graph_arrays": {key: list(value.shape) for key, value in graph_arrays.items()},
        },
        out_dir / "metadata.json",
    )
    return out_dir / "dataset.npz"


def _build_qme14s_descriptor_features(
    config: dict[str, Any],
    smiles: list[str],
    split: dict[str, np.ndarray] | None,
) -> dict[str, Any]:
    blocks: list[np.ndarray] = []
    names: list[str] = []
    means: list[np.ndarray] = []
    stds: list[np.ndarray] = []
    composition_metadata: dict[str, Any] | None = None

    if config.get("features", {}).get("descriptors", {}).get("enabled", False):
        raw, block_names = rdkit_descriptors(smiles)
        block, mean, std = _maybe_standardize_feature_block(raw, split, standardize=split is not None)
        blocks.append(block)
        names.extend(block_names)
        means.append(mean)
        stds.append(std)

    comp_cfg = config.get("features", {}).get("composition", {})
    if comp_cfg.get("enabled", False):
        mode = str(comp_cfg.get("mode", "element_counts"))
        element_source = comp_cfg.get("elements")
        if element_source is None and split is not None:
            train_smiles = [smiles[int(index)] for index in split["train"]]
            _, _, elements = molecular_composition_features(train_smiles, mode)
        else:
            elements = list(element_source) if element_source is not None else None
        raw, block_names, elements = molecular_composition_features(smiles, mode, elements=elements)
        should_standardize = bool(comp_cfg.get("standardize", mode != "element_presence")) and mode != "element_presence"
        block, mean, std = _maybe_standardize_feature_block(raw, split, standardize=should_standardize)
        blocks.append(block)
        names.extend(block_names)
        means.append(mean)
        stds.append(std)
        composition_metadata = {
            "enabled": True,
            "mode": mode,
            "elements": elements,
            "feature_names": block_names,
            "standardized": bool(should_standardize and split is not None),
            "element_source": "train_split" if split is not None and element_source is None else "config_or_full_dataset",
        }

    if blocks:
        descriptors = np.concatenate(blocks, axis=1).astype(np.float32)
        descriptor_mean = np.concatenate(means).astype(np.float32)
        descriptor_std = np.concatenate(stds).astype(np.float32)
    else:
        descriptors = np.empty((len(smiles), 0), dtype=np.float32)
        descriptor_mean = np.empty((0,), dtype=np.float32)
        descriptor_std = np.empty((0,), dtype=np.float32)
    return {
        "descriptors": descriptors,
        "descriptor_names": names,
        "descriptor_mean": descriptor_mean,
        "descriptor_std": descriptor_std,
        "composition_metadata": composition_metadata or {"enabled": False},
    }


def _maybe_standardize_feature_block(
    raw: np.ndarray,
    split: dict[str, np.ndarray] | None,
    *,
    standardize: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if raw.shape[1] == 0:
        return raw.astype(np.float32), np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.float32)
    if split is None or not standardize:
        return (
            raw.astype(np.float32),
            np.zeros((raw.shape[1],), dtype=np.float32),
            np.ones((raw.shape[1],), dtype=np.float32),
        )
    train_block, val_block, test_block, mean, std = standardize_train_val_test(
        raw[split["train"]],
        raw[split["val"]],
        raw[split["test"]],
    )
    block = np.zeros_like(raw, dtype=np.float32)
    block[split["train"]] = train_block
    block[split["val"]] = val_block
    block[split["test"]] = test_block
    return block, mean.astype(np.float32), std.astype(np.float32)


def _load_explicit_split_indices(path: Path, n_samples: int) -> dict[str, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(f"Explicit split index file not found: {path}")
    if path.suffix.lower() == ".json":
        with path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        split = {name: np.asarray(raw[name], dtype=np.int64) for name in ("train", "val", "test")}
    else:
        with np.load(path, allow_pickle=False) as data:
            split = {name: np.asarray(data[f"{name}_idx"], dtype=np.int64) for name in ("train", "val", "test")}

    seen: dict[int, str] = {}
    for name, indices in split.items():
        if indices.ndim != 1:
            raise ValueError(f"Split {name!r} in {path} is not one-dimensional.")
        if np.any(indices < 0) or np.any(indices >= n_samples):
            raise ValueError(f"Split {name!r} in {path} contains indices outside [0, {n_samples}).")
        if len(np.unique(indices)) != len(indices):
            raise ValueError(f"Split {name!r} in {path} contains duplicate indices.")
        for index in indices.tolist():
            previous = seen.get(int(index))
            if previous is not None:
                raise ValueError(f"Index {index} appears in both {previous!r} and {name!r} in {path}.")
            seen[int(index)] = name
        split[name] = np.sort(indices.astype(np.int64))
    return split


def read_qme14s_smiles(path: Path, dataset_path: str | None = None) -> list[str]:
    if path.suffix.lower() in {".csv", ".tsv"}:
        sep = "\t" if path.suffix.lower() == ".tsv" else ","
        df = pd.read_csv(path, sep=sep)
        for candidate in ("smiles", "SMILES", "canonical_smiles", "smi"):
            if candidate in df.columns:
                return df[candidate].astype(str).tolist()
        raise ValueError(f"No SMILES-like column found in {path}.")
    if path.suffix.lower() not in {".h5", ".hdf5"}:
        raise ValueError(f"Unsupported QMe14S metadata format: {path}")
    try:
        import h5py
    except ImportError as exc:
        raise ImportError("Reading QMe14S HDF5 metadata requires h5py. Install it with `pip install h5py`.") from exc
    with h5py.File(path, "r") as h5:
        if dataset_path:
            return _decode_hdf5_strings(h5[dataset_path][()])
        candidates: list[tuple[str, list[str]]] = []
        h5.visititems(lambda name, obj: _collect_string_dataset(name, obj, candidates))
        if not candidates:
            raise ValueError(f"No string SMILES dataset found in {path}. Set data.smiles_dataset explicitly.")
        candidates.sort(key=lambda item: _smiles_key_score(item[0]), reverse=True)
        return candidates[0][1]


def read_qme14s_broadened(path: Path, max_samples: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    if path.suffix.lower() != ".zip":
        return read_broadened_csv(path, max_samples=None)
    with zipfile.ZipFile(path) as zf:
        csv_names = [name for name in zf.namelist() if name.lower().endswith(".csv")]
        if not csv_names:
            raise ValueError(f"No CSV file found inside {path}.")
        csv_names = sorted(csv_names)
        if max_samples is not None:
            csv_names = csv_names[:max_samples]
        rows = []
        for name in csv_names:
            lines = zf.open(name).read().decode("utf-8", "replace").splitlines()
            vector_line = next((line for line in reversed(lines) if line.strip()), "")
            if not vector_line:
                raise ValueError(f"No broadened spectrum line found in {name} inside {path}.")
            rows.append(np.asarray([float(value) for value in vector_line.split(",") if value.strip()], dtype=np.float32))
    lengths = {len(row) for row in rows}
    if len(lengths) != 1:
        raise ValueError(f"Inconsistent QMe14S spectrum lengths in {path}: {sorted(lengths)[:10]}")
    spectra = np.stack(rows).astype(np.float32)
    frequency = np.linspace(500.0, 4000.0, spectra.shape[1], dtype=np.float32)
    return spectra, frequency


def read_qme14s_zip_smiles(path: Path, max_samples: int | None = None) -> list[str]:
    with zipfile.ZipFile(path) as zf:
        csv_names = sorted(name for name in zf.namelist() if name.lower().endswith(".csv"))
        if max_samples is not None:
            csv_names = csv_names[:max_samples]
        smiles = []
        for name in csv_names:
            with zf.open(name) as raw:
                first = raw.readline().decode("utf-8", "replace").strip()
            if not first:
                raise ValueError(f"No SMILES line found in {name} inside {path}.")
            smiles.append(first)
    return smiles


def _load_qme14s_processed_inputs(config: dict[str, Any]) -> dict[str, Any]:
    data_cfg = config["data"]
    raw_dir = Path(data_cfg.get("raw_dir", "data/raw/qme14s"))
    qme_paths = _qme14s_paths(raw_dir, data_cfg.get("qme14s_paths", {}))

    max_samples = data_cfg.get("max_samples")
    max_samples_int = int(max_samples) if max_samples else None
    if data_cfg.get("smiles_from_spectra", True) and qme_paths["ir"].suffix.lower() == ".zip":
        smiles = read_qme14s_zip_smiles(qme_paths["ir"], max_samples=max_samples_int)
    else:
        smiles = read_qme14s_smiles(qme_paths["metadata"], data_cfg.get("smiles_dataset"))
        if max_samples_int:
            smiles = smiles[:max_samples_int]
    ir, frequency = read_qme14s_broadened(qme_paths["ir"], max_samples=max_samples_int)
    raman, raman_frequency = read_qme14s_broadened(qme_paths["raman"], max_samples=max_samples_int)
    if not np.array_equal(frequency, raman_frequency):
        raise ValueError("QMe14S IR and Raman broadened frequency axes differ.")
    raw_grid_metadata = {
        "n_bins": int(len(frequency)),
        "minimum_cm1": float(frequency.min()),
        "maximum_cm1": float(frequency.max()),
        "mean_spacing_cm1": float(np.diff(frequency).mean()),
        "spacing_sd_cm1": float(np.diff(frequency).std()),
        "aggregation_size": int(data_cfg.get("resample_step", 1) or 1),
        "aggregation_method": str(data_cfg.get("resample_method", "mean")),
        "aggregation_remainder": int(len(frequency) % int(data_cfg.get("resample_step", 1) or 1)),
    }
    ir, raman, alignment_metadata = _align_static_spectra_to_smiles(smiles, ir, raman)

    raw_indices = np.arange(len(smiles), dtype=np.int64)
    smiles, ir, raman, raw_indices, quality_metadata = _apply_quality_filter(
        smiles=smiles,
        ir=ir,
        raman=raman,
        frequency=frequency,
        data_cfg=data_cfg,
        raw_indices=raw_indices,
    )
    ir, raman, frequency = _postprocess_qme14s_spectra(ir, raman, frequency, data_cfg)
    return {
        "raw_dir": raw_dir,
        "qme_paths": qme_paths,
        "smiles": smiles,
        "ir": ir,
        "raman": raman,
        "frequency": frequency,
        "raw_indices": raw_indices,
        "quality_metadata": quality_metadata,
        "alignment_metadata": alignment_metadata,
        "raw_grid_metadata": raw_grid_metadata,
    }


def read_qme14s_graphs(
    metadata_path: Path,
    raw_indices: np.ndarray,
    include_coords: bool,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray] | None]:
    try:
        import h5py
    except ImportError as exc:
        raise ImportError("Reading QMe14S graph arrays requires h5py. Install it with `pip install h5py`.") from exc

    atom_numbers: list[np.ndarray] = []
    adjacencies: list[np.ndarray] = []
    coords: list[np.ndarray] | None = [] if include_coords else None
    with h5py.File(metadata_path, "r") as h5:
        for raw_index in raw_indices.astype(np.int64):
            group_name = f"data_{int(raw_index)}"
            if group_name not in h5:
                raise KeyError(f"QMe14S metadata is missing {group_name}.")
            group = h5[group_name]
            atom_z = np.asarray(group["z"][()], dtype=np.int64)
            edge_index = np.asarray(group["edge_index"][()], dtype=np.int64)
            adjacency = np.zeros((len(atom_z), len(atom_z)), dtype=np.float32)
            if edge_index.size:
                if edge_index.shape[0] != 2:
                    raise ValueError(f"Expected edge_index shape (2, n_edges) in {group_name}, got {edge_index.shape}.")
                adjacency[edge_index[0], edge_index[1]] = 1.0
            atom_numbers.append(atom_z)
            adjacencies.append(adjacency)
            if coords is not None:
                coords.append(np.asarray(group["pos"][()], dtype=np.float32))
    return atom_numbers, adjacencies, coords


def _split_labels(n_samples: int, split: dict[str, np.ndarray]) -> list[str]:
    labels = np.full(n_samples, "", dtype=object)
    for name, indices in split.items():
        labels[indices] = name
    return labels.astype(str).tolist()


def _postprocess_qme14s_spectra(
    ir: np.ndarray, raman: np.ndarray, frequency: np.ndarray, data_cfg: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    target_cfg = data_cfg.get("target_frequency")
    if not target_cfg:
        return _postprocess_spectra(ir, raman, frequency, data_cfg)
    target = np.arange(
        float(target_cfg.get("min_cm1", 500.0)),
        float(target_cfg.get("max_cm1", 4000.0)) + 0.5 * float(target_cfg.get("step_cm1", 5.0)),
        float(target_cfg.get("step_cm1", 5.0)),
        dtype=np.float32,
    )
    ir_interp = np.vstack([np.interp(target, frequency, row).astype(np.float32) for row in ir])
    raman_interp = np.vstack([np.interp(target, frequency, row).astype(np.float32) for row in raman])
    from spectra_translator.data.spectra import normalize_spectra

    normalization = data_cfg.get("normalization", "max")
    return normalize_spectra(ir_interp, normalization), normalize_spectra(raman_interp, normalization), target


def _align_static_spectra_to_smiles(
    smiles: list[str],
    ir: np.ndarray,
    raman: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    n = len(smiles)
    metadata = {
        "smiles_count": int(n),
        "input_ir_rows": int(len(ir)),
        "input_raman_rows": int(len(raman)),
        "truncated_ir_to_smiles_count": False,
        "truncated_raman_to_smiles_count": False,
    }
    if len(ir) < n or len(raman) < n:
        raise ValueError(f"QMe14S spectra shorter than SMILES metadata: smiles={n} ir={len(ir)} raman={len(raman)}")
    if len(ir) > n:
        ir = ir[:n]
        metadata["truncated_ir_to_smiles_count"] = True
    if len(raman) > n:
        raman = raman[:n]
        metadata["truncated_raman_to_smiles_count"] = True
    return ir, raman, metadata


def write_similarity_bins(
    qme14s_npz: str | Path,
    qm9s_reference: dict[str, Any],
    output_csv: str | Path,
    radius: int = 2,
    n_bits: int = 2048,
) -> Path:
    from rdkit import DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    from spectra_translator.data.features import require_rdkit

    Chem, *_ = require_rdkit()
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    data = np.load(qme14s_npz, allow_pickle=True)
    qme_smiles = data["smiles"].astype(str).tolist()
    test_idx = data["test_idx"].astype(np.int64)
    qm9s_smiles = _load_qm9s_smiles(qm9s_reference)
    qm9s_fps = [generator.GetFingerprint(Chem.MolFromSmiles(smi)) for smi in qm9s_smiles]

    rows = []
    for dataset_index in test_idx:
        smi = qme_smiles[int(dataset_index)]
        fp = generator.GetFingerprint(Chem.MolFromSmiles(smi))
        similarities = DataStructs.BulkTanimotoSimilarity(fp, qm9s_fps)
        nearest = float(max(similarities)) if similarities else 0.0
        rows.append(
            {
                "dataset_index": int(dataset_index),
                "smiles": smi,
                "nearest_qm9s_tanimoto": nearest,
                "similarity_bin": similarity_bin(nearest),
            }
        )
    out = Path(output_csv)
    ensure_dir(out.parent)
    pd.DataFrame(rows).to_csv(out, index=False)
    return out


def similarity_bin(value: float) -> str:
    if value >= 0.8:
        return "high"
    if value >= 0.5:
        return "medium"
    return "low"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_download_files(cfg: dict[str, Any]) -> list[dict[str, str]]:
    if cfg.get("files"):
        return [{"url": str(item["url"]), "filename": str(item.get("filename", ""))} for item in cfg["files"]]
    article_id = cfg.get("figshare_article_id")
    doi = cfg.get("figshare_doi") or cfg.get("doi")
    if doi and not article_id:
        article_id = _figshare_article_id_from_doi(str(doi))
    if not article_id:
        share_url = cfg.get("figshare_share_url") or cfg.get("share_url")
        if share_url:
            article_id, private_link = parse_figshare_share_url(str(share_url))
            if article_id:
                return _resolve_figshare_article_files(article_id, private_link=private_link)
            raise ValueError(
                "Figshare share URLs do not expose per-file download URLs through the public API in this "
                "environment. Open the share page, copy direct download URLs for IR_broaden.csv, "
                "Raman_broaden.csv, and OPT_186102.h5 into qme14s.files, then rerun the downloader. "
                f"Share URL: {share_url}"
            )
        raise ValueError(
            "QMe14S download config must include files, figshare_article_id, figshare_doi, or figshare_share_url."
        )
    return _resolve_figshare_article_files(str(article_id), private_link=None)


def _resolve_figshare_article_files(article_id: str, private_link: str | None) -> list[dict[str, str]]:
    query = f"?private_link={urllib.parse.quote(private_link)}" if private_link else ""
    url = f"{FIGSHARE_API}/articles/{article_id}{query}"
    try:
        with urllib.request.urlopen(url) as response:
            article = json.loads(response.read().decode("utf-8"))
    except Exception as exc:
        if private_link:
            raise ValueError(
                "Could not resolve the Figshare private-link article through the public API. "
                "Use direct file URLs in qme14s.files for IR_broaden.csv, Raman_broaden.csv, and OPT_186102.h5."
            ) from exc
        raise
    selected = []
    for item in article.get("files", []):
        name = str(item.get("name", ""))
        if _is_needed_qme14s_file(name):
            selected.append({"url": str(item["download_url"]), "filename": name})
    if not selected:
        raise ValueError(f"Figshare article {article_id} did not expose the expected QMe14S static files.")
    return selected


def parse_figshare_share_url(url: str) -> tuple[str | None, str | None]:
    parsed = urllib.parse.urlparse(url)
    private_link = None
    if parsed.path.startswith("/s/"):
        private_link = parsed.path.rstrip("/").split("/")[-1]
    query = urllib.parse.parse_qs(parsed.query)
    if query.get("private_link"):
        private_link = query["private_link"][0]
    match = re.search(r"/articles/(?:[^/]+/)?(?:[^/]+/)?(\d+)", parsed.path)
    article_id = match.group(1) if match else None
    return article_id, private_link


def _figshare_article_id_from_doi(doi: str) -> str:
    query = urllib.parse.urlencode({"search_for": doi})
    with urllib.request.urlopen(f"{FIGSHARE_API}/articles?{query}") as response:
        rows = json.loads(response.read().decode("utf-8"))
    for row in rows:
        if str(row.get("doi", "")).lower() == doi.lower() or doi.lower() in str(row).lower():
            return str(row["id"])
    raise ValueError(f"Could not resolve Figshare article ID for DOI {doi!r}.")


def _download_url(url: str, destination: Path) -> None:
    url = normalize_figshare_download_url(url)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(destination.suffix + ".part")
    with urllib.request.urlopen(url) as response, tmp.open("wb") as f:
        if response.status == 202 and int(response.headers.get("content-length") or 0) == 0:
            raise RuntimeError(
                "Figshare returned an empty 202 response. Use the file-host form "
                "`https://ndownloader.figshare.com/files/<file_id>?private_link=<token>`."
            )
        shutil.copyfileobj(response, f)
    tmp.replace(destination)


def normalize_figshare_download_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    if parsed.netloc == "figshare.com" and parsed.path.startswith("/ndownloader/files/"):
        return urllib.parse.urlunparse(parsed._replace(netloc="ndownloader.figshare.com", path=parsed.path.replace("/ndownloader", "", 1)))
    return url


def _source_metadata(cfg: dict[str, Any]) -> dict[str, Any]:
    return {
        "figshare_article_id": cfg.get("figshare_article_id"),
        "figshare_doi": cfg.get("figshare_doi") or cfg.get("doi"),
        "figshare_share_url": cfg.get("figshare_share_url") or cfg.get("share_url"),
        "file_count": len(cfg.get("files", [])),
    }


def _is_needed_qme14s_file(name: str) -> bool:
    lower = name.lower()
    return (
        lower in {item.lower() for names in DEFAULT_QME14S_FILES.values() for item in names}
        or "readme" in lower
    )


def _qme14s_paths(raw_dir: Path, configured: dict[str, str]) -> dict[str, Path]:
    paths = {key: _resolve_qme14s_path(raw_dir, value, DEFAULT_QME14S_FILES[key]) for key, value in configured.items()}
    for key in DEFAULT_QME14S_FILES:
        paths.setdefault(key, _find_first_existing(raw_dir, DEFAULT_QME14S_FILES[key]))
    return paths


def _resolve_qme14s_path(raw_dir: Path, configured: str, fallback_names: tuple[str, ...]) -> Path:
    if not configured:
        return _find_first_existing(raw_dir, fallback_names)
    path = Path(configured)
    if path.is_absolute() and path.exists():
        return path
    raw_path = raw_dir / path
    if raw_path.exists():
        return raw_path
    by_name = raw_dir / path.name
    if by_name.exists():
        return by_name
    if path.exists():
        return path
    return _find_first_existing(raw_dir, fallback_names)


def _find_first_existing(root: Path, names: tuple[str, ...]) -> Path:
    for name in names:
        path = root / name
        if path.exists():
            return path
    raise FileNotFoundError(f"Could not find any of {names} under {root}.")


def _collect_string_dataset(name: str, obj: Any, candidates: list[tuple[str, list[str]]]) -> None:
    try:
        import h5py
    except ImportError:
        return
    if not isinstance(obj, h5py.Dataset):
        return
    if not any(keyword in name.lower() for keyword in SMILES_KEYWORDS):
        return
    try:
        values = _decode_hdf5_strings(obj[()])
    except (TypeError, UnicodeDecodeError, ValueError):
        return
    if values:
        candidates.append((name, values))


def _decode_hdf5_strings(values: Any) -> list[str]:
    arr = np.asarray(values)
    if arr.ndim > 1:
        arr = arr.reshape(-1)
    out = []
    for value in arr.tolist():
        if isinstance(value, bytes):
            out.append(value.decode("utf-8"))
        elif isinstance(value, str):
            out.append(value)
        else:
            raise TypeError("Not a string dataset.")
    return out


def _smiles_key_score(name: str) -> int:
    lower = name.lower()
    score = 0
    if "smiles" in lower:
        score += 10
    if "canonical" in lower:
        score += 4
    if lower.endswith("smiles"):
        score += 2
    return score


def _load_qm9s_canonical_smiles(reference_cfg: dict[str, Any]) -> set[str]:
    return set(canonical_smiles(_load_qm9s_smiles(reference_cfg)))


def _load_qm9s_smiles(reference_cfg: dict[str, Any]) -> list[str]:
    if not reference_cfg:
        return []
    required = bool(reference_cfg.get("required", True))
    processed = reference_cfg.get("processed_npz")
    if processed:
        if not Path(processed).exists():
            if required:
                raise FileNotFoundError(processed)
            return []
        data = np.load(processed, allow_pickle=True)
        return data["smiles"].astype(str).tolist()
    csv_zip = reference_cfg.get("csv_zip", "data/raw/qm9s/qm9s_csv.zip")
    if not Path(csv_zip).exists():
        if required:
            raise FileNotFoundError(csv_zip)
        return []
    return read_qm9s_smiles_from_zip(Path(csv_zip), max_samples=None)
