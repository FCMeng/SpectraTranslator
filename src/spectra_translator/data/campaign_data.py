from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from spectra_translator.data.features import molecular_composition_features, morgan_fingerprints
from spectra_translator.data.smiles import audit_selfies_conversion
from spectra_translator.provenance import canonical_hash, sha256_file
from spectra_translator.utils import ensure_dir, save_json


COMPOSITION_MODES = ("element_presence", "element_counts", "formula_counts")


def write_split_manifest(dataset_path: str | Path, output_path: str | Path) -> dict[str, Any]:
    data = np.load(dataset_path, allow_pickle=True)
    payload: dict[str, Any] = {
        "dataset_sha256": sha256_file(dataset_path),
        "n_samples": int(len(data["smiles"])),
        "splits": {},
    }
    for split in ("train", "val", "test"):
        indices = np.asarray(data[f"{split}_idx"], dtype=np.int64)
        payload["splits"][split] = {
            "size": int(len(indices)),
            "indices_sha256": canonical_hash(indices.tolist()),
            "canonical_smiles_sha256": canonical_hash(data["canonical_smiles"][indices].astype(str).tolist()),
        }
    payload["manifest_sha256"] = canonical_hash(payload)
    save_json(payload, output_path)
    return payload


def materialize_structure_features(processed_dir: str | Path) -> list[Path]:
    root = Path(processed_dir)
    dataset_path = root / "dataset.npz"
    if not dataset_path.exists():
        raise FileNotFoundError(dataset_path)
    data = np.load(dataset_path, allow_pickle=True)
    smiles = data["smiles"].astype(str).tolist()
    train_idx = np.asarray(data["train_idx"], dtype=np.int64)
    outputs: list[Path] = []

    for radius in (1, 2, 3):
        for n_bits in (1024, 2048, 4096):
            destination = ensure_dir(root / "features" / "fingerprints") / f"r{radius}_b{n_bits}.npz"
            fingerprint = morgan_fingerprints(smiles, radius=radius, n_bits=n_bits)
            np.savez_compressed(
                destination,
                fingerprint=fingerprint.astype(np.float32),
                descriptors=np.empty((len(smiles), 0), dtype=np.float32),
            )
            save_json(
                {"type": "morgan", "radius": radius, "n_bits": n_bits, "fit_scope": "stateless"},
                destination.with_suffix(".json"),
            )
            outputs.append(destination)

    train_smiles = [smiles[int(index)] for index in train_idx]
    composition_root = ensure_dir(root / "features" / "composition")
    for mode in COMPOSITION_MODES:
        _, _, elements = molecular_composition_features(train_smiles, mode)
        raw, names, _ = molecular_composition_features(smiles, mode, elements=elements)
        standardize = mode != "element_presence"
        destination = composition_root / f"{mode}.npz"
        np.savez_compressed(
            destination,
            fingerprint=np.empty((len(smiles), 0), dtype=np.float32),
            descriptors=raw.astype(np.float32),
            standardize=np.asarray(standardize),
            drop_zero_train_columns=np.asarray(True),
            elements=np.asarray(elements, dtype=object),
            feature_names=np.asarray(names, dtype=object),
        )
        save_json(
            {
                "type": "composition",
                "mode": mode,
                "elements": elements,
                "feature_names": names,
                "standardized": standardize,
                "fit_scope": "active_training_split_at_dataset_load",
            },
            destination.with_suffix(".json"),
        )
        outputs.append(destination)
    return outputs


def audit_processed_dataset(processed_dir: str | Path) -> dict[str, Any]:
    root = Path(processed_dir)
    data = np.load(root / "dataset.npz", allow_pickle=True)
    frequency = np.asarray(data["frequency"], dtype=np.float64)
    report: dict[str, Any] = {
        "n_samples": int(len(data["smiles"])),
        "spectrum_length": int(len(frequency)),
        "frequency_min_cm1": float(frequency.min()),
        "frequency_max_cm1": float(frequency.max()),
        "frequency_step_mean_cm1": float(np.diff(frequency).mean()),
        "frequency_step_std_cm1": float(np.diff(frequency).std()),
        "split_sizes": {split: int(len(data[f"{split}_idx"])) for split in ("train", "val", "test")},
    }
    metadata_path = root / "metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        report["raw_quality_filter"] = metadata.get("quality_filter", {})
        report["raw_frequency_grid"] = metadata.get("raw_frequency_grid", {})
    for modality in ("ir", "raman"):
        spectra = np.asarray(data[modality], dtype=np.float64)
        maxima = spectra.max(axis=1)
        report[modality] = {
            "nonfinite_values": int((~np.isfinite(spectra)).sum()),
            "exact_zero_maxima": int(np.sum(maxima == 0.0)),
            "near_zero_maxima": int(np.sum(maxima <= 1e-12)),
            "minimum": float(spectra.min()),
            "maximum": float(spectra.max()),
            "maximum_normalization_failures": int(np.sum(np.abs(maxima - 1.0) > 1e-5)),
        }
    canonical = data["canonical_smiles"].astype(str)
    memberships = [set(canonical[data[f"{split}_idx"]]) for split in ("train", "val", "test")]
    report["canonical_smiles_overlap"] = {
        "train_val": len(memberships[0] & memberships[1]),
        "train_test": len(memberships[0] & memberships[2]),
        "val_test": len(memberships[1] & memberships[2]),
    }
    report["selfies_conversion_strategies"] = audit_selfies_conversion(data["smiles"].astype(str))
    report["passed"] = bool(
        report["spectrum_length"] == 700
        and report["ir"]["nonfinite_values"] == 0
        and report["raman"]["nonfinite_values"] == 0
        and report["ir"]["maximum_normalization_failures"] == 0
        and report["raman"]["maximum_normalization_failures"] == 0
        and not any(report["canonical_smiles_overlap"].values())
        and report.get("raw_frequency_grid", {}).get("aggregation_size") == 5
        and report.get("raw_frequency_grid", {}).get("aggregation_remainder") == 0
    )
    return report
