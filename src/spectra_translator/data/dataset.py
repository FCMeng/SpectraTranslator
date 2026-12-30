from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from torch.utils.data import Dataset, get_worker_info

from spectra_translator.data.smiles import (
    FormulaTokenizer,
    SelfiesTokenizer,
    SmilesTokenizer,
    normalize_sequence_representation,
)
from spectra_translator.metrics import detect_distinct_peaks
from spectra_translator.noise import apply_source_corruption_config


Direction = Literal["ir_to_raman", "raman_to_ir"]


class SpectraDataset(Dataset):
    def __init__(
        self,
        npz_path: str | Path,
        split: str,
        direction: Direction,
        source_perturbation: dict[str, Any] | None = None,
        source_transform: dict[str, Any] | None = None,
        source_augmentation: dict[str, Any] | None = None,
        structure_perturbation: dict[str, Any] | None = None,
        smiles_tokenizer: dict[str, Any] | None = None,
        structure_path: str | Path | None = None,
        split_indices_path: str | Path | None = None,
        seed: int = 42,
    ):
        data = np.load(npz_path, allow_pickle=True)
        split_data = np.load(split_indices_path, allow_pickle=True) if split_indices_path else data
        indices = split_data[f"{split}_idx"]
        if direction == "ir_to_raman":
            source = data["ir"][indices]
            target = data["raman"][indices]
        elif direction == "raman_to_ir":
            source = data["raman"][indices]
            target = data["ir"][indices]
        else:
            raise ValueError(f"Unknown task direction: {direction}")
        structure_data = np.load(structure_path, allow_pickle=True) if structure_path else data
        fingerprint = structure_data["fingerprint"][indices]
        fingerprint = maybe_shuffle_fingerprint(fingerprint, structure_perturbation, seed=seed, split=split)
        descriptors_all = np.asarray(structure_data["descriptors"], dtype=np.float32)
        train_indices = np.asarray(split_data["train_idx"], dtype=np.int64)
        if "drop_zero_train_columns" in structure_data and bool(
            np.asarray(structure_data["drop_zero_train_columns"]).item()
        ):
            descriptors_all = descriptors_all[:, np.any(np.abs(descriptors_all[train_indices]) > 0, axis=0)]
        if "standardize" in structure_data and bool(np.asarray(structure_data["standardize"]).item()):
            mean = descriptors_all[train_indices].mean(axis=0)
            std = descriptors_all[train_indices].std(axis=0)
            std = np.where(std < 1e-8, 1.0, std)
            descriptors = ((descriptors_all[indices] - mean) / std).astype(np.float32)
        else:
            descriptors = descriptors_all[indices]
        structure = np.concatenate([fingerprint, descriptors], axis=1).astype(np.float32)

        source = perturb_source(source, data["frequency"], source_perturbation, seed=seed, split=split)
        source = transform_source(source, data["frequency"], source_transform)
        self.source = torch.from_numpy(source.astype(np.float32))
        self.frequency = torch.from_numpy(data["frequency"].astype(np.float32))
        self.source_augmentation = source_augmentation if split == "train" else None
        self.augmentation_seed = int(seed)
        self._augmentation_rng: np.random.Generator | None = None
        self.target = torch.from_numpy(target.astype(np.float32))
        self.structure = torch.from_numpy(structure)
        self.smiles_tokens: torch.Tensor | None = None
        self.smiles_mask: torch.Tensor | None = None
        self.smiles_vocab_size = 0
        self.smiles_tokenizer_config: dict[str, Any] | None = None
        self.smiles_sequence_metadata: dict[str, Any] | None = None
        if smiles_tokenizer and smiles_tokenizer.get("enabled", False):
            representation = normalize_sequence_representation(smiles_tokenizer.get("sequence_representation", "smiles"))
            tokenizer_cls = {
                "smiles": SmilesTokenizer,
                "selfies": SelfiesTokenizer,
                "formula": FormulaTokenizer,
            }[representation]
            if smiles_tokenizer.get("token_to_id") or smiles_tokenizer.get("vocab"):
                tokenizer = tokenizer_cls.from_config({**smiles_tokenizer, "sequence_representation": representation})
            else:
                train_indices = split_data["train_idx"]
                train_smiles = data["smiles"][train_indices].astype(str).tolist()
                tokenizer = tokenizer_cls.fit(
                    train_smiles,
                    max_length=int(smiles_tokenizer.get("max_length", 128)),
                    sequence_representation=representation,
                    vocabulary_size=smiles_tokenizer.get("vocabulary_size"),
                )
            token_rows = []
            mask_rows = []
            sequence_lengths = []
            for smi in data["smiles"][indices].astype(str):
                sequence_lengths.append(tokenizer.token_count(smi))
                tokens, mask = tokenizer.encode(smi)
                if smiles_tokenizer.get("null_sequence", False):
                    tokens = np.full(tokenizer.max_length, tokenizer.token_to_id["<pad>"], dtype=np.int64)
                    mask = np.zeros(tokenizer.max_length, dtype=np.float32)
                    tokens[:2] = [tokenizer.token_to_id["<cls>"], tokenizer.token_to_id["<unk>"]]
                    mask[:2] = 1.0
                token_rows.append(tokens)
                mask_rows.append(mask)
            self.smiles_tokens = torch.as_tensor(np.stack(token_rows), dtype=torch.long)
            self.smiles_mask = torch.as_tensor(np.stack(mask_rows), dtype=torch.float32)
            self.smiles_vocab_size = tokenizer.vocab_size
            self.smiles_tokenizer_config = tokenizer.to_config()
            lengths = np.asarray(sequence_lengths, dtype=np.int64)
            self.smiles_sequence_metadata = {
                "sequence_representation": tokenizer.sequence_representation,
                "max_length": int(tokenizer.max_length),
                "vocab_size": int(tokenizer.vocab_size),
                "max_observed_length": int(lengths.max()) if lengths.size else 0,
                "mean_observed_length": float(lengths.mean()) if lengths.size else 0.0,
                "truncation_rate": float(np.mean(lengths > tokenizer.max_length)) if lengths.size else 0.0,
                "null_sequence": bool(smiles_tokenizer.get("null_sequence", False)),
            }

    @property
    def spectrum_length(self) -> int:
        return int(self.source.shape[1])

    @property
    def structure_dim(self) -> int:
        return int(self.structure.shape[1])

    def __len__(self) -> int:
        return int(self.source.shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        source = self.source[idx]
        if self.source_augmentation and self.source_augmentation.get("enabled", False):
            if self._augmentation_rng is None:
                worker = get_worker_info()
                worker_seed = int(worker.seed) if worker is not None else self.augmentation_seed
                self._augmentation_rng = np.random.default_rng(worker_seed)
            source = perturb_source_tensor(
                source,
                self.frequency,
                self.source_augmentation,
                rng=self._augmentation_rng,
            )
        item = {
            "source": source,
            "structure": self.structure[idx],
            "target": self.target[idx],
        }
        if self.smiles_tokens is not None and self.smiles_mask is not None:
            item["smiles_tokens"] = self.smiles_tokens[idx]
            item["smiles_mask"] = self.smiles_mask[idx]
        return item


def maybe_shuffle_fingerprint(
    fingerprint: np.ndarray,
    cfg: dict[str, Any] | None,
    *,
    seed: int,
    split: str,
) -> np.ndarray:
    if not cfg or not cfg.get("shuffle_fingerprint", False):
        return fingerprint
    if fingerprint.ndim != 2 or fingerprint.shape[0] == 0:
        return fingerprint
    offsets = {"train": 0, "val": 10_000, "test": 20_000}
    rng = np.random.default_rng(seed + int(offsets.get(split, 30_000)) + int(cfg.get("shuffle_seed_offset", 7919)))
    order = rng.permutation(fingerprint.shape[0])
    return fingerprint[order]


def perturb_source(
    source: np.ndarray,
    frequency: np.ndarray,
    cfg: dict[str, Any] | None,
    seed: int,
    split: str,
) -> np.ndarray:
    return np.asarray(
        apply_source_corruption_config(source, frequency, cfg, seed=seed, split=split),
        dtype=np.float32,
    )


def perturb_source_tensor(
    source: torch.Tensor,
    frequency: torch.Tensor,
    cfg: dict[str, Any],
    *,
    rng: np.random.Generator,
) -> torch.Tensor:
    return apply_source_corruption_config(source, frequency, cfg, rng=rng)


def transform_source(
    source: np.ndarray,
    frequency: np.ndarray,
    cfg: dict[str, Any] | None,
) -> np.ndarray:
    if not cfg or not cfg.get("enabled", False):
        return np.asarray(source, dtype=np.float32)
    transform_type = str(cfg.get("type", "identity"))
    if transform_type == "identity":
        return np.asarray(source, dtype=np.float32)
    if transform_type == "zero":
        return np.zeros_like(source, dtype=np.float32)
    if transform_type != "peak_mask":
        raise ValueError(f"Unknown source_transform.type={transform_type!r}")

    out = np.zeros_like(source, dtype=np.float32)
    for row, spectrum in enumerate(np.asarray(source)):
        peaks = detect_distinct_peaks(
            spectrum,
            frequency,
            height=float(cfg.get("height", 0.05)),
            prominence=float(cfg.get("prominence", 0.02)),
            min_separation_cm1=float(cfg.get("min_separation_cm1", 20.0)),
        )
        out[row, peaks] = 1.0
    return out
