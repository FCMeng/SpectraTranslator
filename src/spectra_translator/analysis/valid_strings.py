from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from spectra_translator.analysis.common import analysis_dirs, run_rows
from spectra_translator.config import load_config
from spectra_translator.data.dataset import SpectraDataset
from spectra_translator.data.features import require_rdkit
from spectra_translator.data.smiles import SelfiesTokenizer, SmilesTokenizer
from spectra_translator.training import _forward_model, build_model
from spectra_translator.utils import get_device


STRING_MODELS = ("smiles_st", "smiles_cross_st", "selfies_st", "selfies_cross_st")


def analyze_valid_strings(config: dict[str, Any]) -> list[Path]:
    settings = config["valid_strings"]
    n_enumerations = int(settings["enumerations_per_molecule"])
    subset_size = int(settings["subset_size"])
    seed = int(settings["seed"])
    rows = [
        row for row in run_rows(config, "matched_final") if row["model"] in STRING_MODELS and int(row["seed"]) == 42
    ]
    output_rows = []
    for row in rows:
        run_config = load_config(row["config_path"])
        dataset_path = Path(run_config["data"]["processed_dir"]) / "dataset.npz"
        raw = np.load(dataset_path, allow_pickle=True)
        dataset = SpectraDataset(
            dataset_path,
            "test",
            row["direction"],
            smiles_tokenizer=run_config["data"]["smiles_tokenizer"],
            structure_path=run_config["data"].get("structure_path"),
            seed=42,
        )
        checkpoint = torch.load(Path(row["output_dir"]) / "best.pt", map_location="cpu", weights_only=False)
        tokenizer_cfg = checkpoint["smiles_tokenizer"]
        tokenizer_cls = SelfiesTokenizer if tokenizer_cfg["sequence_representation"] == "selfies" else SmilesTokenizer
        tokenizer = tokenizer_cls.from_config(tokenizer_cfg)
        test_smiles = raw["smiles"][raw["test_idx"]].astype(str)
        subset = stratified_subset(test_smiles.tolist(), min(subset_size, len(test_smiles)), seed)
        randomized = randomized_smiles(test_smiles[subset].tolist(), n_enumerations, seed)
        device = get_device(run_config["train"].get("device", "cuda"))
        model = build_model(run_config, dataset.spectrum_length, dataset.structure_dim, dataset.smiles_vocab_size).to(device)
        model.load_state_dict(checkpoint["model_state"])
        model.eval()
        errors = np.zeros((len(subset), n_enumerations + 1), dtype=np.float32)
        truncation = np.zeros_like(errors, dtype=bool)
        all_notations = [test_smiles[subset].tolist(), *[[values[index] for values in randomized] for index in range(n_enumerations)]]
        with torch.no_grad():
            for enumeration, notations in enumerate(all_notations):
                token_rows, mask_rows = [], []
                for sample, notation in enumerate(notations):
                    truncation[sample, enumeration] = tokenizer.token_count(notation) > tokenizer.max_length
                    tokens, mask = tokenizer.encode(notation)
                    token_rows.append(tokens)
                    mask_rows.append(mask)
                for start in range(0, len(subset), 256):
                    selected = subset[start : start + 256]
                    source = dataset.source[selected].to(device)
                    structure = dataset.structure[selected].to(device)
                    batch = {
                        "source": source,
                        "structure": structure,
                        "smiles_tokens": torch.as_tensor(np.stack(token_rows[start : start + 256]), dtype=torch.long),
                        "smiles_mask": torch.as_tensor(np.stack(mask_rows[start : start + 256]), dtype=torch.float32),
                    }
                    prediction = _forward_model(model, batch, source, structure, device).cpu().numpy()
                    target = dataset.target[selected].numpy()
                    errors[start : start + len(selected), enumeration] = np.sqrt(np.mean((prediction - target) ** 2, axis=1))
        canonical = errors[:, 0]
        random_error = errors[:, 1:].mean(axis=1)
        output_rows.append(
            {
                "model": row["model"],
                "direction": row["direction"],
                "n_molecules": len(subset),
                "n_enumerations": n_enumerations,
                "canonical_rmse_mean": canonical.mean(),
                "randomized_rmse_mean": random_error.mean(),
                "mean_degradation": np.mean(random_error - canonical),
                "enumeration_variance": np.mean(np.var(errors[:, 1:], axis=1)),
                "canonical_truncation_rate": truncation[:, 0].mean(),
                "randomized_truncation_rate": truncation[:, 1:].mean(),
            }
        )
    table = pd.DataFrame(output_rows)
    analysis_dir, tables_dir = analysis_dirs(config, "valid_strings")
    primary = analysis_dir / "valid_enumeration_summary.csv"
    publication = tables_dir / "valid_string_enumeration.csv"
    table.to_csv(primary, index=False)
    table.to_csv(publication, index=False)
    return [primary, publication]


def randomized_smiles(smiles: list[str], count: int, seed: int) -> list[list[str]]:
    Chem, *_ = require_rdkit()
    output = []
    for index, value in enumerate(smiles):
        mol = Chem.MolFromSmiles(value)
        try:
            variants = list(Chem.MolToRandomSmilesVect(mol, count, randomSeed=seed + index))
        except AttributeError:
            variants = [Chem.MolToSmiles(mol, canonical=False, doRandom=True) for _ in range(count)]
        output.append(variants)
    return output


def stratified_subset(smiles: list[str], size: int, seed: int) -> np.ndarray:
    Chem, *_ = require_rdkit()
    heavy_atoms = np.asarray([Chem.MolFromSmiles(value).GetNumHeavyAtoms() for value in smiles])
    bins = pd.qcut(heavy_atoms, q=min(10, len(np.unique(heavy_atoms))), labels=False, duplicates="drop")
    rng = np.random.default_rng(seed)
    selected: list[int] = []
    for bin_id in sorted(np.unique(bins)):
        members = np.flatnonzero(bins == bin_id)
        n = min(len(members), int(np.ceil(size * len(members) / len(smiles))))
        selected.extend(rng.choice(members, size=n, replace=False).tolist())
    if len(selected) > size:
        selected = rng.choice(selected, size=size, replace=False).tolist()
    return np.asarray(sorted(selected), dtype=int)
