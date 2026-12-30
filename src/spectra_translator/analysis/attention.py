from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from spectra_translator.analysis.common import analysis_dirs, prediction_artifacts, run_rows
from spectra_translator.config import load_config
from spectra_translator.data.dataset import SpectraDataset
from spectra_translator.models import PatchSmilesCrossTokenTranslator
from spectra_translator.training import build_model
from spectra_translator.utils import ensure_dir, get_device


def analyze_attention(config: dict[str, Any]) -> list[Path]:
    rows = [
        row
        for row in run_rows(config, "matched_final")
        if row["model"] in {"smiles_cross_st", "selfies_cross_st"} and int(row["seed"]) == 42
    ]
    analysis_dir, tables_dir = analysis_dirs(config, "attention")
    output_rows = []
    outputs: list[Path] = []
    for row in rows:
        run_config = load_config(row["config_path"])
        dataset_path = Path(run_config["data"]["processed_dir"]) / "dataset.npz"
        dataset = SpectraDataset(
            dataset_path,
            "test",
            row["direction"],
            smiles_tokenizer=run_config["data"]["smiles_tokenizer"],
            structure_path=run_config["data"].get("structure_path"),
            seed=42,
        )
        pred, target, _ = prediction_artifacts(row)
        rmse = np.sqrt(np.mean((pred - target) ** 2, axis=1))
        quantiles = np.quantile(rmse, [0.1, 0.5, 0.9])
        selected = np.asarray([int(np.argmin(np.abs(rmse - value))) for value in quantiles], dtype=int)
        device = get_device(run_config["train"].get("device", "cuda"))
        checkpoint = torch.load(Path(row["output_dir"]) / "best.pt", map_location=device, weights_only=False)
        model = build_model(run_config, dataset.spectrum_length, dataset.structure_dim, dataset.smiles_vocab_size).to(device)
        if not isinstance(model, PatchSmilesCrossTokenTranslator):
            raise TypeError("Attention export requires a string cross-attention model.")
        model.load_state_dict(checkpoint["model_state"])
        model.eval()
        with torch.no_grad():
            prediction, raw_attention = model.forward_with_attention(
                dataset.source[selected].to(device),
                dataset.smiles_tokens[selected].to(device),
                dataset.smiles_mask[selected].to(device),
            )
        raw_values = raw_attention.cpu().numpy()
        averaged = raw_values.mean(axis=(1, 2))
        tokens = dataset.smiles_tokens[selected].numpy()
        masks = dataset.smiles_mask[selected].numpy()
        token_to_id = checkpoint["smiles_tokenizer"]["token_to_id"]
        id_to_token = {int(value): key for key, value in token_to_id.items()}
        token_labels = np.asarray(
            [[id_to_token.get(int(token), "<unk>") if mask > 0 else "<pad>" for token, mask in zip(row_tokens, row_mask)] for row_tokens, row_mask in zip(tokens, masks)],
            dtype=object,
        )
        destination = ensure_dir(analysis_dir / row["model"] / row["direction"]) / "seed_42_attention.npz"
        np.savez_compressed(
            destination,
            sample_rows=selected,
            prediction=prediction.cpu().numpy().astype(np.float32),
            raw_attention=raw_values.astype(np.float32),
            averaged_attention=averaged.astype(np.float32),
            token_ids=tokens,
            token_mask=masks,
            token_labels=token_labels,
        )
        outputs.append(destination)
        for rank, sample_row in zip(("low_error", "median_error", "high_error"), selected):
            output_rows.append(
                {
                    "model": row["model"],
                    "direction": row["direction"],
                    "seed": 42,
                    "selection": rank,
                    "sample_row": int(sample_row),
                    "rmse": float(rmse[sample_row]),
                    "nonpadding_tokens": int(masks[list(selected).index(sample_row)].sum()),
                }
            )
    summary = pd.DataFrame(output_rows)
    summary_path = analysis_dir / "attention_examples.csv"
    publication_path = tables_dir / "attention_example_metadata.csv"
    summary.to_csv(summary_path, index=False)
    summary.to_csv(publication_path, index=False)
    outputs.extend([summary_path, publication_path])
    return outputs
