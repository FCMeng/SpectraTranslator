from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from spectra_translator.analysis.common import analysis_dirs, run_rows
from spectra_translator.config import load_config


MODEL_DESIGN = {
    "st": ("source only", "none", "none", "none"),
    "capacity_st": ("source only", "none", "none", "capacity control"),
    "null_cross_st": ("source + fixed tokens", "none", "null token sequence", "cross-attention"),
    "element_presence_st": ("source + structure", "element identity", "binary element vector", "pooled token"),
    "element_count_st": ("source + structure", "stoichiometry", "element-count vector", "pooled token"),
    "formula_count_st": ("source + structure", "formula including H", "formula-count vector", "pooled token"),
    "formula_cross_st": ("source + structure", "formula including H", "element/count tokens", "cross-attention"),
    "fp_st": ("source + structure", "local connectivity", "Morgan fingerprint", "pooled token"),
    "smiles_st": ("source + structure", "connectivity", "SMILES tokens", "pooled token"),
    "smiles_cross_st": ("source + structure", "connectivity", "SMILES tokens", "cross-attention"),
    "selfies_st": ("source + structure", "connectivity", "SELFIES tokens", "pooled token"),
    "selfies_cross_st": ("source + structure", "connectivity", "SELFIES tokens", "cross-attention"),
    "peak_mask_st": ("source peak positions", "none", "unit peak mask", "source only"),
    "peak_mask_smiles_cross_st": ("source peaks + structure", "connectivity", "SMILES tokens", "cross-attention"),
    "fp_only": ("structure only", "local connectivity", "Morgan fingerprint", "spectral queries"),
    "smiles_only": ("structure only", "connectivity", "SMILES tokens", "spectral queries"),
}


def analyze_model_design(config: dict[str, Any]) -> list[Path]:
    rows = run_rows(config, "matched_final")
    output = []
    for model, group in pd.DataFrame(rows).groupby("model"):
        first = group.iloc[0]
        run_config = load_config(first.config_path)
        metadata = json.loads((Path(first.output_dir) / "run_metadata.json").read_text(encoding="utf-8"))
        pathway, information, representation, fusion = MODEL_DESIGN[str(model)]
        tokenizer = run_config["data"].get("smiles_tokenizer", {})
        output.append(
            {
                "model": model,
                "input_pathway": pathway,
                "molecular_information": information,
                "representation": representation,
                "fusion_or_control": fusion,
                "trainable_parameters": metadata["trainable_parameters"],
                "sequence_representation": tokenizer.get("sequence_representation", "not_applicable"),
                "sequence_max_length": tokenizer.get("max_length"),
                "sequence_layers": run_config["model"].get("smiles_layers", run_config["model"].get("composition_layers")),
                "fingerprint_radius": 2 if model in {"fp_st", "fp_only"} else None,
                "fingerprint_bits": 2048 if model in {"fp_st", "fp_only"} else None,
                "output_activation": run_config["model"]["output_activation"],
            }
        )
    table = pd.DataFrame(output)
    analysis_dir, tables_dir = analysis_dirs(config, "model_design")
    analysis_path = analysis_dir / "matched_model_design.csv"
    publication_path = tables_dir / "matched_model_design.csv"
    table.to_csv(analysis_path, index=False)
    table.to_csv(publication_path, index=False)
    return [analysis_path, publication_path]
