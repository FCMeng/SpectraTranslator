from __future__ import annotations

import argparse
from pathlib import Path

from spectra_translator.config import load_config
from spectra_translator.data.campaign_data import (
    audit_processed_dataset,
    materialize_structure_features,
    write_split_manifest,
)
from spectra_translator.data.preprocess import preprocess_csv
from spectra_translator.data.generalization_splits import generate_generalization_splits
from spectra_translator.utils import ensure_dir, save_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and audit the computed IR/Raman dataset.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("prepare", "audit"):
        sub = subparsers.add_parser(command)
        sub.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    processed_dir = Path(config["data"]["processed_dir"])
    if args.command == "prepare":
        dataset_path = preprocess_csv(config)
        manifest_dir = ensure_dir("data/manifests")
        write_split_manifest(dataset_path, manifest_dir / "canonical_split.json")
        features = materialize_structure_features(processed_dir)
        split_table = generate_generalization_splits(dataset_path, manifest_dir / "splits")
        print(
            f"Prepared {dataset_path}, {len(features)} train-safe molecular feature files, "
            f"and {len(split_table)} hard splits."
        )
        return
    report = audit_processed_dataset(processed_dir)
    out_dir = ensure_dir("outputs/data_audit")
    save_json(report, out_dir / "dataset_audit.json")
    if not report["passed"]:
        raise SystemExit(f"Dataset audit failed; inspect {out_dir / 'dataset_audit.json'}")
    print(f"Dataset audit passed: {out_dir / 'dataset_audit.json'}")


if __name__ == "__main__":
    main()
