from __future__ import annotations

import argparse
import copy
import json
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from spectra_translator.campaign import read_manifest
from spectra_translator.config import load_config
from spectra_translator.metrics import all_metrics
from spectra_translator.provenance import run_provenance
from spectra_translator.stability import assess_predictions
from spectra_translator.training import predict_split_timed_with_metadata, train_model
from spectra_translator.utils import ensure_dir, save_json


def append_attempt(path: Path, payload: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps({**payload, "timestamp_utc": datetime.now(timezone.utc).isoformat()}, sort_keys=True)
            + "\n"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--index", required=True, type=int)
    args = parser.parse_args()
    rows = read_manifest(args.manifest)
    if args.index < 0 or args.index >= len(rows):
        raise SystemExit(f"Manifest index {args.index} outside [0, {len(rows) - 1}]")
    row = rows[args.index]
    config = load_config(row["config_path"])
    history_path = Path(row["output_dir"]) / "attempt_history.jsonl"
    history_path.parent.mkdir(parents=True, exist_ok=True)
    existing_attempts = []
    if history_path.exists():
        with history_path.open("r", encoding="utf-8") as handle:
            existing_attempts = [json.loads(line).get("attempt_index", 0) for line in handle if line.strip()]
    attempt_index = max(existing_attempts, default=0) + 1
    append_attempt(history_path, {"event": "started", "attempt_index": attempt_index, "job_id": row["job_id"]})
    try:
        operation = row.get("operation", "train")
        if operation == "train":
            checkpoint = train_model(config)
        elif operation == "evaluate_existing":
            checkpoint = Path(row["checkpoint"])
            if not checkpoint.exists():
                raise FileNotFoundError(f"Evaluation checkpoint is missing: {checkpoint}")
            save_json(
                {
                    "state": "running",
                    "job_id": row["job_id"],
                    "operation": operation,
                    **run_provenance(config),
                },
                Path(row["output_dir"]) / "status.json",
            )
        else:
            raise ValueError(f"Unknown manifest operation: {operation}")
        eval_config = copy.deepcopy(config)
        try:
            checkpoint_payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        except TypeError:
            checkpoint_payload = torch.load(checkpoint, map_location="cpu")
        frozen_tokenizer = checkpoint_payload.get("smiles_tokenizer")
        if frozen_tokenizer is not None:
            eval_config["data"]["smiles_tokenizer"] = {"enabled": True, **frozen_tokenizer}
            save_json(frozen_tokenizer, Path(row["output_dir"]) / "frozen_tokenizer.json")
        with np.load(Path(config["data"]["processed_dir"]) / "dataset.npz", allow_pickle=False) as data:
            frequency = np.asarray(data["frequency"], dtype=float)
        for split in row["evaluate_splits"]:
            out_dir = ensure_dir(Path(row["output_dir"]) / f"eval_{split}")
            pred, target, source, seconds, sequence_metadata = predict_split_timed_with_metadata(
                eval_config, checkpoint, split
            )
            metrics = all_metrics(
                pred,
                target,
                frequency,
                top_k=int(eval_config.get("eval", {}).get("top_k_peaks", 5)),
                tolerance_cm1=float(eval_config.get("eval", {}).get("peak_tolerance_cm1", 20.0)),
            )
            stability = assess_predictions(pred)
            metrics.update(
                {
                    "inference_seconds": seconds,
                    "samples_per_second": len(pred) / max(seconds, 1e-12),
                    "stability_passed": stability.passed,
                }
            )
            save_json(metrics, out_dir / "metrics.json")
            save_json(stability.to_dict(), out_dir / "stability.json")
            if sequence_metadata is not None:
                save_json(sequence_metadata, out_dir / "sequence_metadata.json")
            if not stability.passed:
                raise RuntimeError(f"Evaluation stability gate failed for {row['job_id']}: {stability.reasons}")
            if eval_config.get("eval", {}).get("store_predictions", False) and split == "test":
                np.save(out_dir / "pred.npy", pred.astype(np.float32))
                np.save(out_dir / "target.npy", target.astype(np.float32))
                np.save(out_dir / "source.npy", source.astype(np.float32))
    except Exception as exc:
        status_path = Path(row["output_dir"]) / "status.json"
        previous = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
        save_json(
            {
                **previous,
                "state": "failed",
                "job_id": row["job_id"],
                "exception_type": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(),
            },
            status_path,
        )
        append_attempt(
            history_path,
            {
                "event": "failed",
                "attempt_index": attempt_index,
                "job_id": row["job_id"],
                "exception_type": type(exc).__name__,
                "message": str(exc),
            },
        )
        raise
    status_path = Path(row["output_dir"]) / "status.json"
    previous = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
    save_json(
        {**previous, "state": "complete", "job_id": row["job_id"], "checkpoint": str(checkpoint)},
        status_path,
    )
    append_attempt(history_path, {"event": "complete", "attempt_index": attempt_index, "job_id": row["job_id"]})
    print(json.dumps({"job_id": row["job_id"], "checkpoint": str(checkpoint)}))


if __name__ == "__main__":
    main()
