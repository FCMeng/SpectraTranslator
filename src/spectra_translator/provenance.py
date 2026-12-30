from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


FORBIDDEN_OUTPUT_TERMS = ("qme14s_all", "review", "revision")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def git_commit(root: str | Path = ".") -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def assert_publication_neutral_path(path: str | Path) -> None:
    lowered = str(path).lower()
    matches = [term for term in FORBIDDEN_OUTPUT_TERMS if term in lowered]
    if matches:
        raise ValueError(f"Forbidden output-path term(s) {matches}: {path}")


def dataset_hash(processed_dir: str | Path, manifest_path: str | Path | None = None) -> str:
    if manifest_path:
        path = Path(manifest_path)
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            recorded = payload.get("dataset_sha256")
            if recorded:
                return str(recorded)
    root = Path(processed_dir)
    candidates = [root / "metadata.json", root / "split_manifest.json"]
    files = [path for path in candidates if path.exists()]
    return canonical_hash({str(path.name): sha256_file(path) for path in files}) if files else "missing"


def split_hash(config: dict[str, Any]) -> str:
    configured = config.get("data", {}).get("split_indices_path")
    if configured:
        path = Path(configured)
        return sha256_file(path) if path.exists() else "missing"
    manifest = config.get("data", {}).get("split_manifest_path")
    if manifest and Path(manifest).exists():
        payload = json.loads(Path(manifest).read_text(encoding="utf-8"))
        return str(payload.get("manifest_sha256") or canonical_hash(payload.get("splits", {})))
    dataset = Path(config["data"]["processed_dir"]) / "dataset.npz"
    if not dataset.exists():
        return "missing"
    try:
        import numpy as np

        with np.load(dataset, allow_pickle=False) as data:
            payload = {
                name: data[name].astype(int).tolist()
                for name in ("train_idx", "val_idx", "test_idx")
                if name in data
            }
    except Exception:
        return "unavailable"
    return canonical_hash(payload)


def run_provenance(config: dict[str, Any], *, root: str | Path = ".") -> dict[str, Any]:
    import torch

    device_name = "cpu"
    if torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(torch.cuda.current_device())
    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_sha256": canonical_hash(config),
        "data_sha256": dataset_hash(
            config["data"]["processed_dir"], config.get("data", {}).get("dataset_manifest_path")
        ),
        "split_sha256": split_hash(config),
        "git_commit": git_commit(root),
        "hostname": platform.node(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device_name": device_name,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
    }
