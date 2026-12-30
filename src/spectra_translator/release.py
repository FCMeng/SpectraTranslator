from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from spectra_translator.provenance import assert_publication_neutral_path, sha256_file
from spectra_translator.utils import ensure_dir


GITHUB_COMPACT_ROOTS = (
    "data/manifests",
    "outputs/data_audit",
    "outputs/preflight",
    "outputs/publication_assets",
    "outputs/release/configs",
)
DOI_LARGE_ROOTS = (
    "data/processed",
    "outputs/final",
    "outputs/generalization",
    "outputs/robustness",
    "outputs/analyses",
)


def build_release_manifest(config: dict[str, Any], repository_root: str | Path = ".") -> Path:
    root = Path(repository_root).resolve()
    output = ensure_dir(root / "outputs" / "release")
    assert_publication_neutral_path(output)
    export_selected_configs(root, output / "configs")
    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "software_license": config.get("software_license", "TO_BE_SELECTED"),
        "repository_url": config.get("repository_url", "TO_BE_ASSIGNED"),
        "archive_doi": config.get("archive_doi", "TO_BE_ASSIGNED"),
        "github_compact_files": inventory(root, GITHUB_COMPACT_ROOTS),
        "doi_archive_files": inventory(root, DOI_LARGE_ROOTS),
        "policy": {
            "github": "code, configurations, immutable split indices, compact results, figures, and tables",
            "doi_archive": "processed spectra, checkpoints, prediction arrays, and attention arrays",
            "manuscript_included": False,
        },
    }
    destination = output / "release_manifest.json"
    destination.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return destination


def export_selected_configs(root: Path, destination: Path) -> list[Path]:
    outputs: list[Path] = []
    for family in ("matched", "optimized"):
        selection = root / "outputs" / "tuning" / f"{family}_best.csv"
        if not selection.exists():
            continue
        table = pd.read_csv(selection)
        for _, row in table.iterrows():
            source = root / str(row.config_path)
            if not source.exists():
                source = Path(str(row.config_path))
            if not source.exists():
                raise FileNotFoundError(f"Selected config is missing: {row.config_path}")
            target = ensure_dir(destination / family / str(row.model)) / f"{row.direction}.yaml"
            target.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
            outputs.append(target)
    return outputs


def inventory(root: Path, relative_roots: tuple[str, ...]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for relative_root in relative_roots:
        candidate = root / relative_root
        if not candidate.exists():
            continue
        for path in sorted(item for item in candidate.rglob("*") if item.is_file()):
            rows.append(
                {
                    "path": str(path.relative_to(root)),
                    "size_bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    return rows
