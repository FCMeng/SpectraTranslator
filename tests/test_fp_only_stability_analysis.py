from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from spectra_translator.analysis.fp_only_stability import analyze_fp_only_stability
from spectra_translator.analysis.common import matched_final_rows


def _rows(*, stable: bool) -> list[dict[str, object]]:
    rows = []
    for direction in ("ir_to_raman", "raman_to_ir"):
        for seed in range(42, 47):
            base = 0.062 if direction == "ir_to_raman" else 0.068
            rows.append(
                {
                    "model": "fp_only",
                    "direction": direction,
                    "seed": seed,
                    "config_path": f"config_{direction}_{seed}.yaml",
                    "termination_reason": "validation_patience" if stable else "numerical_early_stop",
                    "termination_epoch": 40 if stable else 25,
                    "test_stability_passed": True,
                    "test_rmse": base - (0.0001 if stable else 0.0),
                    "test_mae": base / 3,
                    "test_cosine_similarity": 0.8,
                    "test_distinct_peak_f1": 0.5,
                }
            )
    return rows


def test_fp_only_stability_analysis_preserves_original_and_stable_results(tmp_path: Path):
    final_dir = tmp_path / "final"
    stable_dir = tmp_path / "analyses" / "fp_only_stability"
    final_dir.mkdir(parents=True)
    stable_dir.mkdir(parents=True)
    pd.DataFrame(_rows(stable=False)).to_csv(final_dir / "matched_final_results.csv", index=False)
    pd.DataFrame(_rows(stable=True)).to_csv(stable_dir / "fp_only_stability_results.csv", index=False)

    outputs = analyze_fp_only_stability({"output_root": str(tmp_path)})
    paired = pd.read_csv(outputs[0])
    assert len(paired) == 10
    assert set(paired.original_termination_reason) == {"numerical_early_stop"}
    assert set(paired.stable_termination_reason) == {"validation_patience"}
    assert paired.rmse_difference_stable_minus_original.mean() == pytest.approx(-0.0001)
    assert outputs[2].name == "fp_only_numerical_stability.csv"


def test_fp_only_stability_analysis_rejects_abnormal_confirmation(tmp_path: Path):
    final_dir = tmp_path / "final"
    stable_dir = tmp_path / "analyses" / "fp_only_stability"
    final_dir.mkdir(parents=True)
    stable_dir.mkdir(parents=True)
    pd.DataFrame(_rows(stable=False)).to_csv(final_dir / "matched_final_results.csv", index=False)
    stable = pd.DataFrame(_rows(stable=True))
    stable.loc[0, "termination_reason"] = "numerical_early_stop"
    stable.to_csv(stable_dir / "fp_only_stability_results.csv", index=False)

    with pytest.raises(RuntimeError, match="did not all terminate normally"):
        analyze_fp_only_stability({"output_root": str(tmp_path)})


def test_matched_final_rows_prefers_stable_fp_only_manifest(tmp_path: Path):
    import json
    import yaml

    manifest_dir = tmp_path / "manifests"
    manifest_dir.mkdir()
    campaign_path = tmp_path / "campaign.yaml"
    campaign_path.write_text(
        yaml.safe_dump({"campaign": {"manifest_root": str(manifest_dir)}}), encoding="utf-8"
    )
    analysis_config = {"campaign_config": str(campaign_path)}
    matched = [
        {"model": "st", "direction": "ir_to_raman", "seed": 42, "output_dir": "matched_st"},
        {"model": "fp_only", "direction": "ir_to_raman", "seed": 42, "output_dir": "original_fp"},
    ]
    stable = [
        {"model": "fp_only", "direction": "ir_to_raman", "seed": 42, "output_dir": "stable_fp"}
    ]
    for name, rows in (("matched_final", matched), ("fp_only_stability", stable)):
        (manifest_dir / f"{name}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )

    resolved = matched_final_rows(analysis_config)
    assert [row["output_dir"] for row in resolved] == ["matched_st", "stable_fp"]
    original = matched_final_rows(analysis_config, prefer_stable_fp_only=False)
    assert [row["output_dir"] for row in original] == ["matched_st", "original_fp"]


def test_matched_final_rows_rejects_partial_stable_fp_only_coverage(tmp_path: Path):
    import json
    import yaml

    manifest_dir = tmp_path / "manifests"
    manifest_dir.mkdir()
    campaign_path = tmp_path / "campaign.yaml"
    campaign_path.write_text(
        yaml.safe_dump({"campaign": {"manifest_root": str(manifest_dir)}}), encoding="utf-8"
    )
    analysis_config = {"campaign_config": str(campaign_path)}
    matched = [
        {"model": "fp_only", "direction": direction, "seed": seed, "output_dir": "original"}
        for direction in ("ir_to_raman", "raman_to_ir")
        for seed in (42, 43)
    ]
    stable = [matched[0] | {"output_dir": "stable"}]
    for name, rows in (("matched_final", matched), ("fp_only_stability", stable)):
        (manifest_dir / f"{name}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )

    with pytest.raises(RuntimeError, match="coverage does not match"):
        matched_final_rows(analysis_config)
