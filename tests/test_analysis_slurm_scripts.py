from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SLURM_ROOT = ROOT / "workflows" / "slurm"


def test_parallel_analysis_slurm_resources_and_commands():
    expected = {
        "analysis_information_effects.sbatch": ("information_effects", False),
        "analysis_uncertainty.sbatch": ("uncertainty", False),
        "analysis_generalization.sbatch": ("generalization", False),
        "analysis_submission_audit.sbatch": ("submission_audit", False),
        "analysis_inference_ablations.sbatch": ("inference_ablations", True),
        "analysis_candidate_ranking.sbatch": ("candidate_ranking_shard", True),
        "analysis_candidate_ranking_collect.sbatch": ("candidate_ranking_collect", True),
        "analysis_compute_cost.sbatch": ("compute_cost", False),
    }
    for filename, (analysis, needs_gpu) in expected.items():
        text = (SLURM_ROOT / filename).read_text(encoding="utf-8")
        assert "#SBATCH --nodes=1" in text
        assert "#SBATCH --ntasks-per-node=1" in text
        assert "#SBATCH --cpus-per-task=1" in text
        assert ("#SBATCH --gpus-per-node=a100:1" in text) is needs_gpu
        assert "module load anaconda3" in text
        assert "source activate spectratrans" in text
        assert "SLURM_SUBMIT_DIR" in text
        assert 'test -f configs/analysis.yaml' in text
        assert "python -m spectra_translator.cli.analyze" in text
        assert f"--analysis {analysis}" in text


def test_parallel_analysis_launcher_collects_candidate_array_after_success():
    text = (SLURM_ROOT / "submit_parallel_analyses.sh").read_text(encoding="utf-8")
    for filename in (
        "analysis_information_effects.sbatch",
        "analysis_inference_ablations.sbatch",
        "analysis_candidate_ranking.sbatch",
        "analysis_compute_cost.sbatch",
    ):
        assert f"sbatch --parsable workflows/slurm/{filename}" in text
    assert "analysis_candidate_ranking_collect.sbatch" in text
    assert '--dependency="afterok:${RANKING_JOB}"' in text


def test_asset_prerequisite_launcher_separates_cpu_and_gpu_analyses():
    cpu_text = (SLURM_ROOT / "run_analysis_cpu.sbatch").read_text(encoding="utf-8")
    assert "#SBATCH --ntasks-per-node=1" in cpu_text
    assert "#SBATCH --cpus-per-task=1" in cpu_text
    assert "#SBATCH --gpus-per-node" not in cpu_text
    assert "module load anaconda3" in cpu_text
    assert "source activate spectratrans" in cpu_text
    assert "SLURM_SUBMIT_DIR" in cpu_text

    launcher = (SLURM_ROOT / "submit_asset_prerequisite_analyses.sh").read_text(encoding="utf-8")
    for analysis in (
        "frequency_scaffold",
        "chemical_resolution",
        "hyperparameter_search",
        "model_design",
        "valid_strings",
        "attention",
    ):
        assert analysis in launcher
    assert "run_analysis_cpu.sbatch" in launcher
    assert "run_analysis.sbatch" in launcher
    assert '--dependency="afterok:${DEPENDENCY}"' in launcher
    assert "workflows/slurm/build_assets.sbatch" in launcher
