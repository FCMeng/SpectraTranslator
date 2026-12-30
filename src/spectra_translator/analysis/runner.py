from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from spectra_translator.analysis.additional_comparisons import analyze_additional_comparisons
from spectra_translator.analysis.candidate_ranking import analyze_candidate_ranking
from spectra_translator.analysis.candidate_ranking_sharded import (
    analyze_candidate_ranking_collect,
    analyze_candidate_ranking_shard,
)
from spectra_translator.analysis.attention import analyze_attention
from spectra_translator.analysis.chemistry import analyze_chemical_resolution
from spectra_translator.analysis.frequency import analyze_frequency_scaffold
from spectra_translator.analysis.fp_only_stability import analyze_fp_only_stability
from spectra_translator.analysis.generalization import analyze_generalization
from spectra_translator.analysis.hyperparameters import analyze_hyperparameter_search
from spectra_translator.analysis.inference_ablations import analyze_inference_ablations
from spectra_translator.analysis.model_design import analyze_model_design
from spectra_translator.analysis.practical_context import analyze_practical_context
from spectra_translator.analysis.representatives import analyze_representative_performance
from spectra_translator.analysis.robustness import analyze_robustness
from spectra_translator.analysis.sensitivity import (
    analyze_compute_cost,
    analyze_fingerprint_sensitivity,
    select_carry_forward_models,
)
from spectra_translator.analysis.statistics import analyze_information_effects
from spectra_translator.analysis.submission_audit import analyze_submission_audit
from spectra_translator.analysis.uncertainty import analyze_uncertainty
from spectra_translator.analysis.valid_strings import analyze_valid_strings


AnalysisFunction = Callable[[dict[str, Any]], list[Path]]

ANALYSES: dict[str, AnalysisFunction] = {
    "frequency_scaffold": analyze_frequency_scaffold,
    "model_design": analyze_model_design,
    "hyperparameter_search": analyze_hyperparameter_search,
    "inference_ablations": analyze_inference_ablations,
    "information_effects": analyze_information_effects,
    "submission_audit": analyze_submission_audit,
    "uncertainty": analyze_uncertainty,
    "practical_context": analyze_practical_context,
    "representative_performance": analyze_representative_performance,
    "chemical_resolution": analyze_chemical_resolution,
    "valid_strings": analyze_valid_strings,
    "attention": analyze_attention,
    "candidate_ranking": analyze_candidate_ranking,
    "candidate_ranking_shard": analyze_candidate_ranking_shard,
    "candidate_ranking_collect": analyze_candidate_ranking_collect,
    "additional_comparisons": analyze_additional_comparisons,
    "fingerprint_sensitivity": analyze_fingerprint_sensitivity,
    "fp_only_stability": analyze_fp_only_stability,
    "generalization": analyze_generalization,
    "robustness": analyze_robustness,
    "compute_cost": analyze_compute_cost,
    "select_carry_forward": select_carry_forward_models,
}


def run_analysis(name: str, config: dict[str, Any]) -> list[Path]:
    if name == "all":
        outputs: list[Path] = []
        for analysis_name in ANALYSES:
            outputs.extend(ANALYSES[analysis_name](config))
        return outputs
    if name not in ANALYSES:
        raise ValueError(f"Unknown analysis {name!r}; choose from {sorted(ANALYSES)} or 'all'.")
    return ANALYSES[name](config)
