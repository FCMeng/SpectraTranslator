import numpy as np
import pytest

torch = pytest.importorskip("torch")

from spectra_translator.models.baseline import initialize_output_bias, inverse_softplus
from spectra_translator.models.transformer import PatchTransformerTranslator
from spectra_translator.campaign import run_config
from spectra_translator.config import load_config
from spectra_translator.stability import assess_predictions, assess_seed_diversity
from spectra_translator.training import _restore_best_checkpoint, build_model


def test_inverse_softplus_round_trip():
    for value in (1e-5, 0.01, 0.2, 1.0):
        restored = torch.nn.functional.softplus(torch.tensor(inverse_softplus(value))).item()
        assert np.isclose(restored, value, rtol=1e-5, atol=1e-8)


def test_patch_decoder_bias_initialization_matches_target_mean():
    model = PatchTransformerTranslator(700, 0, 32, 32, 1, 4, 64, 0.0, [], "spectrum_only", "softplus")
    initialized = initialize_output_bias(model, 0.02)
    assert initialized == 32
    output = torch.nn.functional.softplus(model.patch.out.bias)
    assert torch.allclose(output, torch.full_like(output, 0.02), atol=1e-6)


def test_collapsed_predictions_fail_stability_gate():
    report = assess_predictions(np.zeros((10, 700), dtype=np.float32))
    assert not report.passed
    assert "near_zero_predictions" in report.reasons


def test_seed_identity_is_detected():
    values = np.ones((4, 8), dtype=np.float32)
    report = assess_seed_diversity([values, values.copy()])
    assert not report["passed"]


def test_restore_best_checkpoint_replaces_last_epoch_parameters(tmp_path):
    model = torch.nn.Linear(2, 1)
    with torch.no_grad():
        model.weight.fill_(1.5)
        model.bias.fill_(0.25)
    expected_weight = model.weight.detach().clone()
    expected_bias = model.bias.detach().clone()
    checkpoint = tmp_path / "best.pt"
    torch.save({"model_state": model.state_dict(), "best_val_loss": 0.1}, checkpoint)
    with torch.no_grad():
        model.weight.fill_(9.0)
        model.bias.fill_(9.0)

    payload = _restore_best_checkpoint(model, checkpoint)

    assert payload["best_val_loss"] == 0.1
    assert torch.equal(model.weight, expected_weight)
    assert torch.equal(model.bias, expected_bias)


def test_capacity_st_is_within_five_percent_of_string_cross_attention():
    campaign = load_config("configs/campaign.yaml")
    backbone = campaign["matched_backbone"]
    capacity_config = run_config(campaign, "capacity_st", "ir_to_raman", 42, backbone=backbone)
    cross_config = run_config(campaign, "smiles_cross_st", "ir_to_raman", 42, backbone=backbone)
    capacity = build_model(capacity_config, 700, 0, 0)
    cross = build_model(cross_config, 700, 0, 256)
    capacity_count = sum(parameter.numel() for parameter in capacity.parameters() if parameter.requires_grad)
    cross_count = sum(parameter.numel() for parameter in cross.parameters() if parameter.requires_grad)
    assert abs(capacity_count - cross_count) / cross_count <= 0.05
