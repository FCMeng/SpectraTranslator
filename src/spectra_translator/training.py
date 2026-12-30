from __future__ import annotations

import time
import traceback
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from spectra_translator.data.dataset import SpectraDataset
from spectra_translator.losses import spectra_loss
from spectra_translator.metrics import all_metrics
from spectra_translator.models import (
    PatchCompositionTokenTranslator,
    PatchFingerprintStructureOnlyTranslator,
    PatchSmilesCrossTokenTranslator,
    PatchSmilesStructureOnlyTranslator,
    PatchStructureFusionTranslator,
    PatchTransformerTranslator,
)
from spectra_translator.models.baseline import initialize_output_bias
from spectra_translator.provenance import assert_publication_neutral_path, run_provenance
from spectra_translator.stability import assess_predictions
from spectra_translator.utils import ensure_dir, get_device, save_json, set_seed


def build_model(
    config: Dict[str, Any],
    spectrum_length: int,
    structure_dim: int,
    smiles_vocab_size: int = 0,
) -> torch.nn.Module:
    model_cfg = config["model"]
    model_type = model_cfg["type"]
    if model_type in {"patch_transformer", "patch_spectrum_only", "patch_full"}:
        return PatchTransformerTranslator(
            spectrum_length=spectrum_length,
            structure_dim=structure_dim,
            patch_size=int(model_cfg.get("patch_size", 64)),
            hidden_dim=int(model_cfg.get("hidden_dim", 128)),
            num_layers=int(model_cfg.get("num_layers", 4)),
            num_heads=int(model_cfg.get("num_heads", 4)),
            ff_dim=int(model_cfg.get("ff_dim", 512)),
            dropout=float(model_cfg.get("dropout", 0.1)),
            structure_hidden=model_cfg.get("structure_hidden", [512, 256]),
            input_mode="spectrum_only" if model_type == "patch_spectrum_only" else model_cfg.get("input_mode", "spectrum_structure"),
            output_activation=model_cfg.get("output_activation", "softplus"),
        )
    if model_type in {
        "patch_spectrum_only_warmstart_control",
        "patch_fp_token",
        "patch_fp_gated",
        "patch_smiles_token",
        "patch_smiles_gated",
    }:
        if model_type == "patch_spectrum_only_warmstart_control":
            return PatchTransformerTranslator(
                spectrum_length=spectrum_length,
                structure_dim=structure_dim,
                patch_size=int(model_cfg.get("patch_size", 64)),
                hidden_dim=int(model_cfg.get("hidden_dim", 256)),
                num_layers=int(model_cfg.get("num_layers", 6)),
                num_heads=int(model_cfg.get("num_heads", 8)),
                ff_dim=int(model_cfg.get("ff_dim", 512)),
                dropout=float(model_cfg.get("dropout", 0.1)),
                structure_hidden=model_cfg.get("structure_hidden", [512, 256]),
                input_mode="spectrum_only",
                output_activation=model_cfg.get("output_activation", "softplus"),
            )
        source_by_model = {
            "patch_fp_token": "fingerprint",
            "patch_fp_gated": "fingerprint",
            "patch_smiles_token": "smiles",
            "patch_smiles_gated": "smiles",
        }
        return PatchStructureFusionTranslator(
            spectrum_length=spectrum_length,
            structure_dim=structure_dim,
            patch_size=int(model_cfg.get("patch_size", 64)),
            hidden_dim=int(model_cfg.get("hidden_dim", 256)),
            num_layers=int(model_cfg.get("num_layers", 6)),
            num_heads=int(model_cfg.get("num_heads", 8)),
            ff_dim=int(model_cfg.get("ff_dim", 512)),
            dropout=float(model_cfg.get("dropout", 0.1)),
            structure_hidden=model_cfg.get("structure_hidden", [512, 256]),
            structure_source=model_cfg.get("structure_source", source_by_model[model_type]),
            fusion=model_cfg.get("fusion", "gated_add" if model_type.endswith("_gated") else "token"),
            smiles_vocab_size=int(model_cfg.get("smiles_vocab_size", smiles_vocab_size)),
            smiles_max_length=int(model_cfg.get("smiles_max_length", 128)),
            smiles_layers=int(model_cfg.get("smiles_layers", 4)),
            gate_init=float(model_cfg.get("gate_init", -4.0)),
            output_activation=model_cfg.get("output_activation", "softplus"),
        )
    if model_type == "patch_smiles_cross_token":
        return PatchSmilesCrossTokenTranslator(
            spectrum_length=spectrum_length,
            patch_size=int(model_cfg.get("patch_size", 64)),
            hidden_dim=int(model_cfg.get("hidden_dim", 256)),
            num_layers=int(model_cfg.get("num_layers", 6)),
            num_heads=int(model_cfg.get("num_heads", 8)),
            ff_dim=int(model_cfg.get("ff_dim", 512)),
            dropout=float(model_cfg.get("dropout", 0.1)),
            smiles_vocab_size=int(model_cfg.get("smiles_vocab_size", smiles_vocab_size)),
            smiles_max_length=int(model_cfg.get("smiles_max_length", 128)),
            smiles_layers=int(model_cfg.get("smiles_layers", 2)),
            output_activation=model_cfg.get("output_activation", "softplus"),
        )
    if model_type == "patch_composition_token":
        return PatchCompositionTokenTranslator(
            spectrum_length=spectrum_length,
            composition_dim=structure_dim,
            patch_size=int(model_cfg.get("patch_size", 32)),
            hidden_dim=int(model_cfg.get("hidden_dim", 512)),
            num_layers=int(model_cfg.get("num_layers", 8)),
            num_heads=int(model_cfg.get("num_heads", 8)),
            ff_dim=int(model_cfg.get("ff_dim", 1024)),
            dropout=float(model_cfg.get("dropout", 0.1)),
            composition_max_length=int(model_cfg.get("composition_max_length", 192)),
            composition_layers=int(model_cfg.get("composition_layers", 2)),
            composition_mask_mode=model_cfg.get("composition_mask_mode", "all"),
            output_activation=model_cfg.get("output_activation", "softplus"),
        )
    if model_type == "patch_fp_structure_only":
        return PatchFingerprintStructureOnlyTranslator(
            spectrum_length=spectrum_length,
            structure_dim=structure_dim,
            patch_size=int(model_cfg.get("patch_size", 32)),
            hidden_dim=int(model_cfg.get("hidden_dim", 512)),
            num_layers=int(model_cfg.get("num_layers", 8)),
            num_heads=int(model_cfg.get("num_heads", 8)),
            ff_dim=int(model_cfg.get("ff_dim", 1024)),
            dropout=float(model_cfg.get("dropout", 0.1)),
            structure_hidden=model_cfg.get("structure_hidden", [512, 256]),
            output_activation=model_cfg.get("output_activation", "softplus"),
        )
    if model_type == "patch_smiles_structure_only":
        return PatchSmilesStructureOnlyTranslator(
            spectrum_length=spectrum_length,
            patch_size=int(model_cfg.get("patch_size", 32)),
            hidden_dim=int(model_cfg.get("hidden_dim", 512)),
            num_layers=int(model_cfg.get("num_layers", 8)),
            num_heads=int(model_cfg.get("num_heads", 8)),
            ff_dim=int(model_cfg.get("ff_dim", 1024)),
            dropout=float(model_cfg.get("dropout", 0.1)),
            smiles_vocab_size=int(model_cfg.get("smiles_vocab_size", smiles_vocab_size)),
            smiles_max_length=int(model_cfg.get("smiles_max_length", 192)),
            smiles_layers=int(model_cfg.get("smiles_layers", 2)),
            output_activation=model_cfg.get("output_activation", "softplus"),
        )
    raise ValueError(f"Unknown model.type: {model_type}")


def train_model(config: Dict[str, Any]) -> Path:
    out_dir = ensure_dir(config.get("output_dir", "outputs/run"))
    assert_publication_neutral_path(out_dir)
    (out_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    save_json({"state": "running", **run_provenance(config)}, out_dir / "status.json")
    try:
        checkpoint = _train_model_impl(config, out_dir)
    except Exception as exc:
        save_json(
            {
                "state": "failed",
                "exception_type": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(),
                **run_provenance(config),
            },
            out_dir / "status.json",
        )
        raise
    save_json({"state": "complete", "checkpoint": str(checkpoint), **run_provenance(config)}, out_dir / "status.json")
    return checkpoint


def _train_model_impl(config: Dict[str, Any], out_dir: Path) -> Path:
    set_seed(int(config.get("seed", 42)))
    npz_path = Path(config["data"]["processed_dir"]) / "dataset.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Processed dataset not found: {npz_path}. Run `spectra-data prepare` first.")

    direction = config.get("task", {}).get("direction", "ir_to_raman")
    perturbation = config.get("data", {}).get("source_perturbation")
    structure_perturbation = config.get("data", {}).get("structure_perturbation")
    seed = int(config.get("seed", 42))
    smiles_tokenizer = config.get("data", {}).get("smiles_tokenizer")
    train_ds = SpectraDataset(
        npz_path,
        "train",
        direction,
        source_perturbation=perturbation,
        source_transform=config.get("data", {}).get("source_transform"),
        source_augmentation=config.get("data", {}).get("source_augmentation"),
        structure_perturbation=structure_perturbation,
        smiles_tokenizer=smiles_tokenizer,
        structure_path=config.get("data", {}).get("structure_path"),
        split_indices_path=config.get("data", {}).get("split_indices_path"),
        seed=seed,
    )
    val_ds = SpectraDataset(
        npz_path,
        "val",
        direction,
        source_perturbation=perturbation,
        source_transform=config.get("data", {}).get("source_transform"),
        structure_perturbation=structure_perturbation,
        smiles_tokenizer=smiles_tokenizer,
        structure_path=config.get("data", {}).get("structure_path"),
        split_indices_path=config.get("data", {}).get("split_indices_path"),
        seed=seed,
    )
    train_cfg = config["train"]
    device = get_device(train_cfg.get("device", "auto"))

    physical_batch = int(train_cfg.get("physical_batch_size", train_cfg.get("batch_size", 64)))
    effective_batch = int(train_cfg.get("effective_batch_size", physical_batch))
    if effective_batch < physical_batch or effective_batch % physical_batch:
        raise ValueError("effective_batch_size must be an integer multiple of physical_batch_size.")
    accumulation_steps = effective_batch // physical_batch
    workers = int(train_cfg.get("num_workers", 0))
    loader_kwargs = {
        "num_workers": workers,
        "pin_memory": bool(train_cfg.get("pin_memory", device.type == "cuda")),
        "persistent_workers": bool(workers > 0),
    }
    train_generator = torch.Generator()
    train_generator.manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=physical_batch,
        shuffle=True,
        generator=train_generator,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=physical_batch,
        shuffle=False,
        **loader_kwargs,
    )

    model = build_model(config, train_ds.spectrum_length, train_ds.structure_dim, train_ds.smiles_vocab_size).to(device)
    initialized_bias_values = initialize_output_bias(model, float(train_ds.target.mean().item()))
    trainable_parameters = sum(param.numel() for param in model.parameters() if param.requires_grad)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    _load_warmstart(model, train_cfg.get("warmstart_checkpoint"), device)
    optimizer = _build_optimizer(model, train_cfg)
    precision = str(train_cfg.get("precision", "fp32")).lower()
    if precision not in {"fp32", "bf16"}:
        raise ValueError("train.precision must be 'fp32' or 'bf16'.")
    if precision == "bf16" and device.type != "cuda":
        raise ValueError("BF16 campaign runs require CUDA.")

    best_val = float("inf")
    best_path = out_dir / "best.pt"
    if best_path.exists():
        best_path.unlink()
    patience = int(train_cfg.get("early_stopping_patience", 10))
    patience_left = patience
    history = []
    termination = {"reason": "maximum_epochs", "epoch": 0}

    for epoch in range(1, int(train_cfg.get("epochs", 1000)) + 1):
        _apply_freeze_schedule(model, epoch, train_cfg)
        try:
            train_loss = _run_epoch(
                model,
                train_loader,
                device,
                config["loss"],
                optimizer,
                accumulation_steps=accumulation_steps,
                gradient_clip_norm=float(train_cfg.get("gradient_clip_norm", 1.0)),
                precision=precision,
            )
            val_loss, pred, target, _ = evaluate_loss(
                model, val_loader, device, config["loss"], precision=precision
            )
            stability = assess_predictions(pred)
            if not stability.finite:
                raise FloatingPointError(
                    f"Non-finite validation prediction at epoch {epoch}: {stability.reasons}"
                )
        except FloatingPointError as exc:
            if not best_path.exists():
                raise
            termination = {
                "reason": "numerical_early_stop",
                "epoch": epoch,
                "exception_type": type(exc).__name__,
                "message": str(exc),
            }
            optimizer.zero_grad(set_to_none=True)
            print(f"Numerical early stopping after epoch {epoch}: {exc}")
            break
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        print(f"epoch={epoch:03d} train_loss={train_loss:.6f} val_loss={val_loss:.6f}")
        if val_loss < best_val:
            best_val = val_loss
            patience_left = patience
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": config,
                    "spectrum_length": train_ds.spectrum_length,
                    "structure_dim": train_ds.structure_dim,
                    "smiles_vocab_size": train_ds.smiles_vocab_size,
                    "smiles_tokenizer": train_ds.smiles_tokenizer_config,
                    "smiles_sequence_metadata": train_ds.smiles_sequence_metadata,
                    "best_val_loss": best_val,
                    "stability": stability.to_dict(),
                },
                best_path,
            )
        else:
            patience_left -= 1
            if patience_left <= 0:
                termination = {"reason": "validation_patience", "epoch": epoch}
                print(f"Early stopping after epoch {epoch}.")
                break
        termination = {"reason": "maximum_epochs", "epoch": epoch}

    if not best_path.exists():
        raise RuntimeError("Training ended without a valid checkpoint.")
    wall_time_seconds = time.perf_counter() - started
    checkpoint_payload = _restore_best_checkpoint(model, best_path, device)
    best_eval_loss, best_pred, _, _ = evaluate_loss(
        model, val_loader, device, config["loss"], precision=precision
    )
    final_stability = assess_predictions(best_pred)
    save_json(
        {
            "history": history,
            "best_val_loss": float(checkpoint_payload.get("best_val_loss", best_val)),
            "best_checkpoint_eval_loss": best_eval_loss,
            "best_checkpoint_stability": final_stability.to_dict(),
            "termination": termination,
        },
        out_dir / "training_history.json",
    )
    save_json(final_stability.to_dict(), out_dir / "stability.json")
    if not final_stability.passed:
        raise RuntimeError(
            f"Best-checkpoint prediction stability gate failed: {final_stability.reasons}"
        )
    save_json(
        {
            "trainable_parameters": int(trainable_parameters),
            "wall_time_seconds": float(wall_time_seconds),
            "epochs_completed": int(len(history)),
            "device": str(device),
            "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "peak_gpu_memory_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
            "peak_gpu_memory_reserved_bytes": int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else 0,
            "total_gpu_memory_bytes": int(torch.cuda.get_device_properties(device).total_memory)
            if device.type == "cuda"
            else 0,
            "precision": precision,
            "physical_batch_size": physical_batch,
            "effective_batch_size": effective_batch,
            "gradient_accumulation_steps": accumulation_steps,
            "output_bias_values_initialized": initialized_bias_values,
            "termination": termination,
            **run_provenance(config),
        },
        out_dir / "run_metadata.json",
    )
    return best_path


def _load_torch_checkpoint(path: str | Path, device: torch.device | str = "cpu") -> dict[str, Any]:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def _restore_best_checkpoint(
    model: torch.nn.Module,
    path: str | Path,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    payload = _load_torch_checkpoint(path, device)
    model.load_state_dict(payload["model_state"])
    return payload


def predict_split(config: Dict[str, Any], checkpoint: str | Path, split: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    pred, target, source, _ = predict_split_timed(config, checkpoint, split)
    return pred, target, source


def predict_split_timed(
    config: Dict[str, Any], checkpoint: str | Path, split: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    pred, target, source, seconds, _ = predict_split_timed_with_metadata(config, checkpoint, split)
    return pred, target, source, seconds


def predict_split_timed_with_metadata(
    config: Dict[str, Any], checkpoint: str | Path, split: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, dict[str, Any] | None]:
    device = get_device(config["train"].get("device", "auto"))
    npz_path = Path(config["data"]["processed_dir"]) / "dataset.npz"
    direction = config.get("task", {}).get("direction", "ir_to_raman")
    dataset = SpectraDataset(
        npz_path,
        split,
        direction,
        source_perturbation=config.get("data", {}).get("source_perturbation"),
        source_transform=config.get("data", {}).get("source_transform"),
        structure_perturbation=config.get("data", {}).get("structure_perturbation"),
        smiles_tokenizer=config.get("data", {}).get("smiles_tokenizer"),
        structure_path=config.get("data", {}).get("structure_path"),
        split_indices_path=config.get("data", {}).get("split_indices_path"),
        seed=int(config.get("seed", 42)),
    )
    physical_batch = int(config["train"].get("physical_batch_size", config["train"].get("batch_size", 64)))
    loader = DataLoader(dataset, batch_size=physical_batch, shuffle=False)
    try:
        checkpoint_data = torch.load(checkpoint, map_location=device, weights_only=False)
    except TypeError:
        checkpoint_data = torch.load(checkpoint, map_location=device)
    model = build_model(config, dataset.spectrum_length, dataset.structure_dim, dataset.smiles_vocab_size).to(device)
    model.load_state_dict(checkpoint_data["model_state"])
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    _, pred, target, source = evaluate_loss(
        model, loader, device, config["loss"], precision=str(config["train"].get("precision", "fp32"))
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    inference_seconds = time.perf_counter() - started
    return pred, target, source, inference_seconds, dataset.smiles_sequence_metadata


def evaluate_split(config: Dict[str, Any], checkpoint: str | Path, split: str) -> Dict[str, float]:
    pred, target, _ = predict_split(config, checkpoint, split)
    data = np.load(Path(config["data"]["processed_dir"]) / "dataset.npz", allow_pickle=True)
    frequency = data["frequency"]
    eval_cfg = config.get("eval", {})
    return all_metrics(
        pred,
        target,
        frequency,
        top_k=int(eval_cfg.get("top_k_peaks", 5)),
        tolerance_cm1=float(eval_cfg.get("peak_tolerance_cm1", 20.0)),
    )


def evaluate_loss(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    loss_cfg: Dict[str, float],
    precision: str = "fp32",
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    losses = []
    preds = []
    targets = []
    sources = []
    with torch.no_grad():
        for batch in loader:
            source = batch["source"].to(device)
            structure = batch["structure"].to(device)
            target = batch["target"].to(device)
            with _autocast_context(device, precision):
                pred = _forward_model(model, batch, source, structure, device)
            loss = spectra_loss(pred.float(), target.float(), loss_cfg)
            losses.append(float(loss.item()) * source.size(0))
            preds.append(pred.detach().cpu().numpy())
            targets.append(target.detach().cpu().numpy())
            sources.append(source.detach().cpu().numpy())
    denom = max(len(loader.dataset), 1)
    return (
        float(sum(losses) / denom),
        np.concatenate(preds, axis=0),
        np.concatenate(targets, axis=0),
        np.concatenate(sources, axis=0),
    )


def _run_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    loss_cfg: Dict[str, float],
    optimizer: torch.optim.Optimizer,
    accumulation_steps: int = 1,
    gradient_clip_norm: float = 1.0,
    precision: str = "fp32",
) -> float:
    model.train()
    losses = []
    optimizer.zero_grad(set_to_none=True)
    for batch_index, batch in enumerate(loader):
        source = batch["source"].to(device)
        structure = batch["structure"].to(device)
        target = batch["target"].to(device)
        with _autocast_context(device, precision):
            pred = _forward_model(model, batch, source, structure, device)
        loss = spectra_loss(pred.float(), target.float(), loss_cfg)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite training loss at batch {batch_index}.")
        (loss / accumulation_steps).backward()
        should_step = (batch_index + 1) % accumulation_steps == 0 or batch_index + 1 == len(loader)
        if should_step:
            if gradient_clip_norm > 0:
                total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
                if not torch.isfinite(total_norm):
                    raise FloatingPointError(f"Non-finite gradient norm at batch {batch_index}.")
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        losses.append(float(loss.detach().item()) * source.size(0))
    return float(sum(losses) / max(len(loader.dataset), 1))


def _autocast_context(device: torch.device, precision: str):
    if device.type == "cuda" and precision.lower() == "bf16":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def _forward_model(
    model: torch.nn.Module,
    batch: Dict[str, torch.Tensor],
    source: torch.Tensor,
    structure: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    if isinstance(model, PatchStructureFusionTranslator):
        kwargs: dict[str, torch.Tensor | None] = {
            "structure": structure,
            "smiles_tokens": batch.get("smiles_tokens").to(device) if "smiles_tokens" in batch else None,
            "smiles_mask": batch.get("smiles_mask").to(device) if "smiles_mask" in batch else None,
        }
        return model(source, **kwargs)
    if isinstance(model, PatchSmilesCrossTokenTranslator):
        if "smiles_tokens" not in batch or "smiles_mask" not in batch:
            raise ValueError("SMILES cross-token model received a batch without smiles_tokens/smiles_mask.")
        return model(
            source,
            smiles_tokens=batch["smiles_tokens"].to(device),
            smiles_mask=batch["smiles_mask"].to(device),
        )
    if isinstance(model, PatchSmilesStructureOnlyTranslator):
        if "smiles_tokens" not in batch or "smiles_mask" not in batch:
            raise ValueError("SMILES structure-only model received a batch without molecular tokens.")
        return model(
            source,
            smiles_tokens=batch["smiles_tokens"].to(device),
            smiles_mask=batch["smiles_mask"].to(device),
        )
    return model(source, structure)


def _build_optimizer(model: torch.nn.Module, train_cfg: Dict[str, Any]) -> torch.optim.Optimizer:
    lr = float(train_cfg.get("lr", 1e-3))
    weight_decay = float(train_cfg.get("weight_decay", 1e-5))
    structure_lr = train_cfg.get("structure_lr")
    backbone_lr_ratio = train_cfg.get("backbone_lr_ratio")
    if structure_lr is None or backbone_lr_ratio is None:
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    structure_names = ("structure_encoder", "atom_encoder", "gate", "cross_attn")
    structure_params = []
    backbone_params = []
    for name, param in model.named_parameters():
        if any(part in name for part in structure_names):
            structure_params.append(param)
        else:
            backbone_params.append(param)
    return torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": float(structure_lr) * float(backbone_lr_ratio)},
            {"params": structure_params, "lr": float(structure_lr)},
        ],
        weight_decay=weight_decay,
    )


def _load_warmstart(model: torch.nn.Module, checkpoint: str | Path | None, device: torch.device) -> None:
    if not checkpoint:
        return
    path = Path(checkpoint)
    if not path.exists():
        raise FileNotFoundError(f"Warm-start checkpoint not found: {path}")
    try:
        checkpoint_data = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint_data = torch.load(path, map_location=device)
    source_state = checkpoint_data.get("model_state", checkpoint_data)
    target_state = model.state_dict()
    copied = {
        name: value
        for name, value in source_state.items()
        if name in target_state and tuple(value.shape) == tuple(target_state[name].shape)
    }
    target_state.update(copied)
    model.load_state_dict(target_state)
    print(f"Warm-started {len(copied)} compatible tensors from {path}")


def _apply_freeze_schedule(model: torch.nn.Module, epoch: int, train_cfg: Dict[str, Any]) -> None:
    freeze_epochs = int(train_cfg.get("freeze_spectral_epochs", 0) or 0)
    if freeze_epochs <= 0:
        return
    structure_names = ("structure_encoder", "atom_encoder", "gate", "cross_attn")
    freeze_backbone = epoch <= freeze_epochs
    for name, param in model.named_parameters():
        if any(part in name for part in structure_names):
            param.requires_grad = True
        else:
            param.requires_grad = not freeze_backbone
