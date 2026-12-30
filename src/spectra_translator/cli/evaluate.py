from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from spectra_translator.config import load_config
from spectra_translator.plotting import plot_loss_histogram, plot_predictions
from spectra_translator.utils import ensure_dir, save_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate an IR/Raman spectra translator.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument("--checkpoint", required=True, help="Path to model checkpoint.")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    args = parser.parse_args()

    config_path = clean_cli_path(args.config)
    checkpoint_path = clean_cli_path(args.checkpoint)
    config = load_config(config_path)
    try:
        from spectra_translator.training import evaluate_split, predict_split
    except ImportError as exc:
        raise SystemExit(
            "Evaluation requires PyTorch. Install it with `pip install torch` or follow "
            "the platform-specific instructions at https://pytorch.org/get-started/locally/."
        ) from exc
    out_dir = ensure_dir(Path(config.get("output_dir", "outputs/run")) / f"eval_{args.split}")
    metrics = evaluate_split(config, checkpoint_path, args.split)
    save_json(metrics, out_dir / "metrics.json")

    pred, target, source = predict_split(config, checkpoint_path, args.split)
    per_sample_loss = np.mean((pred - target) ** 2, axis=1)
    np.savetxt(out_dir / "per_sample_mse.csv", per_sample_loss, delimiter=",", header="mse", comments="")
    plot_loss_histogram(
        per_sample_loss,
        out_dir / "loss_histogram.png",
        bins=int(config.get("eval", {}).get("loss_histogram_bins", 50)),
    )
    stratified_indices = stratified_loss_indices(
        per_sample_loss,
        samples_per_bin=int(config.get("eval", {}).get("stratified_samples_per_decile", 2)),
        n_bins=int(config.get("eval", {}).get("stratified_loss_bins", 10)),
        seed=int(config.get("eval", {}).get("stratified_plot_seed", config.get("seed", 42))),
    )
    np.savetxt(
        out_dir / "stratified_plot_indices.csv",
        stratified_indices,
        delimiter=",",
        header="split_row_index",
        comments="",
        fmt="%d",
    )
    data = np.load(Path(config["data"]["processed_dir"]) / "dataset.npz", allow_pickle=True)
    plot_predictions(
        pred,
        target,
        source,
        data["frequency"],
        out_dir / "plots",
        n=int(config.get("eval", {}).get("num_plots", 24)),
    )
    plot_predictions(
        pred,
        target,
        source,
        data["frequency"],
        out_dir / "plots_stratified_by_loss",
        indices=stratified_indices,
        losses=per_sample_loss,
    )
    print(metrics)
    print(f"Wrote evaluation artifacts: {out_dir}")


def stratified_loss_indices(losses: np.ndarray, samples_per_bin: int, n_bins: int, seed: int) -> np.ndarray:
    if len(losses) == 0 or samples_per_bin <= 0 or n_bins <= 0:
        return np.asarray([], dtype=np.int64)
    sorted_indices = np.argsort(losses)
    bins = np.array_split(sorted_indices, n_bins)
    rng = np.random.default_rng(seed)
    selected: list[int] = []
    for bin_indices in bins:
        if len(bin_indices) == 0:
            continue
        n = min(samples_per_bin, len(bin_indices))
        picked = rng.choice(bin_indices, size=n, replace=False)
        selected.extend(int(i) for i in picked[np.argsort(losses[picked])])
    return np.asarray(selected, dtype=np.int64)


def clean_cli_path(path: str) -> str:
    return path.strip().strip("\u00a0")


if __name__ == "__main__":
    main()
