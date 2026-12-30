from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "spectra_translator_mpl"))

import matplotlib.pyplot as plt
import numpy as np

from spectra_translator.utils import ensure_dir


def plot_predictions(
    pred: np.ndarray,
    target: np.ndarray,
    source: np.ndarray,
    frequency: np.ndarray,
    out_dir: str | Path,
    n: int = 24,
    indices: np.ndarray | None = None,
    losses: np.ndarray | None = None,
) -> None:
    out_dir = ensure_dir(out_dir)
    if indices is None:
        indices = np.arange(min(n, len(pred)))
    else:
        indices = np.asarray(indices, dtype=np.int64)
    for plot_no, i in enumerate(indices):
        fig, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
        axes[0].plot(frequency, source[i], label="source", color="#6A737D", linewidth=1.2)
        axes[0].legend(loc="upper right")
        axes[1].plot(frequency, target[i], label="target", color="#0072B2", linewidth=1.25)
        axes[1].plot(frequency, pred[i], label="pred", color="#D55E00", linewidth=1.1, alpha=0.9)
        axes[1].legend(loc="upper right")
        axes[1].set_xlabel("Frequency (cm^-1)")
        axes[0].set_ylabel("Source")
        axes[1].set_ylabel("Target / pred")
        title = f"sample={int(i)}"
        if losses is not None:
            title += f" loss={float(losses[i]):.6g}"
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(out_dir / f"prediction_{plot_no:03d}_sample_{int(i):06d}.png", dpi=160)
        plt.close(fig)


def plot_loss_histogram(losses: np.ndarray, out_path: str | Path, bins: int = 50) -> None:
    out_path = Path(out_path)
    ensure_dir(out_path.parent)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.hist(losses, bins=bins, color="#4C78A8", edgecolor="white", linewidth=0.4)
    ax.set_xlabel("Per-sample MSE loss")
    ax.set_ylabel("Count")
    ax.set_title("Evaluation loss distribution")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
