from __future__ import annotations

import argparse

from spectra_translator.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Train an IR/Raman spectra translator.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    args = parser.parse_args()
    config = load_config(args.config)
    try:
        from spectra_translator.training import train_model
    except ImportError as exc:
        raise SystemExit(
            "Training requires PyTorch. Install it with `pip install torch` or follow "
            "the platform-specific instructions at https://pytorch.org/get-started/locally/."
        ) from exc
    best_path = train_model(config)
    print(f"Best checkpoint: {best_path}")


if __name__ == "__main__":
    main()
