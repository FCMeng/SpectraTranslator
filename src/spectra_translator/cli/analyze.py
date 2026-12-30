from __future__ import annotations

import argparse

from spectra_translator.analysis.runner import ANALYSES, run_analysis
from spectra_translator.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run chemistry-centered campaign analyses.")
    parser.add_argument("--analysis", required=True, choices=[*ANALYSES, "all"])
    parser.add_argument("--config", default="configs/analysis.yaml")
    args = parser.parse_args()
    outputs = run_analysis(args.analysis, load_config(args.config))
    print(f"Generated {len(outputs)} analysis artifacts.")
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
