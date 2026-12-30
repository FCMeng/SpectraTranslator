from __future__ import annotations

import argparse

from spectra_translator.assets import build_assets
from spectra_translator.config import load_config
from spectra_translator.release import build_release_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build publication-neutral figures and tables.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    build = subparsers.add_parser("build")
    build.add_argument("--config", default="configs/analysis.yaml")
    release = subparsers.add_parser("release-manifest")
    release.add_argument("--config", default="configs/campaign.yaml")
    args = parser.parse_args()
    if args.command == "build":
        outputs = build_assets(load_config(args.config))
        print(f"Generated {len(outputs)} publication assets.")
    else:
        campaign = load_config(args.config)
        print(build_release_manifest(campaign.get("release", {})))


if __name__ == "__main__":
    main()
