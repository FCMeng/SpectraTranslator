from __future__ import annotations

import argparse

from spectra_translator.campaign import check_stage, collect_stage, generate_stage, resubmit_stage, submit_stage


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate, submit, check, and collect reproducible campaigns.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("generate", "submit", "check", "collect", "resubmit"):
        sub = subparsers.add_parser(command)
        sub.add_argument("--stage", required=True)
        sub.add_argument("--config", default="configs/campaign.yaml")
        if command in {"submit", "resubmit"}:
            sub.add_argument("--dry-run", action="store_true")
        if command == "collect":
            sub.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    if args.command == "generate":
        manifest, slurm, count = generate_stage(args.stage, args.config)
        print(f"Generated {count} jobs: {manifest}\nSlurm: {slurm}")
    elif args.command == "submit":
        print(submit_stage(args.stage, args.config, dry_run=args.dry_run))
    elif args.command == "check":
        counts = check_stage(args.stage, args.config)
        print(" ".join(f"{key}={value}" for key, value in counts.items()))
        if counts["failed"] or counts["incomplete"]:
            raise SystemExit(1)
    elif args.command == "collect":
        print(collect_stage(args.stage, args.config, allow_partial=args.allow_partial))
    else:
        print(resubmit_stage(args.stage, args.config, dry_run=args.dry_run))


if __name__ == "__main__":
    main()
