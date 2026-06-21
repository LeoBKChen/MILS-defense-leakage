"""Run the dynamic-defense-aware EOT-PGD attack."""

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401

from src.attacks.eot import attack_eot
from src.utils.cli import run_stage_cli


def configure_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--max-samples", type=int, help="Pilot sample cap.")
    parser.add_argument(
        "--start-index",
        type=int,
        default=0,
        help="Start offset within the Phase 7 attempted sample table.",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append a disjoint chunk to canonical EOT outputs.",
    )
    parser.add_argument(
        "--run-name",
        help="Optional output subdirectory name for pilot runs.",
    )
    parser.add_argument("--offline", action="store_true")
    parser.add_argument(
        "--output-metrics",
        type=Path,
        help="Optional metrics path for a pilot run.",
    )


if __name__ == "__main__":
    raise SystemExit(
        run_stage_cli(
            stage="attack_eot",
            description=__doc__,
            configure_parser=configure_parser,
            executor=attack_eot,
        )
    )
