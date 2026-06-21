"""Run the static monitor-aware Trust-Paralysis PGD attack."""

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401

from src.attacks.static import attack_static_monitor
from src.utils.cli import run_stage_cli


def configure_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--max-samples", type=int, help="Pilot sample cap.")
    parser.add_argument(
        "--start-index",
        type=int,
        default=0,
        help="Start offset within the deterministic candidate ranking.",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append a disjoint chunk to existing canonical results.",
    )
    parser.add_argument(
        "--reevaluate-existing",
        action="store_true",
        help="Recompute saved attack metrics with official GenD preprocessing.",
    )
    parser.add_argument("--epsilon", type=float, help="Override L-infinity epsilon.")
    parser.add_argument("--steps", type=int, help="Override PGD step count.")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument(
        "--run-name",
        help="Optional output subdirectory name for pilot and sweep runs.",
    )
    parser.add_argument(
        "--output-metrics",
        type=Path,
        help="Optional metrics path for sweep runs.",
    )


if __name__ == "__main__":
    raise SystemExit(
        run_stage_cli(
            stage="attack_static_monitor",
            description=__doc__,
            configure_parser=configure_parser,
            executor=attack_static_monitor,
        )
    )
