"""Run the final reproducibility and protocol acceptance audit."""

from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401

from src.eval.finalize import finalize_experiment
from src.utils.cli import run_stage_cli


def configure_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/metadata/final_acceptance_report.json"),
    )
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=Path("reports/final_result_summary.md"),
    )
    parser.add_argument(
        "--log-output",
        type=Path,
        default=Path("reports/experiment_log.md"),
    )


def execute(_config, args: argparse.Namespace, _metadata):
    return finalize_experiment(
        output_path=args.output,
        summary_path=args.summary_output,
        log_path=args.log_output,
        random_seed=args.seed,
    )


if __name__ == "__main__":
    raise SystemExit(
        run_stage_cli(
            stage="finalize_experiment",
            description="Finalize reproducibility evidence and protocol acceptance.",
            config_required=False,
            configure_parser=configure_parser,
            executor=execute,
        )
    )
