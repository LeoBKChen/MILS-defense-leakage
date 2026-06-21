"""Generate report figures and tables from saved metrics."""

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401

from src.eval.figures import make_figures
from src.utils.cli import run_stage_cli


def configure_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/figures"),
    )
    parser.add_argument(
        "--tables-output",
        type=Path,
        default=Path("reports/result_tables.md"),
    )
    parser.add_argument(
        "--manifest-output",
        type=Path,
        default=Path("outputs/metadata/figure_manifest.json"),
    )
    parser.add_argument(
        "--max-embedding-samples",
        type=int,
        default=2000,
    )


if __name__ == "__main__":
    raise SystemExit(
        run_stage_cli(
            stage="make_figures",
            description=__doc__,
            config_required=False,
            allow_metrics_root=True,
            configure_parser=configure_parser,
            executor=make_figures,
        )
    )
