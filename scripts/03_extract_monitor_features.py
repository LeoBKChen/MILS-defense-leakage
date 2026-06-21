"""Extract the fixed-order 10-dimensional V_MVP monitor features."""

import argparse

import _bootstrap  # noqa: F401

from src.monitors.features import extract_monitor_features
from src.utils.cli import run_stage_cli


def configure_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=("train", "val", "test", "cross_dataset_test"),
        help="Optional subset used for pilot execution.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        help="Optional per-split cap used only for pilot execution.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Require all Hugging Face assets to be cached.",
    )


if __name__ == "__main__":
    raise SystemExit(
        run_stage_cli(
            stage="extract_monitor_features",
            description=__doc__,
            configure_parser=configure_parser,
            executor=extract_monitor_features,
        )
    )
