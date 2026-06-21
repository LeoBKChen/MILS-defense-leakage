"""Run frozen GenD inference and save logits, probabilities, and embeddings."""

import argparse

import _bootstrap  # noqa: F401

from src.detectors.gend import run_gend_detector
from src.utils.cli import run_stage_cli


def configure_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=("train", "val", "test", "cross_dataset_test"),
        help="Optional subset of manifests to process.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        help="Optional per-split cap used only for pilot runs.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Require all Hugging Face files to be available locally.",
    )


if __name__ == "__main__":
    raise SystemExit(
        run_stage_cli(
            stage="run_gend_detector",
            description=__doc__,
            configure_parser=configure_parser,
            executor=run_gend_detector,
        )
    )
