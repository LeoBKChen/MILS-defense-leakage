"""Audit datasets and create video-level split manifests."""

import argparse

import _bootstrap  # noqa: F401

from src.datasets.prepare import prepare_data
from src.utils.cli import run_stage_cli


def configure_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--mode",
        choices=("pilot", "main", "sensitivity"),
        default="main",
        help="Frame count profile from configs/dataset.yaml.",
    )
    parser.add_argument(
        "--max-ffpp-videos-per-class",
        type=int,
        help="Optional per-split cap used only for smoke tests.",
    )
    parser.add_argument(
        "--max-cross-videos",
        type=int,
        help="Optional Celeb-DF official-test cap used only for smoke tests.",
    )


if __name__ == "__main__":
    raise SystemExit(
        run_stage_cli(
            stage="prepare_data",
            description=__doc__,
            configure_parser=configure_parser,
            executor=prepare_data,
        )
    )
