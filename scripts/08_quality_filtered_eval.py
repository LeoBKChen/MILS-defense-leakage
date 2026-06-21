"""Recompute saved metrics after validation-derived quality filtering."""

import _bootstrap  # noqa: F401

from src.quality.evaluate import quality_filtered_eval
from src.utils.cli import run_stage_cli


if __name__ == "__main__":
    raise SystemExit(
        run_stage_cli(
            stage="quality_filtered_eval",
            description=__doc__,
            executor=quality_filtered_eval,
        )
    )
