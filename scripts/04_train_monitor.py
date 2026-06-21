"""Train reliability monitor baselines and calibrate alarm thresholds."""

import _bootstrap  # noqa: F401

from src.utils.cli import run_stage_cli
from src.monitors.training import train_monitor


if __name__ == "__main__":
    raise SystemExit(
        run_stage_cli(
            stage="train_monitor",
            description=__doc__,
            executor=train_monitor,
        )
    )
