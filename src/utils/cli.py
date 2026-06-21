"""Shared command-line contract for pipeline stages."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from collections.abc import Callable, Sequence
from typing import Any

from .config import ConfigError, LoadedConfig, load_config
from .config_validation import validate_stage_config
from .logging_utils import configure_logging
from .reproducibility import build_run_metadata, write_json
from .seed import seed_everything


def build_parser(
    *,
    stage: str,
    description: str,
    config_required: bool = True,
    allow_metrics_root: bool = False,
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--config",
        type=Path,
        required=config_required,
        help="YAML configuration file for this pipeline stage.",
    )
    if allow_metrics_root:
        parser.add_argument(
            "--metrics-root",
            type=Path,
            default=Path("outputs/metrics"),
            help="Directory containing saved metrics used for figures.",
        )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config and emit run metadata without executing the stage.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument(
        "--metadata-output",
        type=Path,
        help="Optional JSON path for dry-run/run metadata.",
    )
    parser.set_defaults(stage=stage)
    return parser


def run_stage_cli(
    *,
    stage: str,
    description: str,
    argv: Sequence[str] | None = None,
    config_required: bool = True,
    allow_metrics_root: bool = False,
    configure_parser: Callable[[argparse.ArgumentParser], None] | None = None,
    executor: Callable[[Any, argparse.Namespace, dict[str, Any]], Any] | None = None,
) -> int:
    parser = build_parser(
        stage=stage,
        description=description,
        config_required=config_required,
        allow_metrics_root=allow_metrics_root,
    )
    if configure_parser is not None:
        configure_parser(parser)
    args = parser.parse_args(argv)
    logger = configure_logging(args.verbose)

    try:
        if args.config is None:
            if config_required:
                parser.error("--config is required for this stage.")
            config = LoadedConfig(
                path=Path("<stage-default>"),
                data={},
                raw_text="",
            )
        else:
            config = load_config(args.config)
        config_kind = validate_stage_config(stage, config)
    except ConfigError as exc:
        parser.error(str(exc))

    seed_everything(args.seed)
    metadata = build_run_metadata(
        stage=stage,
        config=config,
        dry_run=args.dry_run,
        seed=args.seed,
    )
    metadata["config_kind"] = config_kind
    if allow_metrics_root:
        metadata["metrics_root"] = str(args.metrics_root.resolve())

    if args.metadata_output:
        write_json(args.metadata_output, metadata)

    if args.dry_run:
        logger.info("Dry run passed for %s", stage)
        print(json.dumps(metadata, indent=2, ensure_ascii=True))
        return 0

    if executor is not None:
        result = executor(config, args, metadata)
        if result is not None:
            metadata["result"] = result
        metadata["status"] = "completed"
        if args.metadata_output:
            write_json(args.metadata_output, metadata)
        logger.info("Completed %s", stage)
        return 0

    parser.error(
        f"{stage} execution is not implemented yet. "
        "Use --dry-run to validate the Phase 1 scaffold."
    )
    return 2
