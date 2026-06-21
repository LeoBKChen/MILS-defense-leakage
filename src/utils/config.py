"""YAML configuration loading with deterministic hashing support."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised when a pipeline configuration is missing or malformed."""


@dataclass(frozen=True)
class LoadedConfig:
    path: Path
    data: dict[str, Any]
    raw_text: str


def load_config(path: str | Path) -> LoadedConfig:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise ConfigError(f"Config file does not exist: {resolved}")

    try:
        raw_text = resolved.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"Cannot read config file {resolved}: {exc}") from exc

    try:
        parsed = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {resolved}: {exc}") from exc

    if parsed is None:
        parsed = {}
    if not isinstance(parsed, dict):
        raise ConfigError(
            f"Config root must be a mapping, got {type(parsed).__name__}: "
            f"{resolved}"
        )
    return LoadedConfig(path=resolved, data=parsed, raw_text=raw_text)

