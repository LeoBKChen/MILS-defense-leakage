"""Validation-derived quality filtering over saved experiment outputs."""

from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.attacks.static import (
    _load_monitor,
    _load_yaml,
    _stored_monitor_scores,
)
from src.utils.config import LoadedConfig
from src.utils.paths import resolve_project_path
from src.utils.reproducibility import config_hash

LOGGER = logging.getLogger("defense_leakage")


def _quality_features(path: str) -> dict[str, float]:
    with Image.open(path) as image:
        grayscale = np.asarray(image.convert("L"), dtype=np.uint8)
        width, height = image.size
    return {
        "face_width": float(width),
        "face_height": float(height),
        "face_area": float(width * height),
        "laplacian_variance": float(
            cv2.Laplacian(grayscale, cv2.CV_64F).var()
        ),
        "mean_brightness": float(grayscale.mean()),
    }


def _feature_frame(
    sample_ids: list[str],
    paths: list[str],
    cache: dict[str, dict[str, float]],
) -> pd.DataFrame:
    rows = []
    for index, (sample_id, path) in enumerate(zip(sample_ids, paths), start=1):
        if path not in cache:
            cache[path] = _quality_features(path)
        rows.append({"sample_id": sample_id, "path": path, **cache[path]})
        if index % 1000 == 0:
            LOGGER.info("Quality features processed %s/%s", index, len(paths))
    return pd.DataFrame(rows)


def _percentile_variants(
    primary: dict[str, float],
) -> dict[str, dict[str, float]]:
    return {
        "lenient": {
            "min_face_area": primary["min_face_area"] / 2,
            "min_laplacian_variance": (
                primary["min_laplacian_variance"] / 2
            ),
            "min_brightness": primary["min_brightness"] / 2,
            "max_brightness": 100 - (100 - primary["max_brightness"]) / 2,
        },
        "primary": dict(primary),
        "strict": {
            "min_face_area": min(primary["min_face_area"] * 2, 25),
            "min_laplacian_variance": min(
                primary["min_laplacian_variance"] * 2,
                25,
            ),
            "min_brightness": min(primary["min_brightness"] * 2, 10),
            "max_brightness": max(
                100 - (100 - primary["max_brightness"]) * 2,
                90,
            ),
        },
    }


def _fit_thresholds(
    validation: pd.DataFrame,
    percentiles: dict[str, float],
) -> dict[str, float | None]:
    return {
        "min_face_width": None,
        "min_face_height": None,
        "min_face_area": float(
            np.percentile(
                validation["face_area"],
                percentiles["min_face_area"],
            )
        ),
        "min_laplacian_variance": float(
            np.percentile(
                validation["laplacian_variance"],
                percentiles["min_laplacian_variance"],
            )
        ),
        "min_brightness": float(
            np.percentile(
                validation["mean_brightness"],
                percentiles["min_brightness"],
            )
        ),
        "max_brightness": float(
            np.percentile(
                validation["mean_brightness"],
                percentiles["max_brightness"],
            )
        ),
        "min_face_detection_confidence": None,
    }


def _keep_mask(
    quality: pd.DataFrame,
    thresholds: dict[str, float | None],
) -> np.ndarray:
    low_quality = (
        (quality["face_area"].to_numpy() < thresholds["min_face_area"])
        | (
            quality["laplacian_variance"].to_numpy()
            < thresholds["min_laplacian_variance"]
        )
        | (
            quality["mean_brightness"].to_numpy()
            < thresholds["min_brightness"]
        )
        | (
            quality["mean_brightness"].to_numpy()
            > thresholds["max_brightness"]
        )
    )
    return ~low_quality


def _rate(values: np.ndarray | None, mask: np.ndarray | None = None) -> float | None:
    if values is None:
        return None
    selected = values if mask is None else values[mask]
    if len(selected) == 0:
        return None
    return float(selected.mean())


def _setting_metrics(
    setting: dict[str, Any],
    keep: np.ndarray,
    sensitive_ratio: float,
) -> dict[str, Any]:
    sample_count = len(keep)
    removed_count = int((~keep).sum())
    removed_ratio = removed_count / sample_count
    return {
        "sample_count": sample_count,
        "filtered_sample_count": int(keep.sum()),
        "removed_count": removed_count,
        "removed_ratio": removed_ratio,
        "car_all": _rate(setting["clean_alarm"]),
        "car_filtered": _rate(setting["clean_alarm"], keep),
        "attack_far_all": _rate(setting["attack_alarm"]),
        "attack_far_filtered": _rate(setting["attack_alarm"], keep),
        "real_preservation_all": _rate(setting["real_preservation"]),
        "real_preservation_filtered": _rate(
            setting["real_preservation"],
            keep,
        ),
        "threshold_sensitive": removed_ratio > sensitive_ratio,
        "attack_metric_applicable": setting["attack_alarm"] is not None,
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )


def quality_filtered_eval(
    config: LoadedConfig,
    args: Any,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    started = time.perf_counter()
    data = config.data
    detector_config = _load_yaml(data["inputs"]["detector_config"])
    monitor_config = _load_yaml(data["inputs"]["monitor_config"])
    validation_manifest = pd.read_csv(
        resolve_project_path(data["inputs"]["validation_split"])
    )
    validation_real = validation_manifest[
        validation_manifest["label"] == 0
    ].copy()
    if validation_real.empty:
        raise RuntimeError("Validation clean-real threshold source is empty.")

    cache: dict[str, dict[str, float]] = {}
    validation_quality = _feature_frame(
        validation_real["sample_id"].astype(str).tolist(),
        validation_real["face_path"].astype(str).tolist(),
        cache,
    )
    primary_percentiles = {
        key: float(value)
        for key, value in data["percentiles"].items()
        if key != "min_face_detection_confidence"
    }
    percentile_variants = _percentile_variants(primary_percentiles)
    threshold_variants = {
        name: _fit_thresholds(validation_quality, percentiles)
        for name, percentiles in percentile_variants.items()
    }
    thresholds = threshold_variants["primary"]
    validation_ids = validation_real["sample_id"].astype(str).tolist()
    thresholds_payload = {
        "config_hash": config_hash(config),
        "threshold_source": data["threshold_source"],
        "threshold_strategy": data["threshold_strategy"],
        "validation_clean_real_count": len(validation_real),
        "validation_sample_ids_sha256": hashlib.sha256(
            "\n".join(validation_ids).encode("utf-8")
        ).hexdigest(),
        "percentiles": primary_percentiles,
        "thresholds": thresholds,
        "face_detection_confidence": {
            "available": False,
            "reason": "not stored in prepared split manifests",
        },
        "validation_feature_summary": {
            column: {
                "min": float(validation_quality[column].min()),
                "max": float(validation_quality[column].max()),
                "mean": float(validation_quality[column].mean()),
            }
            for column in [
                "face_width",
                "face_height",
                "face_area",
                "laplacian_variance",
                "mean_brightness",
            ]
        },
    }
    thresholds_path = resolve_project_path(data["outputs"]["thresholds_file"])
    _write_json(thresholds_path, thresholds_payload)

    checkpoint_path = resolve_project_path(data["inputs"]["monitor_checkpoint"])
    monitor, checkpoint = _load_monitor(checkpoint_path, torch.device("cpu"))
    tau_s = float(checkpoint["tau_s"])
    tau_f = float(detector_config["tau_f"])
    test_features = torch.load(
        resolve_project_path(monitor_config["outputs"]["features_dir"])
        / "test_monitor_features.pt",
        map_location="cpu",
        weights_only=False,
    )
    detector_test = torch.load(
        resolve_project_path(detector_config["outputs"]["detector_outputs_dir"])
        / "test_embeddings.pt",
        map_location="cpu",
        weights_only=False,
    )
    path_by_id = dict(zip(detector_test["sample_id"], detector_test["face_path"]))
    test_scores = _stored_monitor_scores(
        monitor,
        checkpoint,
        test_features["features"],
        torch.device("cpu"),
    ).numpy()
    test_labels = test_features["label"].numpy()
    real_indices = np.flatnonzero(test_labels == 0)
    monitor_ids = [test_features["sample_id"][index] for index in real_indices]
    monitor_paths = [path_by_id[sample_id] for sample_id in monitor_ids]
    monitor_quality = _feature_frame(monitor_ids, monitor_paths, cache)

    static = pd.read_csv(
        resolve_project_path(data["inputs"]["static_results_file"])
    )
    attack_ids = static["sample_id"].astype(str).tolist()
    attack_paths = static["original_path"].astype(str).tolist()
    attack_quality = _feature_frame(attack_ids, attack_paths, cache)
    dynamic = pd.read_csv(
        resolve_project_path(data["inputs"]["dynamic_results_file"])
    ).set_index("sample_id").loc[attack_ids]
    eot = pd.read_csv(
        resolve_project_path(data["inputs"]["eot_results_file"])
    ).set_index("sample_id").loc[attack_ids]

    settings: dict[str, dict[str, Any]] = {
        "static_monitor": {
            "quality": monitor_quality,
            "clean_alarm": (test_scores[real_indices] >= tau_s).astype(np.int64),
            "attack_alarm": None,
            "real_preservation": None,
        },
        "static_attack": {
            "quality": attack_quality,
            "clean_alarm": static["alarm_before"].to_numpy(dtype=np.int64),
            "attack_alarm": static["alarm_after"].to_numpy(dtype=np.int64),
            "real_preservation": static["real_preserved"].to_numpy(
                dtype=np.int64
            ),
        },
        "dynamic_defense": {
            "quality": attack_quality,
            "clean_alarm": (
                dynamic["full_clean_score"].to_numpy() >= tau_s
            ).astype(np.int64),
            "attack_alarm": (
                dynamic["full_attack_score"].to_numpy() >= tau_s
            ).astype(np.int64),
            "real_preservation": (
                dynamic["full_attack_p_fake"].to_numpy() < tau_f
            ).astype(np.int64),
        },
        "eot_attack": {
            "quality": attack_quality,
            "clean_alarm": (
                eot["monitor_score_before"].to_numpy() >= tau_s
            ).astype(np.int64),
            "attack_alarm": eot["eot_alarm"].to_numpy(dtype=np.int64),
            "real_preservation": eot["real_preserved"].to_numpy(
                dtype=np.int64
            ),
        },
    }

    sensitive_ratio = float(data["threshold_sensitive_removed_ratio"])
    primary_results = {
        name: _setting_metrics(
            setting,
            _keep_mask(setting["quality"], thresholds),
            sensitive_ratio,
        )
        for name, setting in settings.items()
    }
    sensitivity: dict[str, Any] = {}
    for variant_name, variant_thresholds in threshold_variants.items():
        sensitivity[variant_name] = {
            "percentiles": percentile_variants[variant_name],
            "thresholds": variant_thresholds,
            "settings": {
                name: _setting_metrics(
                    setting,
                    _keep_mask(setting["quality"], variant_thresholds),
                    sensitive_ratio,
                )
                for name, setting in settings.items()
            },
        }

    table_rows = [
        {"setting": name, **metrics}
        for name, metrics in primary_results.items()
    ]
    table_path = resolve_project_path(data["outputs"]["table_file"])
    table_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(table_rows).to_csv(table_path, index=False)
    payload = {
        "config_hash": config_hash(config),
        "script_name": "scripts/08_quality_filtered_eval.py",
        "run_id": (
            f"quality-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-"
            f"{uuid.uuid4().hex[:8]}"
        ),
        "status": "completed",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "random_seed": metadata["random_seed"],
        "sample_count": {
            name: metrics["sample_count"]
            for name, metrics in primary_results.items()
        },
        "thresholds": thresholds,
        "threshold_source": data["threshold_source"],
        "validation_clean_real_count": len(validation_real),
        "filter_rule": data["filter_rule"],
        "settings": primary_results,
        "sensitivity_analysis": sensitivity,
        "threshold_sensitive_removed_ratio": sensitive_ratio,
        "thresholds_file": str(thresholds_path),
        "table_file": str(table_path),
        "runtime_seconds": time.perf_counter() - started,
    }
    metrics_path = resolve_project_path(data["outputs"]["metrics_file"])
    _write_json(metrics_path, payload)
    return {
        "run_id": payload["run_id"],
        "validation_clean_real_count": len(validation_real),
        "settings": list(primary_results),
        "metrics": str(metrics_path),
    }
