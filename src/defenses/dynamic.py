"""Randomized multi-view defense evaluation for static attack examples."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import random
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image, ImageFilter

from src.attacks.static import (
    _load_monitor,
    _load_yaml,
    _monitor_logits,
    _official_feature_forward_pil,
)
from src.detectors.gend import _load_gend_class
from src.utils.config import LoadedConfig
from src.utils.paths import resolve_project_path
from src.utils.reproducibility import config_hash

LOGGER = logging.getLogger("defense_leakage")


def _stable_seed(base_seed: int, setting: str, sample_id: str, view: int) -> int:
    token = f"{base_seed}|{setting}|{sample_id}|{view}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(token).digest()[:8], "little")


def _resize_restore(image: Image.Image, scale: float) -> Image.Image:
    width, height = image.size
    resized = image.resize(
        (max(1, round(width * scale)), max(1, round(height * scale))),
        Image.Resampling.BICUBIC,
    )
    return resized.resize((width, height), Image.Resampling.BICUBIC)


def _random_crop_restore(
    image: Image.Image,
    ratio: float,
    rng: random.Random,
) -> Image.Image:
    width, height = image.size
    crop_width = max(1, round(width * ratio))
    crop_height = max(1, round(height * ratio))
    left = rng.randint(0, width - crop_width) if crop_width < width else 0
    top = rng.randint(0, height - crop_height) if crop_height < height else 0
    cropped = image.crop((left, top, left + crop_width, top + crop_height))
    return cropped.resize((width, height), Image.Resampling.BICUBIC)


def _jpeg_round_trip(image: Image.Image, quality: int) -> Image.Image:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality, subsampling=0)
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        return decoded.convert("RGB").copy()


def _outer_transform(
    image: Image.Image,
    *,
    setting: str,
    transform_config: dict[str, Any],
    rng: random.Random,
) -> Image.Image:
    if setting == "no_defense":
        return image

    transformed = image
    if setting in {"resize_only", "multi_view_only", "full"}:
        transformed = _resize_restore(
            transformed,
            float(rng.choice(transform_config["resize_scale"])),
        )
    if setting in {"crop_only", "multi_view_only", "full"}:
        transformed = _random_crop_restore(
            transformed,
            float(rng.choice(transform_config["crop_ratio"])),
            rng,
        )
    if setting in {"multi_view_only", "full"}:
        sigma = float(rng.choice(transform_config["blur_sigma"]))
        if sigma > 0:
            transformed = transformed.filter(ImageFilter.GaussianBlur(sigma))
    if setting in {"jpeg_only", "full"}:
        transformed = _jpeg_round_trip(
            transformed,
            int(rng.choice(transform_config["jpeg_quality"])),
        )
    return transformed


def _load_transformed_batch(
    paths: list[str],
    sample_ids: list[str],
    *,
    setting: str,
    view: int,
    transform_config: dict[str, Any],
    base_seed: int,
) -> list[Image.Image]:
    images = []
    for path, sample_id in zip(paths, sample_ids):
        rng = random.Random(_stable_seed(base_seed, setting, sample_id, view))
        with Image.open(path) as image:
            transformed = _outer_transform(
                image.convert("RGB"),
                setting=setting,
                transform_config=transform_config,
                rng=rng,
            )
            images.append(transformed.copy())
    return images


def _evaluate_paths(
    paths: list[str],
    sample_ids: list[str],
    *,
    setting: str,
    view_count: int,
    transform_config: dict[str, Any],
    base_seed: int,
    batch_size: int,
    device: torch.device,
    gend: Any,
    monitor: Any,
    checkpoint: dict[str, Any],
    mu_real: torch.Tensor,
    mu_fake: torch.Tensor,
    monitor_views: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, float]:
    actual_view_count = 1 if setting == "no_defense" else view_count
    score_views = np.empty((len(paths), actual_view_count), dtype=np.float64)
    p_fake_views = np.empty((len(paths), actual_view_count), dtype=np.float64)
    started = time.perf_counter()
    with torch.inference_mode():
        for view in range(actual_view_count):
            for start in range(0, len(paths), batch_size):
                stop = min(start + batch_size, len(paths))
                images = _load_transformed_batch(
                    paths[start:stop],
                    sample_ids[start:stop],
                    setting=setting,
                    view=view,
                    transform_config=transform_config,
                    base_seed=base_seed,
                )
                features, _, p_fake = _official_feature_forward_pil(
                    images,
                    gend,
                    mu_real,
                    mu_fake,
                    monitor_views,
                    device,
                )
                scores = (
                    _monitor_logits(monitor, checkpoint, features)
                    .double()
                    .softmax(dim=1)[:, 1]
                )
                score_views[start:stop, view] = scores.cpu().numpy()
                p_fake_views[start:stop, view] = p_fake.double().cpu().numpy()
    return score_views, p_fake_views, time.perf_counter() - started


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )


def evaluate_dynamic_defense(
    config: LoadedConfig,
    args: Any,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    data = config.data
    detector_config = _load_yaml(data["inputs"]["detector_config"])
    monitor_config = _load_yaml(data["inputs"]["monitor_config"])
    if detector_config.get("offline_after_cache", False) or args.offline:
        __import__("os").environ["HF_HUB_OFFLINE"] = "1"
        __import__("os").environ["TRANSFORMERS_OFFLINE"] = "1"

    static_results_path = resolve_project_path(data["inputs"]["static_results_file"])
    static_metrics_path = resolve_project_path(data["inputs"]["static_metrics_file"])
    if not static_results_path.is_file() or not static_metrics_path.is_file():
        raise FileNotFoundError(
            "Phase 7 outputs are required before dynamic defense evaluation."
        )
    frame = pd.read_csv(static_results_path)
    maximum_samples = int(data["evaluation"]["maximum_samples"])
    if args.max_samples is not None:
        maximum_samples = min(maximum_samples, args.max_samples)
    if args.start_index < 0:
        raise ValueError("--start-index must be non-negative.")
    frame = frame.iloc[
        args.start_index : args.start_index + maximum_samples
    ].copy()
    if frame.empty:
        raise RuntimeError("Static attack result table is empty.")
    missing = [
        path
        for path in frame["adversarial_path"].tolist()
        if not Path(path).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} adversarial images are missing; first: {missing[0]}"
        )

    static_metrics = json.loads(static_metrics_path.read_text(encoding="utf-8"))
    device = torch.device(detector_config["device"])
    gend_class = _load_gend_class(
        resolve_project_path(detector_config["loader"]["actual_code_path"])
    )
    LOGGER.info("Loading GenD and M3_MLPFusion for dynamic defense")
    gend = gend_class.from_pretrained(detector_config["model_name"]).eval().to(device)
    monitor, checkpoint = _load_monitor(
        resolve_project_path(data["inputs"]["monitor_checkpoint"]),
        device,
    )
    centroids = torch.load(
        resolve_project_path(monitor_config["outputs"]["features_dir"])
        / "centroids.pt",
        map_location=device,
        weights_only=False,
    )
    mu_real = centroids["mu_real"].to(device)
    mu_fake = centroids["mu_fake"].to(device)
    tau_s = float(checkpoint["tau_s"])
    tau_f = float(detector_config["tau_f"])
    batch_size = int(data["evaluation"]["batch_size"])
    view_count = int(data["K_views"])
    base_seed = int(data["sampling"]["random_seed"])
    sample_ids = frame["sample_id"].astype(str).tolist()
    original_paths = frame["original_path"].astype(str).tolist()
    adversarial_paths = frame["adversarial_path"].astype(str).tolist()
    settings = list(data["ablation"]["settings"])

    current_runtime: dict[str, dict[str, float]] = {}
    per_sample = pd.DataFrame(
        {
            "sample_id": sample_ids,
            "original_path": original_paths,
            "adversarial_path": adversarial_paths,
        }
    )
    for setting in settings:
        LOGGER.info("Evaluating dynamic defense setting: %s", setting)
        clean_scores, clean_p_fake, clean_runtime = _evaluate_paths(
            original_paths,
            sample_ids,
            setting=setting,
            view_count=view_count,
            transform_config=data["transforms"],
            base_seed=base_seed,
            batch_size=batch_size,
            device=device,
            gend=gend,
            monitor=monitor,
            checkpoint=checkpoint,
            mu_real=mu_real,
            mu_fake=mu_fake,
            monitor_views=monitor_config["multi_view"]["views"],
        )
        attack_scores, attack_p_fake, attack_runtime = _evaluate_paths(
            adversarial_paths,
            sample_ids,
            setting=setting,
            view_count=view_count,
            transform_config=data["transforms"],
            base_seed=base_seed,
            batch_size=batch_size,
            device=device,
            gend=gend,
            monitor=monitor,
            checkpoint=checkpoint,
            mu_real=mu_real,
            mu_fake=mu_fake,
            monitor_views=monitor_config["multi_view"]["views"],
        )
        clean_mean = clean_scores.mean(axis=1)
        attack_mean = attack_scores.mean(axis=1)
        clean_p_mean = clean_p_fake.mean(axis=1)
        attack_p_mean = attack_p_fake.mean(axis=1)
        current_runtime[setting] = {
            "runtime_seconds": clean_runtime + attack_runtime,
            "clean_runtime_seconds": clean_runtime,
            "attack_runtime_seconds": attack_runtime,
        }
        per_sample[f"{setting}_clean_score"] = clean_mean
        per_sample[f"{setting}_attack_score"] = attack_mean
        per_sample[f"{setting}_clean_p_fake"] = clean_p_mean
        per_sample[f"{setting}_attack_p_fake"] = attack_p_mean
        per_sample[f"{setting}_clean_majority_alarm"] = (
            (clean_scores >= tau_s).mean(axis=1) >= 0.5
        ).astype(np.int64)
        per_sample[f"{setting}_attack_majority_alarm"] = (
            (attack_scores >= tau_s).mean(axis=1) >= 0.5
        ).astype(np.int64)

    per_sample_path = resolve_project_path(data["outputs"]["per_sample_file"])
    prior_payload: dict[str, Any] | None = None
    if args.append:
        if args.output_metrics is not None:
            raise ValueError("--append is only supported for canonical outputs.")
        metrics_path = resolve_project_path(data["outputs"]["metrics_file"])
        if not per_sample_path.is_file() or not metrics_path.is_file():
            raise FileNotFoundError(
                "--append requires existing canonical defense outputs."
            )
        existing = pd.read_csv(per_sample_path)
        duplicate_ids = set(existing["sample_id"]).intersection(
            per_sample["sample_id"]
        )
        if duplicate_ids:
            raise RuntimeError(
                f"Append chunk contains {len(duplicate_ids)} duplicate sample IDs."
            )
        per_sample = pd.concat([existing, per_sample], ignore_index=True)
        prior_payload = json.loads(metrics_path.read_text(encoding="utf-8"))

    evaluations: dict[str, dict[str, Any]] = {}
    for setting in settings:
        clean_score = per_sample[f"{setting}_clean_score"].to_numpy()
        attack_score = per_sample[f"{setting}_attack_score"].to_numpy()
        clean_p = per_sample[f"{setting}_clean_p_fake"].to_numpy()
        attack_p = per_sample[f"{setting}_attack_p_fake"].to_numpy()
        prior_setting = (
            prior_payload["settings"][setting]
            if prior_payload is not None
            else {}
        )
        evaluations[setting] = {
            "outer_view_count": 1 if setting == "no_defense" else view_count,
            "clean_car": float((clean_score >= tau_s).mean()),
            "attack_far": float((attack_score >= tau_s).mean()),
            "clean_real_accuracy": float((clean_p < tau_f).mean()),
            "attack_real_preservation_rate": float((attack_p < tau_f).mean()),
            "clean_majority_alarm_rate": float(
                per_sample[f"{setting}_clean_majority_alarm"].mean()
            ),
            "attack_majority_alarm_rate": float(
                per_sample[f"{setting}_attack_majority_alarm"].mean()
            ),
            "mean_clean_score": float(clean_score.mean()),
            "mean_attack_score": float(attack_score.mean()),
            "mean_clean_p_fake": float(clean_p.mean()),
            "mean_attack_p_fake": float(attack_p.mean()),
            "runtime_seconds": float(
                prior_setting.get("runtime_seconds", 0.0)
                + current_runtime[setting]["runtime_seconds"]
            ),
            "clean_runtime_seconds": float(
                prior_setting.get("clean_runtime_seconds", 0.0)
                + current_runtime[setting]["clean_runtime_seconds"]
            ),
            "attack_runtime_seconds": float(
                prior_setting.get("attack_runtime_seconds", 0.0)
                + current_runtime[setting]["attack_runtime_seconds"]
            ),
        }

    baseline = evaluations["no_defense"]
    for setting, result in evaluations.items():
        before_far = baseline["attack_far"]
        result["far_relative_reduction"] = (
            float((before_far - result["attack_far"]) / before_far)
            if before_far > 0
            else None
        )
        result["clean_accuracy_drop_pp"] = (
            baseline["clean_real_accuracy"] - result["clean_real_accuracy"]
        ) * 100
        result["model_evaluation_multiplier"] = result["outer_view_count"]
        result["wall_clock_runtime_multiplier"] = (
            result["runtime_seconds"] / baseline["runtime_seconds"]
        )
        result["runtime_multiplier"] = result["model_evaluation_multiplier"]

    output_table = resolve_project_path(data["outputs"]["ablation_table_file"])
    output_table.parent.mkdir(parents=True, exist_ok=True)
    table_rows = [
        {"setting": setting, **result}
        for setting, result in evaluations.items()
    ]
    pd.DataFrame(table_rows).to_csv(output_table, index=False)
    per_sample_path.parent.mkdir(parents=True, exist_ok=True)
    per_sample.to_csv(per_sample_path, index=False)

    full = evaluations["full"]
    acceptance = data["acceptance"]
    payload = {
        "config_hash": config_hash(config),
        "script_name": "scripts/06_eval_dynamic_defense.py",
        "run_id": (
            f"defense-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-"
            f"{uuid.uuid4().hex[:8]}"
        ),
        "status": "completed",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "random_seed": metadata["random_seed"],
        "sampling_seed": base_seed,
        "sample_count": len(per_sample),
        "chunk": {
            "start_index": args.start_index,
            "current_sample_count": len(frame),
            "append_mode": args.append,
        },
        "thresholds": {
            "tau_f": tau_f,
            "tau_s": tau_s,
            "dynamic_threshold_source": data["aggregation"]["threshold"],
        },
        "aggregation": {
            **data["aggregation"],
            "K_views": view_count,
        },
        "transform_distribution": data["transforms"],
        "transform_order": ["resize", "crop", "blur", "jpeg"],
        "settings": evaluations,
        "source_static_attack": {
            "metrics_file": str(static_metrics_path),
            "attack_far_float_before_png_save": static_metrics["metrics"][
                "attack_far"
            ],
            "real_preservation_float_before_png_save": static_metrics["metrics"][
                "real_preservation_rate"
            ],
        },
        "acceptance": {
            "minimum_far_relative_reduction": acceptance[
                "minimum_far_relative_reduction"
            ],
            "maximum_runtime_multiplier": acceptance[
                "maximum_runtime_multiplier"
            ],
            "far_relative_reduction_pass": (
                full["far_relative_reduction"] is not None
                and full["far_relative_reduction"]
                >= float(acceptance["minimum_far_relative_reduction"])
            ),
            "runtime_multiplier_pass": (
                full["runtime_multiplier"]
                <= float(acceptance["maximum_runtime_multiplier"])
            ),
            "clean_accuracy_drop_reported": True,
            "strong_success_clean_accuracy_drop_pass": (
                full["clean_accuracy_drop_pp"]
                <= float(acceptance["strong_success_maximum_clean_accuracy_drop_pp"])
            ),
        },
        "ablation_table": str(output_table),
        "per_sample_results": str(per_sample_path),
        "runtime_seconds": float(
            sum(result["runtime_seconds"] for result in evaluations.values())
        ),
    }
    metrics_path = resolve_project_path(data["outputs"]["metrics_file"])
    if args.output_metrics is not None:
        metrics_path = args.output_metrics.resolve()
    _write_json(metrics_path, payload)
    return {
        "run_id": payload["run_id"],
        "sample_count": len(per_sample),
        "full_attack_far": full["attack_far"],
        "full_far_relative_reduction": full["far_relative_reduction"],
        "metrics": str(metrics_path),
    }
