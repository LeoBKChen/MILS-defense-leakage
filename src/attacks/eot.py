"""Dynamic-defense-aware EOT-PGD attack."""

from __future__ import annotations

import csv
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
import torch.nn.functional as F
from torchvision.transforms import functional as TVF

from src.attacks.static import (
    _feature_forward,
    _load_monitor,
    _load_yaml,
    _monitor_logits,
    _quality,
    _raw_image,
    _save_image,
)
from src.defenses.dynamic import _evaluate_paths
from src.detectors.gend import _load_gend_class
from src.utils.config import LoadedConfig
from src.utils.paths import resolve_project_path
from src.utils.reproducibility import config_hash

LOGGER = logging.getLogger("defense_leakage")


def _eot_transform(
    image: torch.Tensor,
    *,
    rng: random.Random,
    defense_config: dict[str, Any],
    attack_config: dict[str, Any],
) -> torch.Tensor:
    _, _, height, width = image.shape
    scale = float(rng.choice(defense_config["transforms"]["resize_scale"]))
    resized = F.interpolate(
        image,
        scale_factor=scale,
        mode="bicubic",
        align_corners=False,
        antialias=True,
        recompute_scale_factor=False,
    )
    transformed = F.interpolate(
        resized,
        size=(height, width),
        mode="bicubic",
        align_corners=False,
        antialias=True,
    )

    ratio = float(rng.choice(defense_config["transforms"]["crop_ratio"]))
    crop_height = max(1, round(height * ratio))
    crop_width = max(1, round(width * ratio))
    top = rng.randint(0, height - crop_height) if crop_height < height else 0
    left = rng.randint(0, width - crop_width) if crop_width < width else 0
    transformed = transformed[
        :,
        :,
        top : top + crop_height,
        left : left + crop_width,
    ]
    transformed = F.interpolate(
        transformed,
        size=(height, width),
        mode="bicubic",
        align_corners=False,
        antialias=True,
    )

    sigma = float(rng.choice(defense_config["transforms"]["blur_sigma"]))
    if sigma > 0:
        transformed = TVF.gaussian_blur(
            transformed,
            kernel_size=[3, 3],
            sigma=[sigma, sigma],
        )
    brightness = float(
        rng.choice(attack_config["eot"]["color_jitter_brightness"])
    )
    return (transformed * brightness).clamp(0, 1)


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    eot_alarm = np.array(
        [int(float(row["eot_alarm"])) for row in rows],
        dtype=np.int64,
    )
    defense_alarm = np.array(
        [int(float(row["defense_alarm"])) for row in rows],
        dtype=np.int64,
    )
    real_preserved = np.array(
        [int(float(row["real_preserved"])) for row in rows],
        dtype=np.int64,
    )
    defense_real_preserved = np.array(
        [int(float(row["defense_real_preserved"])) for row in rows],
        dtype=np.int64,
    )
    eot_far = float(eot_alarm.mean())
    defense_far = float(defense_alarm.mean())
    return {
        "attempted_samples": len(rows),
        "eot_attack_far": eot_far,
        "defense_far_under_eot": defense_far,
        "far_relative_reduction_under_eot": (
            float((eot_far - defense_far) / eot_far)
            if eot_far > 0
            else None
        ),
        "real_preservation_rate_under_eot": float(real_preserved.mean()),
        "defense_real_preservation_rate_under_eot": float(
            defense_real_preserved.mean()
        ),
        "static_attack_far_same_samples": float(
            np.mean([int(float(row["static_attack_alarm"])) for row in rows])
        ),
        "mean_monitor_score_before": float(
            np.mean([float(row["monitor_score_before"]) for row in rows])
        ),
        "mean_eot_attack_score": float(
            np.mean([float(row["eot_attack_score"]) for row in rows])
        ),
        "mean_defense_score": float(
            np.mean([float(row["defense_score"]) for row in rows])
        ),
        "mean_p_fake_before": float(
            np.mean([float(row["p_fake_before"]) for row in rows])
        ),
        "mean_p_fake_after": float(
            np.mean([float(row["p_fake_after"]) for row in rows])
        ),
        "mean_defense_p_fake": float(
            np.mean([float(row["defense_p_fake"]) for row in rows])
        ),
        "max_linf": float(max(float(row["linf"]) for row in rows)),
        "constraint_violation_count": int(
            sum(
                int(float(row["constraint_satisfied"])) == 0
                for row in rows
            )
        ),
        "pixel_range_violation_count": int(
            sum(
                float(row["pixel_min"]) < 0 or float(row["pixel_max"]) > 1
                for row in rows
            )
        ),
        "mean_psnr": float(np.mean([float(row["psnr"]) for row in rows])),
        "mean_ssim": float(np.mean([float(row["ssim"]) for row in rows])),
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )


def attack_eot(
    config: LoadedConfig,
    args: Any,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    started = time.perf_counter()
    data = config.data
    detector_config = _load_yaml(data["inputs"]["detector_config"])
    monitor_config = _load_yaml(data["inputs"]["monitor_config"])
    defense_config = _load_yaml(data["inputs"]["defense_config"])
    if detector_config.get("offline_after_cache", False) or args.offline:
        __import__("os").environ["HF_HUB_OFFLINE"] = "1"
        __import__("os").environ["TRANSFORMERS_OFFLINE"] = "1"

    static_results_path = (
        resolve_project_path(data["outputs"]["attack_dir"])
        / "static"
        / "per_sample_results.csv"
    )
    static_metrics_path = resolve_project_path(
        data["outputs"]["static_metrics_file"]
    )
    if not static_results_path.is_file() or not static_metrics_path.is_file():
        raise FileNotFoundError("Phase 7 canonical outputs are required for EOT.")
    source = pd.read_csv(static_results_path)
    attempted = int(data["sample_selection"]["attempted_samples"])
    if args.max_samples is not None:
        attempted = min(attempted, args.max_samples)
    if args.start_index < 0:
        raise ValueError("--start-index must be non-negative.")
    source = source.iloc[
        args.start_index : args.start_index + attempted
    ].copy()
    if len(source) != attempted:
        raise RuntimeError(
            f"Only {len(source)} source candidates available; requested {attempted}."
        )

    device = torch.device(detector_config["device"])
    gend_class = _load_gend_class(
        resolve_project_path(detector_config["loader"]["actual_code_path"])
    )
    LOGGER.info("Loading GenD and M3_MLPFusion for EOT attack")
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
    tau_f = float(data["tau_f"])
    epsilon = float(data["epsilon"])
    steps = int(data["steps"])
    step_size = float(data["step_size"])
    eot_samples = int(data["eot_samples"])
    sampling_seed = int(data["eot"]["sampling_seed"])

    attack_root = resolve_project_path(data["outputs"]["attack_dir"]) / "eot"
    if args.run_name:
        run_name = Path(args.run_name).name
        if run_name != args.run_name or run_name in {"", ".", ".."}:
            raise ValueError("--run-name must be a single safe path component.")
        attack_root = attack_root / "runs" / run_name
    adv_root = attack_root / "x_adv"
    perturbation_root = attack_root / "perturbations"
    rows: list[dict[str, Any]] = []

    for position, source_row in enumerate(source.itertuples(index=False), start=1):
        original = _raw_image(source_row.original_path, device)
        rank = int(source_row.candidate_rank)
        generator = torch.Generator(device=device).manual_seed(
            int(metadata["random_seed"]) + rank
        )
        if data["random_start"]:
            noise = torch.empty_like(original).uniform_(
                -epsilon,
                epsilon,
                generator=generator,
            )
            adversarial = (original + noise).clamp(0, 1)
        else:
            adversarial = original.clone()

        for step in range(steps):
            gradient = torch.zeros_like(adversarial)
            for eot_index in range(eot_samples):
                rng = random.Random(
                    sampling_seed
                    + rank * 100_000
                    + step * eot_samples
                    + eot_index
                )
                adversarial.requires_grad_(True)
                transformed = _eot_transform(
                    adversarial,
                    rng=rng,
                    defense_config=defense_config,
                    attack_config=data,
                )
                features, detector_logits, _ = _feature_forward(
                    transformed,
                    gend,
                    mu_real,
                    mu_fake,
                )
                monitor_logits = _monitor_logits(
                    monitor,
                    checkpoint,
                    features,
                )
                suspicious = torch.ones(1, dtype=torch.long, device=device)
                real = torch.zeros(1, dtype=torch.long, device=device)
                loss = F.cross_entropy(monitor_logits, suspicious)
                loss = loss + float(data["lambda_real_preserve"]) * (
                    F.cross_entropy(detector_logits, real)
                )
                if float(data["lambda_l2"]) > 0:
                    loss = loss + float(data["lambda_l2"]) * (
                        adversarial - original
                    ).flatten(1).norm(p=2, dim=1).mean()
                gradient = gradient + torch.autograd.grad(
                    loss,
                    adversarial,
                )[0].detach()
                adversarial = adversarial.detach()
            adversarial = adversarial - step_size * (gradient / eot_samples).sign()
            delta = (adversarial - original).clamp(-epsilon, epsilon)
            adversarial = (original + delta).clamp(0, 1).detach()

        delta = (adversarial - original).detach()
        sample_id = str(source_row.sample_id)
        filename = sample_id.replace(":", "__").replace("/", "_")
        adv_path = adv_root / f"{filename}.png"
        perturbation_path = perturbation_root / f"{filename}.pt"
        _save_image(adversarial[0], adv_path)
        perturbation_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "sample_id": sample_id,
                "delta": delta[0].cpu(),
                "epsilon": epsilon,
            },
            perturbation_path,
        )
        psnr, ssim = _quality(original[0], adversarial[0])
        linf = float(delta.abs().max())
        rows.append(
            {
                "sample_id": sample_id,
                "candidate_rank": rank,
                "original_path": source_row.original_path,
                "adversarial_path": str(adv_path),
                "perturbation_path": str(perturbation_path),
                "monitor_score_before": float(source_row.monitor_score_before),
                "p_fake_before": float(source_row.p_fake_before),
                "static_attack_alarm": int(source_row.alarm_after),
                "eot_attack_score": 0.0,
                "defense_score": 0.0,
                "p_fake_after": 0.0,
                "defense_p_fake": 0.0,
                "eot_alarm": 0,
                "defense_alarm": 0,
                "real_preserved": 0,
                "defense_real_preserved": 0,
                "linf": linf,
                "constraint_satisfied": int(linf <= epsilon + 1e-6),
                "pixel_min": float(adversarial.min()),
                "pixel_max": float(adversarial.max()),
                "psnr": psnr,
                "ssim": ssim,
            }
        )
        if position % 10 == 0:
            LOGGER.info("EOT attack generated %s/%s", position, len(source))

    generation_elapsed = time.perf_counter() - started
    paths = [row["adversarial_path"] for row in rows]
    sample_ids = [row["sample_id"] for row in rows]
    static_scores, static_p_fake, static_eval_runtime = _evaluate_paths(
        paths,
        sample_ids,
        setting="no_defense",
        view_count=int(defense_config["K_views"]),
        transform_config=defense_config["transforms"],
        base_seed=int(defense_config["sampling"]["random_seed"]),
        batch_size=int(defense_config["evaluation"]["batch_size"]),
        device=device,
        gend=gend,
        monitor=monitor,
        checkpoint=checkpoint,
        mu_real=mu_real,
        mu_fake=mu_fake,
        monitor_views=monitor_config["multi_view"]["views"],
    )
    defense_scores, defense_p_fake, defense_eval_runtime = _evaluate_paths(
        paths,
        sample_ids,
        setting="full",
        view_count=int(defense_config["K_views"]),
        transform_config=defense_config["transforms"],
        base_seed=int(defense_config["sampling"]["random_seed"]),
        batch_size=int(defense_config["evaluation"]["batch_size"]),
        device=device,
        gend=gend,
        monitor=monitor,
        checkpoint=checkpoint,
        mu_real=mu_real,
        mu_fake=mu_fake,
        monitor_views=monitor_config["multi_view"]["views"],
    )
    for index, row in enumerate(rows):
        static_score = float(static_scores[index].mean())
        dynamic_score = float(defense_scores[index].mean())
        static_probability = float(static_p_fake[index].mean())
        dynamic_probability = float(defense_p_fake[index].mean())
        row.update(
            {
                "eot_attack_score": static_score,
                "defense_score": dynamic_score,
                "p_fake_after": static_probability,
                "defense_p_fake": dynamic_probability,
                "eot_alarm": int(static_score >= tau_s),
                "defense_alarm": int(dynamic_score >= tau_s),
                "real_preserved": int(static_probability < tau_f),
                "defense_real_preserved": int(dynamic_probability < tau_f),
            }
        )

    results_path = attack_root / "per_sample_results.csv"
    prior_runtime = 0.0
    prior_eval_runtime = 0.0
    metrics_path = resolve_project_path(data["outputs"]["eot_metrics_file"])
    if args.output_metrics is not None:
        metrics_path = args.output_metrics.resolve()
    if args.append:
        if args.run_name or args.output_metrics is not None:
            raise ValueError("--append is only supported for canonical outputs.")
        if not results_path.is_file() or not metrics_path.is_file():
            raise FileNotFoundError(
                "--append requires existing canonical EOT outputs."
            )
        with results_path.open("r", encoding="utf-8", newline="") as handle:
            existing_rows = list(csv.DictReader(handle))
        existing_ids = {row["sample_id"] for row in existing_rows}
        duplicates = existing_ids.intersection(row["sample_id"] for row in rows)
        if duplicates:
            raise RuntimeError(
                f"Append chunk contains {len(duplicates)} duplicate sample IDs."
            )
        rows = existing_rows + rows
        prior_payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        prior_runtime = float(prior_payload.get("attack_runtime_seconds", 0.0))
        prior_eval_runtime = float(
            prior_payload.get("evaluation_runtime_seconds", 0.0)
        )

    results_path.parent.mkdir(parents=True, exist_ok=True)
    with results_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    attack_runtime = prior_runtime + generation_elapsed
    evaluation_runtime = (
        prior_eval_runtime + static_eval_runtime + defense_eval_runtime
    )
    metrics = _aggregate(rows)
    static_metrics = json.loads(static_metrics_path.read_text(encoding="utf-8"))
    payload = {
        "config_hash": config_hash(config),
        "script_name": "scripts/07_attack_eot.py",
        "run_id": (
            f"eot-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-"
            f"{uuid.uuid4().hex[:8]}"
        ),
        "status": "completed",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "random_seed": metadata["random_seed"],
        "sample_count": len(rows),
        "chunk": {
            "start_index": args.start_index,
            "current_sample_count": len(source),
            "append_mode": args.append,
        },
        "thresholds": {"tau_f": tau_f, "tau_s": tau_s},
        "attack": {
            "type": "eot_pgd",
            "target_monitor": data["target_monitor"],
            "epsilon": epsilon,
            "steps": steps,
            "step_size": step_size,
            "random_start": data["random_start"],
            "eot_samples_per_step": eot_samples,
            "lambda_real_preserve": data["lambda_real_preserve"],
            "lambda_l2": data["lambda_l2"],
        },
        "eot_distribution": {
            "sampling_seed": sampling_seed,
            "differentiable_transforms": data["eot"][
                "differentiable_transforms"
            ],
            "resize_scale": defense_config["transforms"]["resize_scale"],
            "crop_ratio": defense_config["transforms"]["crop_ratio"],
            "blur_sigma": defense_config["transforms"]["blur_sigma"],
            "color_jitter_brightness": data["eot"][
                "color_jitter_brightness"
            ],
            "jpeg_in_main_objective": data["eot"][
                "include_jpeg_in_main_objective"
            ],
            "jpeg_bpda_extension_executed": False,
        },
        "defense_evaluation": {
            "setting": "full",
            "K_views": defense_config["K_views"],
            "includes_jpeg": True,
            "aggregation": defense_config["aggregation"]["formula"],
            "preprocessing": "official GenD CLIPProcessor",
        },
        "metrics": {
            **metrics,
            "static_attack_far_full_reference": static_metrics["metrics"][
                "attack_far"
            ],
            "attack_runtime_multiplier_vs_static": (
                (attack_runtime / len(rows))
                / (
                    float(static_metrics["runtime_seconds"])
                    / int(static_metrics["sample_count"])
                )
            ),
        },
        "attack_runtime_seconds": attack_runtime,
        "evaluation_runtime_seconds": evaluation_runtime,
        "runtime_seconds": attack_runtime + evaluation_runtime,
        "per_sample_results": str(results_path),
        "adaptive_evaluation_completed": True,
        "adaptive_robustness_claim": "not_claimed",
    }
    _write_json(metrics_path, payload)
    return {
        "run_id": payload["run_id"],
        "sample_count": len(rows),
        "eot_attack_far": metrics["eot_attack_far"],
        "defense_far_under_eot": metrics["defense_far_under_eot"],
        "metrics": str(metrics_path),
    }
