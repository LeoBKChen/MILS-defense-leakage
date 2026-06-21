"""Static monitor-aware Trust-Paralysis PGD attack."""

from __future__ import annotations

import csv
import json
import logging
import math
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from skimage.metrics import structural_similarity
from torchvision.transforms import functional as TVF

from src.detectors.gend import _load_gend_class
from src.monitors.features import _apply_view
from src.monitors.models import MLPFusion
from src.utils.config import LoadedConfig
from src.utils.paths import resolve_project_path
from src.utils.reproducibility import config_hash

LOGGER = logging.getLogger("defense_leakage")
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def _load_yaml(path: str) -> dict[str, Any]:
    resolved = resolve_project_path(path)
    data = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise RuntimeError(f"Config root must be a mapping: {resolved}")
    return data


def _load_monitor(checkpoint_path: Path, device: torch.device) -> tuple[Any, dict]:
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    model = MLPFusion(
        checkpoint["input_dim"],
        checkpoint["hidden_dim"],
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


def _monitor_logits(
    model: MLPFusion,
    checkpoint: dict[str, Any],
    features: torch.Tensor,
) -> torch.Tensor:
    mean = checkpoint["scaler_mean"].to(features.device)
    scale = checkpoint["scaler_scale"].to(features.device)
    standardized = (features - mean) / scale
    return model(standardized) / float(checkpoint["temperature"])


def _stored_monitor_scores(
    model: MLPFusion,
    checkpoint: dict[str, Any],
    features: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    with torch.inference_mode():
        logits = _monitor_logits(model, checkpoint, features.to(device))
        return logits.double().softmax(dim=1)[:, 1].cpu()


def _raw_image(path: str, device: torch.device) -> torch.Tensor:
    with Image.open(path) as image:
        tensor = TVF.pil_to_tensor(image.convert("RGB")).float() / 255.0
    return tensor.unsqueeze(0).to(device)


def _differentiable_preprocess(images: torch.Tensor) -> torch.Tensor:
    resized = F.interpolate(
        images,
        size=(224, 224),
        mode="bicubic",
        align_corners=False,
        antialias=True,
    )
    mean = torch.tensor(
        CLIP_MEAN,
        device=images.device,
        dtype=images.dtype,
    ).view(1, 3, 1, 1)
    std = torch.tensor(
        CLIP_STD,
        device=images.device,
        dtype=images.dtype,
    ).view(1, 3, 1, 1)
    return (resized - mean) / std


def _views(images: torch.Tensor) -> torch.Tensor:
    _, _, height, width = images.shape
    resized = F.interpolate(
        images,
        scale_factor=0.9,
        mode="bicubic",
        align_corners=False,
        antialias=True,
        recompute_scale_factor=False,
    )
    resized = F.interpolate(
        resized,
        size=(height, width),
        mode="bicubic",
        align_corners=False,
        antialias=True,
    )
    crop_height = round(height * 0.95)
    crop_width = round(width * 0.95)
    top = (height - crop_height) // 2
    left = (width - crop_width) // 2
    cropped = images[:, :, top : top + crop_height, left : left + crop_width]
    cropped = F.interpolate(
        cropped,
        size=(height, width),
        mode="bicubic",
        align_corners=False,
        antialias=True,
    )
    blurred = TVF.gaussian_blur(images, kernel_size=[3, 3], sigma=[0.3, 0.3])
    brightness = (images * 0.95).clamp(0, 1)
    return torch.cat([images, resized, cropped, blurred, brightness], dim=0)


def _feature_forward(
    images: torch.Tensor,
    gend: Any,
    mu_real: torch.Tensor,
    mu_fake: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_size = images.shape[0]
    view_count = 5
    transformed = _views(images)
    processed = _differentiable_preprocess(transformed)
    raw_features = gend.feature_extractor(processed)
    embeddings = F.normalize(raw_features, p=2, dim=1)
    logits = gend.model(raw_features)
    p_fake_views = logits.softmax(dim=1)[:, 1].reshape(view_count, batch_size).T
    d_real_views = (1 - embeddings @ mu_real).reshape(view_count, batch_size).T
    d_fake_views = (1 - embeddings @ mu_fake).reshape(view_count, batch_size).T
    d_margin_views = d_real_views - d_fake_views
    base_logits = logits[:batch_size]
    base_p_fake = p_fake_views[:, 0]
    feature_vector = torch.stack(
        [
            base_p_fake,
            base_logits[:, 1] - base_logits[:, 0],
            d_real_views[:, 0],
            d_fake_views[:, 0],
            d_margin_views[:, 0],
            p_fake_views.mean(dim=1),
            p_fake_views.var(dim=1, unbiased=False),
            p_fake_views.max(dim=1).values - p_fake_views.min(dim=1).values,
            d_margin_views.mean(dim=1),
            d_margin_views.var(dim=1, unbiased=False),
        ],
        dim=1,
    )
    return feature_vector, base_logits, base_p_fake


def _official_feature_forward(
    images: torch.Tensor,
    gend: Any,
    mu_real: torch.Tensor,
    mu_fake: torch.Tensor,
    views: list[dict[str, Any]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate monitor features with the exact author-provided preprocessing."""
    pil_images = [
        TVF.to_pil_image(image.detach().cpu().clamp(0, 1))
        for image in images
    ]
    return _official_feature_forward_pil(
        pil_images,
        gend,
        mu_real,
        mu_fake,
        views,
        images.device,
    )


def _official_feature_forward_pil(
    pil_images: list[Image.Image],
    gend: Any,
    mu_real: torch.Tensor,
    mu_fake: torch.Tensor,
    views: list[dict[str, Any]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_size = len(pil_images)
    processed = torch.stack(
        [
            gend.feature_extractor.preprocess(_apply_view(image, view))
            for view in views
            for image in pil_images
        ]
    ).to(device)
    raw_features = gend.feature_extractor(processed)
    embeddings = F.normalize(raw_features, p=2, dim=1)
    logits = gend.model(raw_features)
    view_count = len(views)
    p_fake_views = logits.softmax(dim=1)[:, 1].reshape(view_count, batch_size).T
    d_real_views = (1 - embeddings @ mu_real).reshape(view_count, batch_size).T
    d_fake_views = (1 - embeddings @ mu_fake).reshape(view_count, batch_size).T
    d_margin_views = d_real_views - d_fake_views
    base_logits = logits[:batch_size]
    base_p_fake = p_fake_views[:, 0]
    feature_vector = torch.stack(
        [
            base_p_fake,
            base_logits[:, 1] - base_logits[:, 0],
            d_real_views[:, 0],
            d_fake_views[:, 0],
            d_margin_views[:, 0],
            p_fake_views.mean(dim=1),
            p_fake_views.var(dim=1, unbiased=False),
            p_fake_views.max(dim=1).values - p_fake_views.min(dim=1).values,
            d_margin_views.mean(dim=1),
            d_margin_views.var(dim=1, unbiased=False),
        ],
        dim=1,
    )
    return feature_vector, base_logits, base_p_fake


def _aggregate_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    alarm_before = np.array(
        [int(float(row["alarm_before"])) for row in rows],
        dtype=np.int64,
    )
    alarm_after = np.array(
        [int(float(row["alarm_after"])) for row in rows],
        dtype=np.int64,
    )
    real_preserved = np.array(
        [int(float(row["real_preserved"])) for row in rows],
        dtype=np.int64,
    )
    clean_car = float(alarm_before.mean())
    attack_far = float(alarm_after.mean())
    return {
        "attempted_samples": len(rows),
        "clean_car": clean_car,
        "attack_far": attack_far,
        "attack_far_increase_pp": (attack_far - clean_car) * 100,
        "real_preservation_rate": float(real_preserved.mean()),
        "mean_monitor_score_before": float(
            np.mean([float(row["monitor_score_before"]) for row in rows])
        ),
        "mean_monitor_score_after": float(
            np.mean([float(row["monitor_score_after"]) for row in rows])
        ),
        "mean_p_fake_before": float(
            np.mean([float(row["p_fake_before"]) for row in rows])
        ),
        "mean_p_fake_after": float(
            np.mean([float(row["p_fake_after"]) for row in rows])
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


def _preprocess_equivalence(
    image_path: str,
    gend: Any,
    device: torch.device,
) -> dict[str, float]:
    with Image.open(image_path) as image:
        official = gend.feature_extractor.preprocess(image.convert("RGB"))
    raw = _raw_image(image_path, device)
    differentiable = _differentiable_preprocess(raw)[0].detach().cpu()
    difference = (official.float() - differentiable).abs()
    return {
        "max_absolute_difference": float(difference.max()),
        "mean_absolute_difference": float(difference.mean()),
    }


def _save_image(tensor: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = TVF.to_pil_image(tensor.detach().cpu().clamp(0, 1))
    image.save(path, format="PNG")


def _quality(original: torch.Tensor, adversarial: torch.Tensor) -> tuple[float, float]:
    original_np = original.detach().cpu().permute(1, 2, 0).numpy()
    adversarial_np = adversarial.detach().cpu().permute(1, 2, 0).numpy()
    mse = float(np.mean((original_np - adversarial_np) ** 2))
    psnr = float("inf") if mse == 0 else 10 * math.log10(1.0 / mse)
    ssim = float(
        structural_similarity(
            original_np,
            adversarial_np,
            channel_axis=2,
            data_range=1.0,
        )
    )
    return psnr, ssim


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )


def _reevaluate_existing(
    *,
    attack_root: Path,
    metrics_path: Path,
    gend: Any,
    monitor: MLPFusion,
    checkpoint: dict[str, Any],
    mu_real: torch.Tensor,
    mu_fake: torch.Tensor,
    views: list[dict[str, Any]],
    device: torch.device,
    tau_f: float,
    tau_s: float,
) -> dict[str, Any]:
    results_path = attack_root / "per_sample_results.csv"
    if not results_path.is_file() or not metrics_path.is_file():
        raise FileNotFoundError(
            "Existing per-sample results and metrics are required for reevaluation."
        )
    with results_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError("Existing static attack result table is empty.")

    started = time.perf_counter()
    batch_size = 3
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            batch_rows = rows[start : start + batch_size]
            pil_images = []
            for row in batch_rows:
                with Image.open(row["adversarial_path"]) as image:
                    pil_images.append(image.convert("RGB").copy())
            features, _, p_fake = _official_feature_forward_pil(
                pil_images,
                gend,
                mu_real,
                mu_fake,
                views,
                device,
            )
            scores = (
                _monitor_logits(monitor, checkpoint, features)
                .double()
                .softmax(dim=1)[:, 1]
                .cpu()
                .numpy()
            )
            p_values = p_fake.double().cpu().numpy()
            for row, score, probability in zip(batch_rows, scores, p_values):
                row["monitor_score_after"] = float(score)
                row["p_fake_after"] = float(probability)
                row["alarm_after"] = int(score >= tau_s)
                row["real_preserved"] = int(probability < tau_f)
            if (start // batch_size + 1) % 25 == 0:
                LOGGER.info(
                    "Official reevaluation processed %s/%s",
                    min(start + batch_size, len(rows)),
                    len(rows),
                )

    with results_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    payload["metrics"] = _aggregate_rows(rows)
    payload["evaluation_preprocessing"] = {
        "attack_gradient": "differentiable CLIP approximation",
        "reported_after_metrics": "official GenD CLIPProcessor on saved PNG",
        "official_reevaluation": True,
        "reevaluation_runtime_seconds": time.perf_counter() - started,
    }
    payload["status"] = "completed"
    payload["timestamp"] = datetime.now(timezone.utc).isoformat()
    _write_json(metrics_path, payload)
    return {
        "run_id": payload["run_id"],
        "attempted_samples": len(rows),
        "attack_far": payload["metrics"]["attack_far"],
        "real_preservation_rate": payload["metrics"][
            "real_preservation_rate"
        ],
        "metrics": str(metrics_path),
        "official_reevaluation": True,
    }


def attack_static_monitor(
    config: LoadedConfig,
    args: Any,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    started = time.perf_counter()
    data = config.data
    detector_config = _load_yaml(data["inputs"]["detector_config"])
    monitor_config = _load_yaml(data["inputs"]["monitor_config"])
    if detector_config.get("offline_after_cache", False) or args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    device = torch.device(detector_config["device"])
    gend_class = _load_gend_class(
        resolve_project_path(detector_config["loader"]["actual_code_path"])
    )
    LOGGER.info("Loading GenD and M3_MLPFusion for static attack")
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
    test_features = torch.load(
        resolve_project_path(monitor_config["outputs"]["features_dir"])
        / "test_monitor_features.pt",
        map_location="cpu",
        weights_only=False,
    )
    detector_payload = torch.load(
        resolve_project_path(detector_config["outputs"]["detector_outputs_dir"])
        / "test_embeddings.pt",
        map_location="cpu",
        weights_only=False,
    )
    path_by_id = dict(
        zip(detector_payload["sample_id"], detector_payload["face_path"])
    )
    clean_scores = _stored_monitor_scores(
        monitor,
        checkpoint,
        test_features["features"],
        device,
    )
    labels = test_features["label"]
    p_fake = test_features["p_fake"]
    tau_f = float(data["tau_f"])
    tau_s = float(checkpoint["tau_s"])
    candidate_mask = (labels == 0) & (p_fake < tau_f) & (clean_scores < tau_s)
    candidate_indices = torch.nonzero(candidate_mask, as_tuple=False).flatten().tolist()
    candidate_indices.sort(key=lambda index: float(clean_scores[index]), reverse=True)
    attempted = int(data["sample_selection"]["attempted_samples"])
    if args.max_samples is not None:
        attempted = min(attempted, args.max_samples)
    if args.start_index < 0:
        raise ValueError("--start-index must be non-negative.")
    selected = candidate_indices[args.start_index : args.start_index + attempted]
    if len(selected) < attempted:
        raise RuntimeError(
            f"Only {len(selected)} attack candidates available; requested {attempted}."
        )

    equivalence = _preprocess_equivalence(
        path_by_id[test_features["sample_id"][selected[0]]],
        gend,
        device,
    )
    epsilon = float(args.epsilon if args.epsilon is not None else data["epsilon"])
    steps = int(args.steps if args.steps is not None else data["steps"])
    step_size = (
        2 * epsilon / steps
        if args.epsilon is not None or args.steps is not None
        else float(data["step_size"])
    )
    attack_root = resolve_project_path(data["outputs"]["attack_dir"]) / "static"
    if args.run_name:
        run_name = Path(args.run_name).name
        if run_name != args.run_name or run_name in {"", ".", ".."}:
            raise ValueError("--run-name must be a single safe path component.")
        attack_root = attack_root / "runs" / run_name
    metrics_path = resolve_project_path(data["outputs"]["static_metrics_file"])
    if args.output_metrics is not None:
        metrics_path = args.output_metrics.resolve()
    if args.reevaluate_existing:
        return _reevaluate_existing(
            attack_root=attack_root,
            metrics_path=metrics_path,
            gend=gend,
            monitor=monitor,
            checkpoint=checkpoint,
            mu_real=mu_real,
            mu_fake=mu_fake,
            views=monitor_config["multi_view"]["views"],
            device=device,
            tau_f=tau_f,
            tau_s=tau_s,
        )
    adv_root = attack_root / "x_adv"
    perturbation_root = attack_root / "perturbations"
    rows = []
    tolerance = 1e-6

    for position, index in enumerate(selected, start=1):
        sample_id = test_features["sample_id"][index]
        image_path = path_by_id[sample_id]
        original = _raw_image(image_path, device)
        generator = torch.Generator(device=device).manual_seed(
            int(metadata["random_seed"]) + index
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

        for _ in range(steps):
            adversarial.requires_grad_(True)
            attack_features, detector_logits, _ = _feature_forward(
                adversarial,
                gend,
                mu_real,
                mu_fake,
            )
            monitor_logits = _monitor_logits(
                monitor,
                checkpoint,
                attack_features,
            )
            monitor_target = torch.ones(1, dtype=torch.long, device=device)
            real_target = torch.zeros(1, dtype=torch.long, device=device)
            loss = F.cross_entropy(monitor_logits, monitor_target)
            loss = loss + float(data["lambda_real_preserve"]) * F.cross_entropy(
                detector_logits,
                real_target,
            )
            if float(data["lambda_l2"]) > 0:
                loss = loss + float(data["lambda_l2"]) * (
                    adversarial - original
                ).flatten(1).norm(p=2, dim=1).mean()
            gradient = torch.autograd.grad(loss, adversarial)[0]
            adversarial = adversarial.detach() - step_size * gradient.sign()
            delta = (adversarial - original).clamp(-epsilon, epsilon)
            adversarial = (original + delta).clamp(0, 1).detach()

        with torch.inference_mode():
            after_features, _, after_p_fake = _official_feature_forward(
                adversarial,
                gend,
                mu_real,
                mu_fake,
                monitor_config["multi_view"]["views"],
            )
            after_score = (
                _monitor_logits(monitor, checkpoint, after_features)
                .double()
                .softmax(dim=1)[0, 1]
                .item()
            )
        before_score = float(clean_scores[index])
        before_p_fake = float(p_fake[index])
        after_p_fake_value = float(after_p_fake.item())
        delta = (adversarial - original).detach()
        linf = float(delta.abs().max())
        psnr, ssim = _quality(original[0], adversarial[0])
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
        rows.append(
            {
                "sample_id": sample_id,
                "candidate_rank": args.start_index + position - 1,
                "original_path": image_path,
                "adversarial_path": str(adv_path),
                "perturbation_path": str(perturbation_path),
                "monitor_score_before": before_score,
                "monitor_score_after": after_score,
                "p_fake_before": before_p_fake,
                "p_fake_after": after_p_fake_value,
                "alarm_before": int(before_score >= tau_s),
                "alarm_after": int(after_score >= tau_s),
                "real_preserved": int(after_p_fake_value < tau_f),
                "linf": linf,
                "constraint_satisfied": int(linf <= epsilon + tolerance),
                "pixel_min": float(adversarial.min()),
                "pixel_max": float(adversarial.max()),
                "psnr": psnr,
                "ssim": ssim,
            }
        )
        if position % 25 == 0:
            LOGGER.info("Static attack processed %s/%s", position, len(selected))

    results_path = attack_root / "per_sample_results.csv"
    prior_runtime = 0.0
    if args.append:
        if args.run_name:
            raise ValueError("--append is only supported for canonical outputs.")
        if not results_path.is_file():
            raise FileNotFoundError(
                "--append requires an existing canonical per-sample result table."
            )
        with results_path.open("r", encoding="utf-8", newline="") as handle:
            existing_rows = list(csv.DictReader(handle))
        existing_ids = {row["sample_id"] for row in existing_rows}
        duplicate_ids = existing_ids.intersection(row["sample_id"] for row in rows)
        if duplicate_ids:
            raise RuntimeError(
                f"Append chunk contains {len(duplicate_ids)} duplicate sample IDs."
            )
        rows = existing_rows + rows
        existing_metrics_path = resolve_project_path(
            data["outputs"]["static_metrics_file"]
        )
        if existing_metrics_path.is_file():
            prior_payload = json.loads(
                existing_metrics_path.read_text(encoding="utf-8")
            )
            prior_runtime = float(prior_payload.get("runtime_seconds", 0.0))
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with results_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    aggregate_metrics = _aggregate_rows(rows)
    attack_far = aggregate_metrics["attack_far"]
    run_id = (
        f"static-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-"
        f"{uuid.uuid4().hex[:8]}"
    )
    payload = {
        "config_hash": config_hash(config),
        "script_name": "scripts/05_attack_static_monitor.py",
        "run_id": run_id,
        "status": "completed",
        "random_seed": metadata["random_seed"],
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "sample_count": len(rows),
        "thresholds": {
            "tau_f": tau_f,
            "tau_s": tau_s,
        },
        "attack": {
            "type": data["attack_type"],
            "target_monitor": data["target_monitor"],
            "run_name": args.run_name,
            "epsilon": epsilon,
            "steps": steps,
            "step_size": step_size,
            "random_start": data["random_start"],
            "lambda_real_preserve": data["lambda_real_preserve"],
            "lambda_l2": data["lambda_l2"],
            "candidate_start_index": args.start_index,
            "append_mode": args.append,
        },
        "metrics": aggregate_metrics,
        "evaluation_preprocessing": {
            "attack_gradient": "differentiable CLIP approximation",
            "reported_after_metrics": "official GenD CLIPProcessor",
            "official_reevaluation": True,
        },
        "preprocessing_equivalence": equivalence,
        "runtime_seconds": prior_runtime + time.perf_counter() - started,
        "per_sample_results": str(results_path),
    }
    _write_json(metrics_path, payload)
    return {
        "run_id": run_id,
        "attempted_samples": len(rows),
        "attack_far": attack_far,
        "real_preservation_rate": aggregate_metrics[
            "real_preservation_rate"
        ],
        "metrics": str(metrics_path),
    }
