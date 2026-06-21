"""Build fixed-order V_MVP monitor features from GenD outputs."""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import DataLoader, Dataset

from src.detectors.gend import _load_gend_class
from src.utils.config import LoadedConfig
from src.utils.paths import resolve_project_path
from src.utils.reproducibility import config_hash

LOGGER = logging.getLogger("defense_leakage")
SPLITS = ("train", "val", "test", "cross_dataset_test")
OUTPUT_NAMES = {
    "train": "train_monitor_features.pt",
    "val": "val_monitor_features.pt",
    "test": "test_monitor_features.pt",
    "cross_dataset_test": "cross_dataset_monitor_features.pt",
}


def _apply_view(image: Image.Image, view: dict[str, Any]) -> Image.Image:
    name = view["name"]
    if name == "identity":
        return image
    width, height = image.size
    if name == "resize_restore":
        scale = float(view["scale"])
        resized = image.resize(
            (max(1, round(width * scale)), max(1, round(height * scale))),
            Image.Resampling.BICUBIC,
        )
        return resized.resize((width, height), Image.Resampling.BICUBIC)
    if name == "center_crop_restore":
        ratio = float(view["ratio"])
        crop_width = max(1, round(width * ratio))
        crop_height = max(1, round(height * ratio))
        left = (width - crop_width) // 2
        top = (height - crop_height) // 2
        cropped = image.crop((left, top, left + crop_width, top + crop_height))
        return cropped.resize((width, height), Image.Resampling.BICUBIC)
    if name == "gaussian_blur":
        return image.filter(ImageFilter.GaussianBlur(float(view["sigma"])))
    if name == "brightness":
        return ImageEnhance.Brightness(image).enhance(float(view["factor"]))
    raise ValueError(f"Unknown monitor view: {name}")


class TransformedFaceDataset(Dataset):
    def __init__(
        self,
        paths: list[str],
        preprocess: Any,
        views: list[dict[str, Any]],
    ) -> None:
        self.paths = paths
        self.preprocess = preprocess
        self.views = views
        self.transformed_views = views[1:]

    def __len__(self) -> int:
        return len(self.paths) * len(self.transformed_views)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        sample_index = index // len(self.transformed_views)
        view_offset = index % len(self.transformed_views)
        view_index = view_offset + 1
        with Image.open(self.paths[sample_index]) as image:
            transformed = _apply_view(
                image.convert("RGB"),
                self.views[view_index],
            )
            tensor = self.preprocess(transformed)
        return tensor, sample_index, view_index


def _load_detector_config(path: str) -> LoadedConfig:
    resolved = resolve_project_path(path)
    raw = resolved.read_text(encoding="utf-8")
    data = yaml.safe_load(raw)
    if not isinstance(data, dict):
        raise RuntimeError(f"Detector config root must be a mapping: {resolved}")
    return LoadedConfig(path=resolved, data=data, raw_text=raw)


def _load_base_outputs(
    detector_output_dir: Path,
    split: str,
) -> dict[str, Any]:
    payloads = {
        "logits": torch.load(
            detector_output_dir / f"{split}_logits.pt",
            map_location="cpu",
            weights_only=False,
        ),
        "p_fake": torch.load(
            detector_output_dir / f"{split}_p_fake.pt",
            map_location="cpu",
            weights_only=False,
        ),
        "embedding": torch.load(
            detector_output_dir / f"{split}_embeddings.pt",
            map_location="cpu",
            weights_only=False,
        ),
    }
    ids = [payload["sample_id"] for payload in payloads.values()]
    if not (ids[0] == ids[1] == ids[2]):
        raise RuntimeError(f"Detector sample alignment mismatch for {split}.")
    return {
        **{
            key: value
            for key, value in payloads["embedding"].items()
            if key != "embedding"
        },
        "logits": payloads["logits"]["logits"].float(),
        "p_fake": payloads["p_fake"]["p_fake"].float(),
        "embedding": payloads["embedding"]["embedding"].float(),
    }


def _fit_centroids(train: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    labels = train["label"]
    embeddings = train["embedding"]
    real = embeddings[labels == 0]
    fake = embeddings[labels == 1]
    if len(real) == 0 or len(fake) == 0:
        raise RuntimeError("Both classes are required to fit centroids.")
    mu_real = F.normalize(real.mean(dim=0), p=2, dim=0)
    mu_fake = F.normalize(fake.mean(dim=0), p=2, dim=0)
    return mu_real, mu_fake


def _distances(
    embeddings: torch.Tensor,
    mu_real: torch.Tensor,
    mu_fake: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    normalized = F.normalize(embeddings, p=2, dim=1)
    d_real = 1 - normalized @ mu_real
    d_fake = 1 - normalized @ mu_fake
    return d_real, d_fake, d_real - d_fake


def _transformed_outputs(
    base: dict[str, Any],
    *,
    model: Any,
    views: list[dict[str, Any]],
    batch_size: int,
    device: torch.device,
    split: str,
    max_samples: int | None,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    paths = base["face_path"]
    if max_samples is not None:
        paths = paths[:max_samples]
    sample_count = len(paths)
    view_count = len(views)
    p_fake = torch.empty((sample_count, view_count), dtype=torch.float32)
    embeddings = torch.empty(
        (sample_count, view_count, base["embedding"].shape[1]),
        dtype=torch.float32,
    )
    p_fake[:, 0] = base["p_fake"][:sample_count]
    embeddings[:, 0] = base["embedding"][:sample_count]

    dataset = TransformedFaceDataset(
        paths,
        model.feature_extractor.preprocess,
        views,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    completed = sample_count
    with torch.inference_mode():
        for batch_index, (batch, sample_indices, view_indices) in enumerate(
            loader,
            start=1,
        ):
            batch = batch.to(device, non_blocking=True)
            features = model.feature_extractor(batch)
            logits = model.model(features)
            normalized = F.normalize(features, p=2, dim=1).float().cpu()
            probabilities = logits.softmax(dim=1)[:, 1].float().cpu()
            p_fake[sample_indices, view_indices] = probabilities
            embeddings[sample_indices, view_indices] = normalized
            if batch_index % 100 == 0:
                LOGGER.info(
                    "%s multi-view: processed %s/%s transformed views",
                    split,
                    min(batch_index * batch_size, len(dataset)),
                    len(dataset),
                )
    return p_fake, embeddings, completed


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )


def extract_monitor_features(
    config: LoadedConfig,
    args: Any,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    data = config.data
    detector_config = _load_detector_config(data["inputs"]["detector_config"])
    detector_data = detector_config.data
    if detector_data.get("offline_after_cache", False) or args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    device = torch.device(detector_data["device"])
    code_path = resolve_project_path(
        detector_data["loader"]["actual_code_path"]
    )
    gend_class = _load_gend_class(code_path)
    LOGGER.info("Loading GenD model for multi-view features")
    model = gend_class.from_pretrained(detector_data["model_name"]).eval().to(device)

    detector_output_dir = resolve_project_path(
        data["inputs"]["detector_outputs_dir"]
    )
    base_outputs = {
        split: _load_base_outputs(detector_output_dir, split)
        for split in SPLITS
    }
    mu_real, mu_fake = _fit_centroids(base_outputs["train"])
    centroid_path = resolve_project_path(data["outputs"]["features_dir"]) / "centroids.pt"
    centroid_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "mu_real": mu_real,
            "mu_fake": mu_fake,
            "fit_split": "train",
            "fit_sample_count": len(base_outputs["train"]["sample_id"]),
            "fit_sample_ids_sha256": __import__("hashlib").sha256(
                "\n".join(base_outputs["train"]["sample_id"]).encode("utf-8")
            ).hexdigest(),
            "test_samples_used": False,
            "config_hash": config_hash(config),
        },
        centroid_path,
    )

    selected_splits = args.splits or list(SPLITS)
    views = data["multi_view"]["views"]
    batch_size = int(data["multi_view"]["batch_size"])
    feature_names = data["feature_names"]
    digest = config_hash(config)
    run_id = (
        f"features-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-"
        f"{uuid.uuid4().hex[:8]}"
    )
    output_dir = resolve_project_path(data["outputs"]["features_dir"])
    split_metrics: dict[str, Any] = {}
    total_started = time.perf_counter()

    for split in selected_splits:
        started = time.perf_counter()
        base = base_outputs[split]
        sample_count = (
            min(args.max_samples, len(base["sample_id"]))
            if args.max_samples is not None
            else len(base["sample_id"])
        )
        p_views, embedding_views, completed = _transformed_outputs(
            base,
            model=model,
            views=views,
            batch_size=batch_size,
            device=device,
            split=split,
            max_samples=args.max_samples,
        )
        logits = base["logits"][:sample_count]
        base_embedding = base["embedding"][:sample_count]
        d_real, d_fake, d_margin = _distances(
            base_embedding,
            mu_real,
            mu_fake,
        )
        flat_embeddings = embedding_views.reshape(
            sample_count * len(views),
            embedding_views.shape[-1],
        )
        _, _, flat_d_margin = _distances(
            flat_embeddings,
            mu_real,
            mu_fake,
        )
        d_margin_views = flat_d_margin.reshape(sample_count, len(views))
        features = torch.stack(
            [
                base["p_fake"][:sample_count],
                logits[:, 1] - logits[:, 0],
                d_real,
                d_fake,
                d_margin,
                p_views.mean(dim=1),
                p_views.var(dim=1, unbiased=False),
                p_views.max(dim=1).values - p_views.min(dim=1).values,
                d_margin_views.mean(dim=1),
                d_margin_views.var(dim=1, unbiased=False),
            ],
            dim=1,
        )
        output_name = OUTPUT_NAMES[split]
        payload = {
            "sample_id": base["sample_id"][:sample_count],
            "video_id": base["video_id"][:sample_count],
            "label": base["label"][:sample_count].clone(),
            "labels": base["label"][:sample_count].clone(),
            "dataset_name": base["dataset_name"][:sample_count],
            "split": split,
            "features": features,
            "V_MVP": features,
            "feature_names": feature_names,
            "logits": logits.clone(),
            "p_fake": base["p_fake"][:sample_count].clone(),
            "embedding": base_embedding.clone(),
            "multi_view_p_fake": p_views,
            "multi_view_d_margin": d_margin_views,
            "metadata": {
                "config_hash": digest,
                "K_views": len(views),
                "views": views,
                "centroid_fit_split": "train",
                "test_samples_used_for_centroids": False,
            },
        }
        output_path = output_dir / output_name
        torch.save(payload, output_path)
        finite = bool(torch.isfinite(features).all())
        elapsed = time.perf_counter() - started
        split_metrics[split] = {
            "sample_count": sample_count,
            "feature_shape": list(features.shape),
            "feature_names": feature_names,
            "finite": finite,
            "nan_or_inf_count": int((~torch.isfinite(features)).sum()),
            "K_views": len(views),
            "completed_samples": completed,
            "completion_rate": completed / sample_count,
            "runtime_seconds": elapsed,
            "output": str(output_path),
        }

    metrics_path = resolve_project_path(data["outputs"]["feature_metrics_file"])
    total_samples = sum(item["sample_count"] for item in split_metrics.values())
    _write_json(
        metrics_path,
        {
            "config_hash": digest,
            "script_name": "scripts/03_extract_monitor_features.py",
            "run_id": run_id,
            "status": "completed",
            "random_seed": metadata["random_seed"],
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "sample_count": total_samples,
            "thresholds": {
                "tau_f": detector_data["tau_f"],
                "tau_s": None,
            },
            "metrics": split_metrics,
            "centroids": {
                "fit_split": "train",
                "test_samples_used": False,
                "mu_real_norm": float(mu_real.norm()),
                "mu_fake_norm": float(mu_fake.norm()),
                "output": str(centroid_path),
            },
            "runtime_seconds": time.perf_counter() - total_started,
            "hardware": {
                "device": str(device),
                "gpu": (
                    torch.cuda.get_device_name(device)
                    if device.type == "cuda"
                    else None
                ),
            },
        },
    )
    return {
        "run_id": run_id,
        "sample_count": total_samples,
        "metrics": str(metrics_path),
        "centroids": str(centroid_path),
    }
