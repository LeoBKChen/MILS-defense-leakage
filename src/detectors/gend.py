"""Frozen GenD inference over prepared split manifests."""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

from src.utils.config import LoadedConfig
from src.utils.paths import PROJECT_ROOT, resolve_project_path
from src.utils.reproducibility import config_hash

LOGGER = logging.getLogger("defense_leakage")


class FaceManifestDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, preprocess: Any) -> None:
        self.frame = frame.reset_index(drop=True)
        self.preprocess = preprocess

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> torch.Tensor:
        path = Path(self.frame.iloc[index]["face_path"])
        with Image.open(path) as image:
            return self.preprocess(image.convert("RGB"))


def _load_gend_class(code_path: Path) -> type:
    spec = importlib.util.spec_from_file_location(
        "gend_hf_modeling_verified",
        code_path,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load GenD module from {code_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.GenD


def _summary_metrics(
    labels: np.ndarray,
    p_fake: np.ndarray,
    logits: np.ndarray,
    embeddings: np.ndarray,
    tau_f: float,
) -> dict[str, Any]:
    predictions = (p_fake >= tau_f).astype(np.int64)
    finite = {
        "logits": bool(np.isfinite(logits).all()),
        "p_fake": bool(np.isfinite(p_fake).all()),
        "embeddings": bool(np.isfinite(embeddings).all()),
    }
    norms = np.linalg.norm(embeddings, axis=1)
    auc = (
        float(roc_auc_score(labels, p_fake))
        if len(np.unique(labels)) == 2
        else None
    )
    return {
        "sample_count": int(len(labels)),
        "class_count": {
            "real": int((labels == 0).sum()),
            "fake": int((labels == 1).sum()),
        },
        "auc": auc,
        "accuracy": float(accuracy_score(labels, predictions)),
        "p_fake": {
            "min": float(p_fake.min()),
            "max": float(p_fake.max()),
            "mean": float(p_fake.mean()),
            "std": float(p_fake.std()),
            "p05": float(np.percentile(p_fake, 5)),
            "p50": float(np.percentile(p_fake, 50)),
            "p95": float(np.percentile(p_fake, 95)),
        },
        "embedding_norm": {
            "min": float(norms.min()),
            "max": float(norms.max()),
            "mean": float(norms.mean()),
            "std": float(norms.std()),
        },
        "all_finite": finite,
        "p_fake_in_unit_interval": bool(
            ((p_fake >= 0) & (p_fake <= 1)).all()
        ),
    }


def _common_payload(frame: pd.DataFrame, split: str) -> dict[str, Any]:
    return {
        "sample_id": frame["sample_id"].tolist(),
        "video_id": frame["video_id"].tolist(),
        "label": torch.tensor(frame["label"].to_numpy(), dtype=torch.long),
        "dataset_name": frame["dataset_name"].tolist(),
        "split": split,
        "face_path": frame["face_path"].tolist(),
    }


def _save_split_outputs(
    output_dir: Path,
    split: str,
    frame: pd.DataFrame,
    *,
    logits: torch.Tensor,
    p_fake: torch.Tensor,
    embeddings: torch.Tensor,
    config_digest: str,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    common = _common_payload(frame, split)
    torch.save(
        {
            **common,
            "logits": logits,
            "config_hash": config_digest,
        },
        output_dir / f"{split}_logits.pt",
    )
    torch.save(
        {
            **common,
            "p_fake": p_fake,
            "config_hash": config_digest,
        },
        output_dir / f"{split}_p_fake.pt",
    )
    torch.save(
        {
            **common,
            "embedding": embeddings,
            "config_hash": config_digest,
        },
        output_dir / f"{split}_embeddings.pt",
    )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )


def run_gend_detector(
    config: LoadedConfig,
    args: Any,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    data = config.data
    if data.get("offline_after_cache", False) or args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    device = torch.device(data["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false.")

    code_path = resolve_project_path(data["loader"]["actual_code_path"])
    gend_class = _load_gend_class(code_path)
    LOGGER.info("Loading GenD model %s", data["model_name"])
    model = gend_class.from_pretrained(data["model_name"]).eval().to(device)
    preprocess = model.feature_extractor.preprocess
    batch_size = int(data["batch_size"])
    tau_f = float(data["tau_f"])
    split_dir = resolve_project_path(data["inputs"]["splits_dir"])
    output_dir = resolve_project_path(data["outputs"]["detector_outputs_dir"])
    selected_splits = args.splits or [
        "train",
        "val",
        "test",
        "cross_dataset_test",
    ]
    digest = config_hash(config)
    run_id = f"gend-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}"
    split_metrics: dict[str, Any] = {}
    total_samples = 0
    total_started = time.perf_counter()

    for split in selected_splits:
        manifest = split_dir / f"{split}.csv"
        if not manifest.is_file():
            raise FileNotFoundError(f"Split manifest does not exist: {manifest}")
        frame = pd.read_csv(manifest)
        if args.max_samples is not None:
            per_class = max(args.max_samples // 2, 1)
            frame = (
                frame.groupby("label", group_keys=False)
                .head(per_class)
                .head(args.max_samples)
                .sort_index()
                .copy()
            )
        if frame.empty:
            raise RuntimeError(f"Split is empty: {split}")
        dataset = FaceManifestDataset(frame, preprocess)
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=device.type == "cuda",
        )
        logits_parts = []
        embedding_parts = []
        split_started = time.perf_counter()
        LOGGER.info("Running %s inference on %s samples", split, len(dataset))
        with torch.inference_mode():
            for batch_index, batch in enumerate(loader, start=1):
                batch = batch.to(device, non_blocking=True)
                features = model.feature_extractor(batch)
                logits = model.model(features)
                embeddings = F.normalize(features, p=2, dim=1)
                logits_parts.append(logits.float().cpu())
                embedding_parts.append(embeddings.float().cpu())
                if batch_index % 100 == 0:
                    LOGGER.info(
                        "%s: processed %s/%s",
                        split,
                        min(batch_index * batch_size, len(dataset)),
                        len(dataset),
                    )

        logits_tensor = torch.cat(logits_parts, dim=0)
        embeddings_tensor = torch.cat(embedding_parts, dim=0)
        p_fake_tensor = logits_tensor.softmax(dim=1)[:, 1]
        if len(logits_tensor) != len(frame):
            raise RuntimeError(
                f"{split} output/input mismatch: {len(logits_tensor)} != {len(frame)}"
            )
        _save_split_outputs(
            output_dir,
            split,
            frame,
            logits=logits_tensor,
            p_fake=p_fake_tensor,
            embeddings=embeddings_tensor,
            config_digest=digest,
        )
        elapsed = time.perf_counter() - split_started
        metrics = _summary_metrics(
            frame["label"].to_numpy(dtype=np.int64),
            p_fake_tensor.numpy(),
            logits_tensor.numpy(),
            embeddings_tensor.numpy(),
            tau_f,
        )
        metrics["runtime_seconds"] = elapsed
        metrics["samples_per_second"] = len(frame) / elapsed
        metrics["input_shape"] = [None, 3, *data["input_size"]]
        metrics["dtype"] = str(logits_tensor.dtype)
        split_metrics[split] = metrics
        total_samples += len(frame)

    runtime = time.perf_counter() - total_started
    hardware = {
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
    }
    base_payload = {
        "config_hash": digest,
        "script_name": "scripts/02_run_gend_detector.py",
        "run_id": run_id,
        "status": "completed",
        "random_seed": metadata["random_seed"],
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "sample_count": total_samples,
        "thresholds": {"tau_f": tau_f},
        "runtime_seconds": runtime,
        "hardware": hardware,
        "model": {
            "name": data["model_name"],
            "source_commit": data["model_source"]["verified_commit"],
            "loader": data["loader"],
            "preprocessing": data["preprocessing"],
            "batch_size": batch_size,
        },
    }
    in_domain = {
        split: value
        for split, value in split_metrics.items()
        if split != "cross_dataset_test"
    }
    cross_domain = {
        split: value
        for split, value in split_metrics.items()
        if split == "cross_dataset_test"
    }
    detector_metrics_path = resolve_project_path(data["outputs"]["metrics_file"])
    cross_metrics_path = resolve_project_path(
        data["outputs"]["cross_dataset_metrics_file"]
    )
    _write_json(
        detector_metrics_path,
        {
            **base_payload,
            "sample_count": sum(item["sample_count"] for item in in_domain.values()),
            "metrics": in_domain,
        },
    )
    _write_json(
        cross_metrics_path,
        {
            **base_payload,
            "sample_count": sum(
                item["sample_count"] for item in cross_domain.values()
            ),
            "metrics": cross_domain,
        },
    )
    return {
        "run_id": run_id,
        "sample_count": total_samples,
        "runtime_seconds": runtime,
        "detector_metrics": str(detector_metrics_path),
        "cross_dataset_metrics": str(cross_metrics_path),
    }
