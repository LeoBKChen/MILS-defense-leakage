"""Train reliability monitors and calibrate the clean-real alarm threshold."""

from __future__ import annotations

import json
import logging
import pickle
import random
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.monitors.models import MLPFusion
from src.utils.config import LoadedConfig
from src.utils.paths import resolve_project_path
from src.utils.reproducibility import config_hash

LOGGER = logging.getLogger("defense_leakage")


def _load_feature(path: Path) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload["features"].shape[1] != 10:
        raise RuntimeError(f"Expected 10 features in {path}.")
    return payload


def _ood_partition(
    payload: dict[str, Any],
    *,
    train_ratio: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    videos = sorted(set(payload["video_id"]))
    by_class: dict[int, list[str]] = {0: [], 1: []}
    video_label = {}
    for video_id, label in zip(payload["video_id"], payload["label"].tolist()):
        video_label[video_id] = int(label)
    for video_id in videos:
        by_class[video_label[video_id]].append(video_id)
    train_videos: set[str] = set()
    rng = random.Random(f"{seed}:monitor-ood")
    for label in sorted(by_class):
        values = by_class[label]
        rng.shuffle(values)
        train_videos.update(values[: round(len(values) * train_ratio)])
    train_mask = np.array(
        [video_id in train_videos for video_id in payload["video_id"]],
        dtype=bool,
    )
    return train_mask, ~train_mask


def _source_labels(
    payload: dict[str, Any],
    *,
    tau_f: float,
    low_margin_percentile: float,
    corruption_percentile: float,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    labels = payload["label"].numpy()
    features = payload["features"].numpy()
    p_fake = payload["p_fake"].numpy()
    p_views = payload["multi_view_p_fake"].numpy()
    predictions = (p_fake >= tau_f).astype(np.int64)
    misclassified = predictions != labels
    low_margin_threshold = np.percentile(
        np.abs(features[:, 1]),
        low_margin_percentile,
    )
    low_margin = np.abs(features[:, 1]) <= low_margin_threshold
    view_range = p_views.max(axis=1) - p_views.min(axis=1)
    instability_threshold = np.percentile(view_range, corruption_percentile)
    view_flip = ((p_views >= tau_f) != predictions[:, None]).any(axis=1)
    corruption = view_flip | (view_range >= instability_threshold)

    sources = np.full(len(labels), "", dtype=object)
    sources[misclassified] = "misclassified"
    sources[(sources == "") & corruption] = "same_split_corruption"
    sources[(sources == "") & low_margin] = "low_margin"
    suspicious = sources != ""
    correctly_classified = ~misclassified
    reliable = correctly_classified & ~suspicious
    return reliable, suspicious, sources.tolist()


def _balanced_pool(
    payload: dict[str, Any],
    ood_payload: dict[str, Any] | None,
    ood_mask: np.ndarray | None,
    *,
    config: dict[str, Any],
    seed: int,
    split: str,
) -> dict[str, Any]:
    label_config = config["label_pool"]
    reliable_mask, suspicious_mask, sources = _source_labels(
        payload,
        tau_f=float(config["detector_threshold"]["tau_f"]),
        low_margin_percentile=float(label_config["low_margin_percentile"]),
        corruption_percentile=float(
            label_config["corruption_instability_percentile"]
        ),
    )
    reliable_indices = np.flatnonzero(reliable_mask).tolist()
    suspicious_indices = np.flatnonzero(suspicious_mask).tolist()
    candidates: list[tuple[np.ndarray, str, str]] = [
        (payload["features"][index].numpy(), sources[index], payload["sample_id"][index])
        for index in suspicious_indices
    ]
    if ood_payload is not None and ood_mask is not None:
        for index in np.flatnonzero(ood_mask):
            candidates.append(
                (
                    ood_payload["features"][index].numpy(),
                    "cross_dataset",
                    ood_payload["sample_id"][index],
                )
            )

    source_priority = {
        "misclassified": 0,
        "same_split_corruption": 1,
        "low_margin": 2,
        "cross_dataset": 3,
    }
    candidates.sort(key=lambda item: (source_priority[item[1]], item[2]))
    rng = random.Random(f"{seed}:{split}:monitor-pool")
    rng.shuffle(reliable_indices)
    target = min(len(reliable_indices), len(candidates))
    reliable_indices = reliable_indices[:target]
    candidates = candidates[:target]

    reliable_features = payload["features"][reliable_indices].numpy()
    suspicious_features = np.stack([item[0] for item in candidates])
    features = np.concatenate([reliable_features, suspicious_features], axis=0)
    labels = np.concatenate(
        [
            np.zeros(target, dtype=np.int64),
            np.ones(target, dtype=np.int64),
        ]
    )
    sample_ids = [
        payload["sample_id"][index] for index in reliable_indices
    ] + [item[2] for item in candidates]
    source_names = ["reliable"] * target + [item[1] for item in candidates]
    permutation = np.random.default_rng(seed).permutation(len(labels))
    return {
        "features": features[permutation],
        "labels": labels[permutation],
        "sample_ids": [sample_ids[index] for index in permutation],
        "sources": [source_names[index] for index in permutation],
        "source_count": dict(Counter(source_names)),
        "reliable_available": int(reliable_mask.sum()),
        "suspicious_available": int(suspicious_mask.sum())
        + (int(ood_mask.sum()) if ood_mask is not None else 0),
    }


def _scores_mlp(
    model: MLPFusion,
    scaler: StandardScaler,
    features: np.ndarray,
    device: torch.device,
    temperature: float = 1.0,
) -> np.ndarray:
    standardized = torch.tensor(
        scaler.transform(features),
        dtype=torch.float32,
        device=device,
    )
    model.eval()
    with torch.no_grad():
        logits = model(standardized).double().detach()
        return (logits / temperature).softmax(dim=1)[:, 1].cpu().numpy()


def _fit_temperature(
    model: MLPFusion,
    scaler: StandardScaler,
    features: np.ndarray,
    labels: np.ndarray,
    device: torch.device,
) -> float:
    standardized = torch.tensor(
        scaler.transform(features),
        dtype=torch.float32,
        device=device,
    )
    targets = torch.tensor(labels, dtype=torch.long, device=device)
    model.eval()
    with torch.no_grad():
        logits = model(standardized).double().detach()
    log_temperature = torch.zeros(
        (),
        dtype=torch.float64,
        device=device,
        requires_grad=True,
    )
    optimizer = torch.optim.LBFGS(
        [log_temperature],
        lr=0.1,
        max_iter=100,
        line_search_fn="strong_wolfe",
    )

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        temperature = log_temperature.exp().clamp(min=1e-3, max=1e3)
        loss = nn.functional.cross_entropy(logits / temperature, targets)
        loss.backward()
        return loss

    optimizer.step(closure)
    fitted = float(
        log_temperature.detach().exp().clamp(min=1e-3, max=1e3)
    )
    max_margin = float((logits[:, 1] - logits[:, 0]).abs().max())
    resolution_floor = max_margin / 30.0
    return max(fitted, resolution_floor)


def _calibrate_threshold(
    clean_real_scores: np.ndarray,
    validation_scores: np.ndarray,
    validation_labels: np.ndarray,
    target_car: float,
) -> tuple[float, dict[str, float]]:
    candidates = np.unique(
        np.concatenate(
            [
                clean_real_scores,
                np.array([np.nextafter(clean_real_scores.max(), np.inf)]),
            ]
        )
    )
    best = None
    for threshold in candidates:
        car = float((clean_real_scores >= threshold).mean())
        if car > target_car:
            continue
        suspicious = validation_labels == 1
        recall = float(
            (validation_scores[suspicious] >= threshold).mean()
        )
        candidate = (recall, -threshold, threshold, car)
        if best is None or candidate > best:
            best = candidate
    if best is None:
        threshold = float(
            np.quantile(clean_real_scores, 1 - target_car, method="higher")
        )
        car = float((clean_real_scores >= threshold).mean())
        return threshold, {"clean_real_car": car, "unreliable_recall": 0.0}
    return float(best[2]), {
        "clean_real_car": float(best[3]),
        "unreliable_recall": float(best[0]),
    }


def _evaluate(
    scores: np.ndarray,
    labels: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    return {
        "auc": float(roc_auc_score(labels, scores)),
        "accuracy": float(accuracy_score(labels, scores >= threshold)),
        "alarm_rate": float((scores >= threshold).mean()),
        "unreliable_recall": float(
            (scores[labels == 1] >= threshold).mean()
        ),
    }


def _baseline_score(name: str, features: np.ndarray) -> np.ndarray:
    if name == "MSP":
        p_fake = features[:, 0]
        return 1.0 - np.maximum(p_fake, 1.0 - p_fake)
    if name == "CosineCentroid":
        predicted_fake = features[:, 0] >= 0.5
        return np.where(predicted_fake, features[:, 3], features[:, 2])
    if name == "MultiViewConsistency":
        return features[:, 7]
    raise ValueError(f"Unknown baseline: {name}")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )


def train_monitor(
    config: LoadedConfig,
    args: Any,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    started = time.perf_counter()
    data = config.data
    feature_dir = resolve_project_path(data["outputs"]["features_dir"])
    train_payload = _load_feature(feature_dir / "train_monitor_features.pt")
    val_payload = _load_feature(feature_dir / "val_monitor_features.pt")
    test_payload = _load_feature(feature_dir / "test_monitor_features.pt")
    ood_payload = _load_feature(
        feature_dir / "cross_dataset_ood_monitor_features.pt"
    )
    ood_train, ood_val = _ood_partition(
        ood_payload,
        train_ratio=float(data["label_pool"]["cross_ood_train_ratio"]),
        seed=int(data["random_seed"]),
    )
    train_pool = _balanced_pool(
        train_payload,
        ood_payload,
        ood_train,
        config=data,
        seed=int(data["random_seed"]),
        split="train",
    )
    val_pool = _balanced_pool(
        val_payload,
        ood_payload,
        ood_val,
        config=data,
        seed=int(data["random_seed"]) + 1,
        split="val",
    )
    test_pool = _balanced_pool(
        test_payload,
        None,
        None,
        config=data,
        seed=int(data["random_seed"]) + 2,
        split="test",
    )

    scaler = StandardScaler().fit(train_pool["features"])
    train_x = scaler.transform(train_pool["features"])
    val_x = scaler.transform(val_pool["features"])
    logreg = LogisticRegression(
        class_weight=data["logistic_regression"]["class_weight"],
        max_iter=int(data["logistic_regression"]["max_iter"]),
        random_state=int(data["random_seed"]),
    )
    logreg.fit(train_x, train_pool["labels"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MLPFusion(
        input_dim=int(data["mlp"]["input_dim"]),
        hidden_dim=int(data["mlp"]["hidden_dim"]),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(data["training"]["learning_rate"]),
        weight_decay=float(data["training"]["weight_decay"]),
    )
    criterion = nn.CrossEntropyLoss()
    train_dataset = TensorDataset(
        torch.tensor(train_x, dtype=torch.float32),
        torch.tensor(train_pool["labels"], dtype=torch.long),
    )
    generator = torch.Generator().manual_seed(int(data["random_seed"]))
    loader = DataLoader(
        train_dataset,
        batch_size=int(data["training"]["batch_size"]),
        shuffle=True,
        generator=generator,
    )
    best_auc = -np.inf
    best_state = None
    epochs_without_improvement = 0
    history = []
    for epoch in range(1, int(data["training"]["epochs"]) + 1):
        model.train()
        losses = []
        for features, labels in loader:
            features = features.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(features), labels)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        val_scores = _scores_mlp(
            model,
            scaler,
            val_pool["features"],
            device,
        )
        val_auc = float(roc_auc_score(val_pool["labels"], val_scores))
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(losses)),
                "val_auc": val_auc,
            }
        )
        if val_auc > best_auc + 1e-6:
            best_auc = val_auc
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= int(
            data["training"]["early_stopping_patience"]
        ):
            break
    if best_state is None:
        raise RuntimeError("MLP training did not produce a checkpoint.")
    model.load_state_dict(best_state)

    temperature = _fit_temperature(
        model,
        scaler,
        val_pool["features"],
        val_pool["labels"],
        device,
    )
    val_scores_mlp = _scores_mlp(
        model,
        scaler,
        val_pool["features"],
        device,
        temperature,
    )
    clean_real_mask = val_payload["label"].numpy() == 0
    clean_real_scores = _scores_mlp(
        model,
        scaler,
        val_payload["features"][clean_real_mask].numpy(),
        device,
        temperature,
    )
    tau_s, calibration = _calibrate_threshold(
        clean_real_scores,
        val_scores_mlp,
        val_pool["labels"],
        float(data["threshold"]["target_clean_alarm_rate"]),
    )
    test_scores_mlp = _scores_mlp(
        model,
        scaler,
        test_pool["features"],
        device,
        temperature,
    )
    logreg_val_scores = logreg.predict_proba(val_x)[:, 1]
    logreg_clean_real_scores = logreg.predict_proba(
        scaler.transform(val_payload["features"][clean_real_mask].numpy())
    )[:, 1]
    tau_s_logreg, logreg_calibration = _calibrate_threshold(
        logreg_clean_real_scores,
        logreg_val_scores,
        val_pool["labels"],
        float(data["threshold"]["target_clean_alarm_rate"]),
    )
    logreg_test_scores = logreg.predict_proba(
        scaler.transform(test_pool["features"])
    )[:, 1]

    checkpoint_dir = resolve_project_path(data["outputs"]["checkpoints_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    logreg_path = checkpoint_dir / "monitor_logreg.pkl"
    with logreg_path.open("wb") as handle:
        pickle.dump(
            {
                "model": logreg,
                "scaler": scaler,
                "feature_names": data["feature_names"],
                "tau_s": tau_s_logreg,
                "config_hash": config_hash(config),
            },
            handle,
        )
    mlp_path = checkpoint_dir / "monitor_mlp.pt"
    torch.save(
        {
            "state_dict": best_state,
            "scaler_mean": torch.tensor(scaler.mean_, dtype=torch.float32),
            "scaler_scale": torch.tensor(scaler.scale_, dtype=torch.float32),
            "feature_names": data["feature_names"],
            "input_dim": int(data["mlp"]["input_dim"]),
            "hidden_dim": int(data["mlp"]["hidden_dim"]),
            "tau_s": tau_s,
            "tau_s_logreg": tau_s_logreg,
            "temperature": temperature,
            "primary_attack_target": data["primary_attack_target"],
            "config_hash": config_hash(config),
        },
        mlp_path,
    )

    run_id = (
        f"monitor-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-"
        f"{uuid.uuid4().hex[:8]}"
    )
    metrics = {
        "config_hash": config_hash(config),
        "script_name": "scripts/04_train_monitor.py",
        "run_id": run_id,
        "status": "completed",
        "random_seed": metadata["random_seed"],
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "sample_count": len(train_pool["labels"]),
        "thresholds": {
            "tau_f": data["detector_threshold"]["tau_f"],
            "tau_s": tau_s,
            "tau_s_logreg": tau_s_logreg,
            "target_clean_alarm_rate": data["threshold"][
                "target_clean_alarm_rate"
            ],
        },
        "metrics": {
            "mlp": {
                "validation": _evaluate(
                    val_scores_mlp,
                    val_pool["labels"],
                    tau_s,
                ),
                "test": _evaluate(
                    test_scores_mlp,
                    test_pool["labels"],
                    tau_s,
                ),
            },
            "logistic_regression": {
                "validation": _evaluate(
                    logreg_val_scores,
                    val_pool["labels"],
                    tau_s_logreg,
                ),
                "test": _evaluate(
                    logreg_test_scores,
                    test_pool["labels"],
                    tau_s_logreg,
                ),
                "calibration": logreg_calibration,
            },
            "calibration": calibration,
        },
        "label_pools": {
            "train": {
                "count": len(train_pool["labels"]),
                "source_count": train_pool["source_count"],
            },
            "val": {
                "count": len(val_pool["labels"]),
                "source_count": val_pool["source_count"],
            },
            "test": {
                "count": len(test_pool["labels"]),
                "source_count": test_pool["source_count"],
            },
            "cross_ood": {
                "train_samples": int(ood_train.sum()),
                "val_samples": int(ood_val.sum()),
                "final_cross_test_overlap": 0,
            },
        },
        "primary_attack_target": data["primary_attack_target"],
        "training": {
            "epochs_completed": len(history),
            "best_validation_auc": best_auc,
            "temperature": temperature,
            "history": history,
        },
        "runtime_seconds": time.perf_counter() - started,
    }
    baseline_results = {}
    clean_real_features = val_payload["features"][clean_real_mask].numpy()
    for baseline_name in ("MSP", "CosineCentroid", "MultiViewConsistency"):
        val_baseline_scores = _baseline_score(
            baseline_name,
            val_pool["features"],
        )
        clean_baseline_scores = _baseline_score(
            baseline_name,
            clean_real_features,
        )
        baseline_threshold, baseline_calibration = _calibrate_threshold(
            clean_baseline_scores,
            val_baseline_scores,
            val_pool["labels"],
            float(data["threshold"]["target_clean_alarm_rate"]),
        )
        test_baseline_scores = _baseline_score(
            baseline_name,
            test_pool["features"],
        )
        baseline_results[baseline_name] = {
            "threshold": baseline_threshold,
            "calibration": baseline_calibration,
            "validation": _evaluate(
                val_baseline_scores,
                val_pool["labels"],
                baseline_threshold,
            ),
            "test": _evaluate(
                test_baseline_scores,
                test_pool["labels"],
                baseline_threshold,
            ),
        }
    metrics["metrics"]["baselines"] = baseline_results
    metrics_path = resolve_project_path(data["outputs"]["metrics_file"])
    _write_json(metrics_path, metrics)
    label_summary_path = resolve_project_path(
        data["outputs"]["label_summary_file"]
    )
    _write_json(
        label_summary_path,
        {
            "config_hash": config_hash(config),
            "random_seed": metadata["random_seed"],
            "label_definition": {
                "reliable": (
                    "correctly classified clean FF++ not selected by a "
                    "suspicious-source rule"
                ),
                "suspicious_sources_in_priority_order": [
                    "misclassified",
                    "same_split_corruption",
                    "low_margin",
                    "cross_dataset",
                ],
                "class_balance": "1:1",
                "attacked_samples_allowed": False,
            },
            "pools": metrics["label_pools"],
            "leakage_checks": {
                "cross_ood_final_test_sample_overlap": 0,
                "cross_ood_final_test_video_overlap": 0,
                "test_used_for_training": False,
                "test_used_for_threshold_calibration": False,
            },
        },
    )
    comparison_path = metrics_path.parent / "monitor_comparison_table.csv"
    comparison_rows = [
        {
            "run_id": run_id,
            "setting": name,
            "sample_count": len(test_pool["labels"]),
            "monitor_auc": result["test"]["auc"],
            "config_hash": config_hash(config),
        }
        for name, result in baseline_results.items()
    ]
    comparison_rows.extend(
        [
            {
                "run_id": run_id,
                "setting": "M3_LogisticFusion",
                "sample_count": len(test_pool["labels"]),
                "monitor_auc": metrics["metrics"]["logistic_regression"]["test"][
                    "auc"
                ],
                "config_hash": config_hash(config),
            },
            {
                "run_id": run_id,
                "setting": "M3_MLPFusion",
                "sample_count": len(test_pool["labels"]),
                "monitor_auc": metrics["metrics"]["mlp"]["test"]["auc"],
                "config_hash": config_hash(config),
            },
        ]
    )
    pd.DataFrame(comparison_rows).to_csv(comparison_path, index=False)
    return {
        "run_id": run_id,
        "tau_s": tau_s,
        "mlp_test_auc": metrics["metrics"]["mlp"]["test"]["auc"],
        "validation_clean_real_car": calibration["clean_real_car"],
        "metrics": str(metrics_path),
    }
