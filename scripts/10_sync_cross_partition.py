"""Synchronize existing cross-dataset tensors with final-test/OOD manifests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

import _bootstrap  # noqa: F401
from src.detectors.gend import _summary_metrics


ROOT = Path(__file__).resolve().parents[1]


def _indices(sample_ids: list[str], selected: set[str]) -> torch.Tensor:
    return torch.tensor(
        [index for index, sample_id in enumerate(sample_ids) if sample_id in selected],
        dtype=torch.long,
    )


def _subset_payload(payload: dict, indices: torch.Tensor, split: str) -> dict:
    count = len(payload["sample_id"])
    result = {}
    for key, value in payload.items():
        if isinstance(value, torch.Tensor) and value.ndim > 0 and len(value) == count:
            result[key] = value.index_select(0, indices).clone()
        elif isinstance(value, list) and len(value) == count:
            result[key] = [value[index] for index in indices.tolist()]
        else:
            result[key] = value
    result["split"] = split
    if isinstance(result.get("metadata"), dict):
        result["metadata"] = {**result["metadata"], "partition_split": split}
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    split_root = ROOT / "outputs" / "splits"
    detector_root = ROOT / "outputs" / "detector_outputs"
    feature_root = ROOT / "outputs" / "features"
    final_frame = pd.read_csv(split_root / "cross_dataset_test.csv")
    ood_frame = pd.read_csv(split_root / "cross_dataset_monitor_ood.csv")
    final_ids = set(final_frame["sample_id"])
    ood_ids = set(ood_frame["sample_id"])
    if final_ids & ood_ids:
        raise RuntimeError("Cross final-test and monitor-OOD sample IDs overlap.")

    base = torch.load(
        detector_root / "cross_dataset_test_embeddings.pt",
        map_location="cpu",
        weights_only=False,
    )
    source_ids = base["sample_id"]
    source_id_set = set(source_ids)
    already_partitioned = source_id_set == final_ids
    if not already_partitioned and final_ids | ood_ids != source_id_set:
        raise RuntimeError("Partition manifests do not cover the source outputs.")
    final_indices = _indices(source_ids, final_ids)
    ood_indices = _indices(source_ids, ood_ids)

    if args.dry_run:
        print(
            json.dumps(
                {
                    "source": len(source_ids),
                    "final_test": len(final_indices),
                    "monitor_ood": len(ood_ids),
                    "overlap": 0,
                    "already_partitioned": already_partitioned,
                },
                indent=2,
            )
        )
        return 0

    if not already_partitioned:
        for suffix in ("logits", "p_fake", "embeddings"):
            path = detector_root / f"cross_dataset_test_{suffix}.pt"
            payload = torch.load(path, map_location="cpu", weights_only=False)
            torch.save(
                _subset_payload(payload, final_indices, "cross_dataset_test"),
                path,
            )
            torch.save(
                _subset_payload(payload, ood_indices, "cross_dataset_monitor_ood"),
                detector_root / f"cross_dataset_monitor_ood_{suffix}.pt",
            )

        feature_path = feature_root / "cross_dataset_monitor_features.pt"
        feature_payload = torch.load(
            feature_path,
            map_location="cpu",
            weights_only=False,
        )
        torch.save(
            _subset_payload(feature_payload, final_indices, "cross_dataset_test"),
            feature_path,
        )
        torch.save(
            _subset_payload(
                feature_payload,
                ood_indices,
                "cross_dataset_monitor_ood",
            ),
            feature_root / "cross_dataset_ood_monitor_features.pt",
        )

    probability_payload = torch.load(
        detector_root / "cross_dataset_test_p_fake.pt",
        map_location="cpu",
        weights_only=False,
    )
    logits_payload = torch.load(
        detector_root / "cross_dataset_test_logits.pt",
        map_location="cpu",
        weights_only=False,
    )
    embedding_payload = torch.load(
        detector_root / "cross_dataset_test_embeddings.pt",
        map_location="cpu",
        weights_only=False,
    )
    labels = probability_payload["label"].numpy()
    probabilities = probability_payload["p_fake"].numpy()
    metrics_path = ROOT / "outputs" / "metrics" / "cross_dataset_metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    split_metrics = metrics["metrics"]["cross_dataset_test"]
    refreshed = _summary_metrics(
        labels,
        probabilities,
        logits_payload["logits"].numpy(),
        embedding_payload["embedding"].numpy(),
        float(metrics["thresholds"]["tau_f"]),
    )
    refreshed["runtime_seconds"] = split_metrics.get("runtime_seconds")
    refreshed["samples_per_second"] = split_metrics.get("samples_per_second")
    refreshed["input_shape"] = split_metrics.get("input_shape")
    refreshed["dtype"] = split_metrics.get("dtype")
    metrics["metrics"]["cross_dataset_test"] = refreshed
    metrics["sample_count"] = len(labels)
    metrics["partition"] = {
        "final_test_samples": len(final_indices),
        "monitor_ood_samples": len(ood_ids),
        "overlap": 0,
    }
    metrics_path.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )

    feature_metrics_path = (
        ROOT / "outputs" / "metrics" / "feature_extraction_metrics.json"
    )
    feature_metrics = json.loads(feature_metrics_path.read_text(encoding="utf-8"))
    final_features = torch.load(
        feature_root / "cross_dataset_monitor_features.pt",
        map_location="cpu",
        weights_only=False,
    )
    ood_features = torch.load(
        feature_root / "cross_dataset_ood_monitor_features.pt",
        map_location="cpu",
        weights_only=False,
    )

    def feature_summary(payload: dict, output: Path) -> dict:
        values = payload["features"]
        return {
            "sample_count": len(payload["sample_id"]),
            "feature_shape": list(values.shape),
            "feature_names": payload["feature_names"],
            "finite": bool(torch.isfinite(values).all()),
            "nan_or_inf_count": int((~torch.isfinite(values)).sum()),
            "K_views": int(payload["metadata"]["K_views"]),
            "completed_samples": len(payload["sample_id"]),
            "completion_rate": 1.0,
            "runtime_seconds": None,
            "output": str(output),
        }

    feature_metrics["metrics"]["cross_dataset_test"] = feature_summary(
        final_features,
        feature_root / "cross_dataset_monitor_features.pt",
    )
    feature_metrics["metrics"]["cross_dataset_monitor_ood"] = feature_summary(
        ood_features,
        feature_root / "cross_dataset_ood_monitor_features.pt",
    )
    feature_metrics["sample_count"] = sum(
        item["sample_count"] for item in feature_metrics["metrics"].values()
    )
    feature_metrics["cross_partition"] = {
        "final_test_samples": len(final_ids),
        "monitor_ood_samples": len(ood_ids),
        "overlap": 0,
    }
    feature_metrics_path.write_text(
        json.dumps(feature_metrics, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "source": len(source_ids),
                "final_test": len(final_indices),
                "monitor_ood": len(ood_ids),
                "overlap": 0,
                "already_partitioned": already_partitioned,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
