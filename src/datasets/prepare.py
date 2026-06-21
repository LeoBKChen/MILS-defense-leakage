"""Dataset audit, leakage-resistant splitting, and frame preparation."""

from __future__ import annotations

import csv
import importlib.util
import json
import logging
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.utils.config import LoadedConfig
from src.utils.paths import PROJECT_ROOT, resolve_project_path
from src.utils.reproducibility import config_hash

LOGGER = logging.getLogger("defense_leakage")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
FRAME_INDEX_RE = re.compile(r"(\d+)$")


@dataclass(frozen=True)
class VideoRecord:
    dataset_name: str
    video_id: str
    source_group_id: str
    label: int
    label_name: str
    manipulation: str
    video_path: Path
    face_dir: Path | None
    frame_dir: Path | None


class UnionFind:
    def __init__(self, values: list[str]) -> None:
        self.parent = {value: value for value in values}

    def find(self, value: str) -> str:
        parent = self.parent[value]
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union(self, left: str, right: str) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "sample_id",
        "dataset_name",
        "split",
        "video_id",
        "source_group_id",
        "label",
        "label_name",
        "manipulation",
        "video_path",
        "frame_index",
        "frame_path",
        "face_path",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _frame_index(path: Path) -> int:
    match = FRAME_INDEX_RE.search(path.stem)
    return int(match.group(1)) if match else -1


def _uniform_sample(paths: list[Path], count: int) -> list[Path]:
    if len(paths) <= count:
        return paths
    indices = np.linspace(0, len(paths) - 1, count, dtype=int)
    return [paths[index] for index in indices]


def _ffpp_roots(dataset_root: Path) -> dict[str, Path]:
    base = dataset_root / "FFpp"
    return {
        "base": base,
        "faces": base / "FFpp_Faces",
        "frames": base / "FFpp_Frames",
        "videos": base / "FFpp_official",
    }


def _ffpp_records(dataset_root: Path) -> tuple[list[VideoRecord], dict[str, Any]]:
    roots = _ffpp_roots(dataset_root)
    real_face_root = (
        roots["faces"] / "original_sequences" / "youtube" / "c23" / "videos"
    )
    fake_face_root = roots["faces"] / "manipulated_sequences"
    original_ids = sorted(path.name for path in real_face_root.iterdir() if path.is_dir())
    union_find = UnionFind(original_ids)

    fake_names: set[str] = set()
    for path in fake_face_root.glob("*/c23/videos/*"):
        if not path.is_dir():
            continue
        parts = path.name.split("_")
        if len(parts) >= 2 and parts[0] in union_find.parent and parts[1] in union_find.parent:
            union_find.union(parts[0], parts[1])
            fake_names.add(path.name)

    components: dict[str, list[str]] = defaultdict(list)
    for video_id in original_ids:
        components[union_find.find(video_id)].append(video_id)
    canonical_group = {
        video_id: min(members)
        for members in components.values()
        for video_id in members
    }

    records: list[VideoRecord] = []
    for video_id in original_ids:
        records.append(
            VideoRecord(
                dataset_name="FaceForensics++",
                video_id=f"real/{video_id}",
                source_group_id=canonical_group[video_id],
                label=0,
                label_name="real",
                manipulation="original",
                video_path=(
                    roots["videos"]
                    / "original_sequences"
                    / "youtube"
                    / "c23"
                    / "videos"
                    / f"{video_id}.mp4"
                ),
                face_dir=real_face_root / video_id,
                frame_dir=(
                    roots["frames"]
                    / "original_sequences"
                    / "youtube"
                    / "c23"
                    / "videos"
                    / video_id
                ),
            )
        )

    for method_dir in sorted(fake_face_root.iterdir()):
        videos_dir = method_dir / "c23" / "videos"
        if not videos_dir.is_dir():
            continue
        for face_dir in sorted(path for path in videos_dir.iterdir() if path.is_dir()):
            first_source = face_dir.name.split("_")[0]
            records.append(
                VideoRecord(
                    dataset_name="FaceForensics++",
                    video_id=f"{method_dir.name}/{face_dir.name}",
                    source_group_id=canonical_group[first_source],
                    label=1,
                    label_name="fake",
                    manipulation=method_dir.name,
                    video_path=(
                        roots["videos"]
                        / "manipulated_sequences"
                        / method_dir.name
                        / "c23"
                        / "videos"
                        / f"{face_dir.name}.mp4"
                    ),
                    face_dir=face_dir,
                    frame_dir=(
                        roots["frames"]
                        / "manipulated_sequences"
                        / method_dir.name
                        / "c23"
                        / "videos"
                        / face_dir.name
                    ),
                )
            )

    audit = {
        "original_video_ids": len(original_ids),
        "manipulated_video_ids": len(fake_names),
        "source_components": len(components),
        "source_component_sizes": dict(
            sorted(Counter(len(value) for value in components.values()).items())
        ),
        "available_records": len(records),
    }
    return records, audit


def _assign_groups(
    records: list[VideoRecord],
    *,
    ratios: tuple[float, float, float],
    seed: int,
) -> dict[str, str]:
    groups = sorted({record.source_group_id for record in records})
    random.Random(seed).shuffle(groups)
    train_end = round(len(groups) * ratios[0])
    val_end = train_end + round(len(groups) * ratios[1])
    assignment = {}
    for index, group in enumerate(groups):
        if index < train_end:
            assignment[group] = "train"
        elif index < val_end:
            assignment[group] = "val"
        else:
            assignment[group] = "test"
    return assignment


def _balanced_ffpp_records(
    records: list[VideoRecord],
    assignment: dict[str, str],
    *,
    seed: int,
    minimum_frames: int,
    max_videos_per_class: int | None,
) -> dict[str, list[VideoRecord]]:
    result: dict[str, list[VideoRecord]] = {}
    for split in ("train", "val", "test"):
        split_records = [
            record
            for record in records
            if assignment[record.source_group_id] == split
            and record.face_dir is not None
            and sum(
                1
                for path in record.face_dir.iterdir()
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            )
            >= minimum_frames
        ]
        real = [record for record in split_records if record.label == 0]
        fake_by_method: dict[str, list[VideoRecord]] = defaultdict(list)
        for record in split_records:
            if record.label == 1:
                fake_by_method[record.manipulation].append(record)
        rng = random.Random(f"{seed}:{split}")
        for values in fake_by_method.values():
            rng.shuffle(values)

        target = min(len(real), sum(len(values) for values in fake_by_method.values()))
        rng.shuffle(real)
        real = real[:target]
        if max_videos_per_class is not None:
            target = min(target, max_videos_per_class)
            real = real[:target]

        methods = sorted(fake_by_method)
        fake: list[VideoRecord] = []
        positions = {method: 0 for method in methods}
        while len(fake) < target:
            progressed = False
            for method in methods:
                position = positions[method]
                if position < len(fake_by_method[method]):
                    fake.append(fake_by_method[method][position])
                    positions[method] += 1
                    progressed = True
                    if len(fake) == target:
                        break
            if not progressed:
                break
        if len(fake) != len(real):
            raise RuntimeError(
                f"Cannot balance {split}: real={len(real)}, fake={len(fake)}"
            )
        result[split] = sorted(real + fake, key=lambda item: item.video_id)
    return result


def _ffpp_rows(
    split_records: dict[str, list[VideoRecord]],
    *,
    frames_per_video: int,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    rows_by_split: dict[str, list[dict[str, Any]]] = {}
    missing_face_paths = 0
    failed_decodes = 0
    selected_images = 0
    missing_videos = 0
    videos_with_too_few_frames = 0

    for split, records in split_records.items():
        rows: list[dict[str, Any]] = []
        for record in records:
            if not record.video_path.is_file():
                missing_videos += 1
            face_files = sorted(
                (
                    path
                    for path in (record.face_dir or Path()).iterdir()
                    if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
                ),
                key=_frame_index,
            )
            if len(face_files) < frames_per_video:
                videos_with_too_few_frames += 1
            for face_path in _uniform_sample(face_files, frames_per_video):
                selected_images += 1
                if not face_path.is_file():
                    missing_face_paths += 1
                    continue
                if cv2.imread(str(face_path), cv2.IMREAD_COLOR) is None:
                    failed_decodes += 1
                    continue
                frame_index = _frame_index(face_path)
                frame_path = (
                    record.frame_dir / face_path.name
                    if record.frame_dir is not None
                    else face_path
                )
                if not frame_path.is_file():
                    frame_path = face_path
                rows.append(
                    {
                        "sample_id": (
                            f"ffpp:{record.video_id}:frame_{frame_index:06d}"
                        ),
                        "dataset_name": record.dataset_name,
                        "split": split,
                        "video_id": record.video_id,
                        "source_group_id": record.source_group_id,
                        "label": record.label,
                        "label_name": record.label_name,
                        "manipulation": record.manipulation,
                        "video_path": record.video_path.as_posix(),
                        "frame_index": frame_index,
                        "frame_path": frame_path.as_posix(),
                        "face_path": face_path.as_posix(),
                    }
                )
        rows_by_split[split] = rows

    return rows_by_split, {
        "selected_image_count": selected_images,
        "missing_face_path_count": missing_face_paths,
        "failed_decode_count": failed_decodes,
        "missing_video_count": missing_videos,
        "videos_with_fewer_than_requested_frames": videos_with_too_few_frames,
    }


def _load_retinaface(model_path: Path, threshold: float) -> Any:
    module_path = PROJECT_ROOT / "ref" / "GenD" / "src" / "retinaface.py"
    spec = importlib.util.spec_from_file_location("gend_retinaface", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load RetinaFace module: {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    available = set(module.onnxruntime.get_available_providers())
    preferred = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    providers = [provider for provider in preferred if provider in available]
    detector = module.RetinaFace(str(model_path), providers=providers)
    detector.prepare(
        ctx_id=0,
        nms_thresh=0.4,
        input_size=(640, 640),
        det_thresh=threshold,
    )
    return detector


def _align_face(
    image: np.ndarray,
    landmarks: np.ndarray,
    *,
    target_size: tuple[int, int],
    scale: float,
) -> np.ndarray:
    destination = np.array(
        [
            [0.34, 0.46],
            [0.66, 0.46],
            [0.50, 0.64],
            [0.37, 0.82],
            [0.63, 0.82],
        ],
        dtype=np.float32,
    )
    destination[:, 0] *= target_size[0]
    destination[:, 1] *= target_size[1]
    margin_rate = scale - 1
    x_margin = target_size[0] * margin_rate / 2
    y_margin = target_size[1] * margin_rate / 2
    destination[:, 0] = (
        (destination[:, 0] + x_margin)
        * target_size[0]
        / (target_size[0] + 2 * x_margin)
    )
    destination[:, 1] = (
        (destination[:, 1] + y_margin)
        * target_size[1]
        / (target_size[1] + 2 * y_margin)
    )
    transform = cv2.estimateAffinePartial2D(
        landmarks.astype(np.float32),
        destination,
        method=cv2.LMEDS,
    )[0]
    if transform is None:
        raise RuntimeError("Could not estimate face alignment transform.")
    return cv2.warpAffine(image, transform, target_size, flags=cv2.INTER_LINEAR)


def _celebdf_entries(
    dataset_root: Path,
    *,
    seed: int,
    balance_classes: bool,
    max_videos: int | None,
) -> list[tuple[int, Path]]:
    base = dataset_root / "celeb-df-v2"
    entries: list[tuple[int, Path]] = []
    for line in (base / "List_of_testing_videos.txt").read_text(
        encoding="utf-8"
    ).splitlines():
        official_label_text, relative_path_text = line.strip().split(maxsplit=1)
        relative_path = Path(relative_path_text)
        official_label = int(official_label_text)
        label = 0 if official_label == 1 else 1
        expected_label = 1 if relative_path.parts[0] == "Celeb-synthesis" else 0
        if label != expected_label:
            raise RuntimeError(
                "Celeb-DF label/path mismatch: "
                f"label={official_label}, path={relative_path}"
            )
        entries.append((label, base / relative_path))
    if balance_classes:
        by_label: dict[int, list[tuple[int, Path]]] = defaultdict(list)
        for entry in entries:
            by_label[entry[0]].append(entry)
        target = min(len(values) for values in by_label.values())
        rng = random.Random(seed)
        balanced = []
        for label in sorted(by_label):
            values = list(by_label[label])
            rng.shuffle(values)
            balanced.extend(values[:target])
        entries = sorted(balanced, key=lambda item: item[1].as_posix())
    if max_videos is not None:
        by_label = defaultdict(list)
        for entry in entries:
            by_label[entry[0]].append(entry)
        selected = []
        labels = sorted(by_label)
        positions = {label: 0 for label in labels}
        while len(selected) < min(max_videos, len(entries)):
            progressed = False
            for label in labels:
                position = positions[label]
                if position < len(by_label[label]):
                    selected.append(by_label[label][position])
                    positions[label] += 1
                    progressed = True
                    if len(selected) == max_videos:
                        break
            if not progressed:
                break
        entries = selected
    return entries


def _celebdf_rows(
    dataset_root: Path,
    *,
    frames_per_video: int,
    model_path: Path,
    detection_threshold: float,
    enlargement_ratio: float,
    output_root: Path,
    seed: int,
    balance_classes: bool,
    max_videos: int | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    entries = _celebdf_entries(
        dataset_root,
        seed=seed,
        balance_classes=balance_classes,
        max_videos=max_videos,
    )
    detector = _load_retinaface(model_path, detection_threshold)
    rows: list[dict[str, Any]] = []
    failed_video_decodes = 0
    failed_face_detections = 0
    failed_writes = 0

    for position, (label, video_path) in enumerate(entries, start=1):
        LOGGER.info(
            "Celeb-DF face extraction %s/%s: %s",
            position,
            len(entries),
            video_path.name,
        )
        capture = cv2.VideoCapture(str(video_path))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not capture.isOpened() or frame_count <= 0:
            failed_video_decodes += 1
            capture.release()
            continue
        preferred_indices = np.linspace(
            0,
            max(frame_count - 1, 0),
            frames_per_video,
            dtype=int,
        )
        fallback_indices = np.linspace(
            0,
            max(frame_count - 1, 0),
            frames_per_video * 4,
            dtype=int,
        )
        candidates = list(dict.fromkeys(
            [int(value) for value in preferred_indices]
            + [int(value) for value in fallback_indices]
        ))
        saved_for_video = 0
        for frame_index in candidates:
            if saved_for_video >= frames_per_video:
                break
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = capture.read()
            if not ok or frame is None:
                failed_video_decodes += 1
                continue
            boxes, landmarks = detector.detect(frame)
            if len(boxes) == 0:
                failed_face_detections += 1
                continue
            areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            selected = int(np.argmax(areas))
            aligned = _align_face(
                frame,
                landmarks[selected],
                target_size=(256, 256),
                scale=enlargement_ratio,
            )
            relative_video = video_path.relative_to(dataset_root / "celeb-df-v2")
            face_path = (
                output_root
                / relative_video.parent
                / relative_video.stem
                / f"frame_{frame_index:06d}.jpg"
            )
            face_path.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(face_path), aligned):
                failed_writes += 1
                continue
            label_name = "fake" if label == 1 else "real"
            video_id = relative_video.with_suffix("").as_posix()
            rows.append(
                {
                    "sample_id": f"celebdf:{video_id}:frame_{frame_index:06d}",
                    "dataset_name": "Celeb-DF-v2",
                    "split": "cross_dataset_test",
                    "video_id": video_id,
                    "source_group_id": video_id,
                    "label": label,
                    "label_name": label_name,
                    "manipulation": relative_video.parent.name,
                    "video_path": video_path.as_posix(),
                    "frame_index": frame_index,
                    "frame_path": "",
                    "face_path": face_path.resolve().as_posix(),
                }
            )
            saved_for_video += 1
        capture.release()

    return rows, {
        "official_test_video_count": len(entries),
        "selected_face_count": len(rows),
        "failed_video_decode_count": failed_video_decodes,
        "failed_face_detection_count": failed_face_detections,
        "failed_write_count": failed_writes,
    }


def _split_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    labels = Counter(row["label_name"] for row in rows)
    videos = {row["video_id"] for row in rows}
    missing_faces = sum(not Path(row["face_path"]).is_file() for row in rows)
    return {
        "sample_count": len(rows),
        "video_count": len(videos),
        "class_sample_count": dict(sorted(labels.items())),
        "missing_face_path_count": missing_faces,
        "missing_face_path_ratio": missing_faces / len(rows) if rows else 0.0,
    }


def _partition_cross_rows(
    rows: list[dict[str, Any]],
    *,
    monitor_ood_ratio: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    video_label = {
        row["video_id"]: int(row["label"])
        for row in rows
    }
    by_label: dict[int, list[str]] = defaultdict(list)
    for video_id, label in video_label.items():
        by_label[label].append(video_id)
    rng = random.Random(f"{seed}:cross-monitor-ood")
    ood_videos: set[str] = set()
    for label in sorted(by_label):
        videos = sorted(by_label[label])
        rng.shuffle(videos)
        count = round(len(videos) * monitor_ood_ratio)
        ood_videos.update(videos[:count])
    monitor_ood = [
        {**row, "split": "cross_dataset_monitor_ood"}
        for row in rows
        if row["video_id"] in ood_videos
    ]
    final_test = [
        {**row, "split": "cross_dataset_test"}
        for row in rows
        if row["video_id"] not in ood_videos
    ]
    return monitor_ood, final_test


def prepare_data(
    config: LoadedConfig,
    args: Any,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    data = config.data
    dataset_root = Path(data["dataset_root"]).resolve()
    frames_per_video = int(data["frame_sampling"][f"{args.mode}_frames_per_video"])
    output_dir = resolve_project_path(data["splits_output_dir"])
    metadata_dir = resolve_project_path(data["metadata_output_dir"])
    seed = int(data["random_seed"])

    records, ffpp_discovery = _ffpp_records(dataset_root)
    assignment = _assign_groups(
        records,
        ratios=(
            float(data["train_ratio"]),
            float(data["val_ratio"]),
            float(data["test_ratio"]),
        ),
        seed=seed,
    )
    split_records = _balanced_ffpp_records(
        records,
        assignment,
        seed=seed,
        minimum_frames=frames_per_video,
        max_videos_per_class=args.max_ffpp_videos_per_class,
    )
    rows_by_split, ffpp_processing = _ffpp_rows(
        split_records,
        frames_per_video=frames_per_video,
    )

    face_config = data["face_crop"]
    model_path = resolve_project_path(face_config["retinaface_model_path"])
    if not model_path.is_file():
        raise FileNotFoundError(
            f"RetinaFace model is required for Celeb-DF extraction: {model_path}"
        )
    all_cross_rows, cross_processing = _celebdf_rows(
        dataset_root,
        frames_per_video=frames_per_video,
        model_path=model_path,
        detection_threshold=float(face_config["detection_threshold"]),
        enlargement_ratio=float(face_config["enlargement_ratio"]),
        output_root=resolve_project_path(face_config["generated_output_dir"]),
        seed=seed,
        balance_classes=bool(data["datasets"]["cross_dataset"]["balance_classes"]),
        max_videos=args.max_cross_videos,
    )
    monitor_ood_rows, cross_rows = _partition_cross_rows(
        all_cross_rows,
        monitor_ood_ratio=float(
            data["datasets"]["cross_dataset"]["monitor_ood_ratio"]
        ),
        seed=seed,
    )

    for split, rows in rows_by_split.items():
        _write_csv(output_dir / f"{split}.csv", rows)
    _write_csv(output_dir / "cross_dataset_test.csv", cross_rows)
    _write_csv(output_dir / "cross_dataset_monitor_ood.csv", monitor_ood_rows)

    split_groups = {
        split: {record.source_group_id for record in split_records[split]}
        for split in ("train", "val", "test")
    }
    overlap = {
        "train_val": len(split_groups["train"] & split_groups["val"]),
        "train_test": len(split_groups["train"] & split_groups["test"]),
        "val_test": len(split_groups["val"] & split_groups["test"]),
    }
    summaries = {
        split: _split_summary(rows)
        for split, rows in {
            **rows_by_split,
            "cross_dataset_test": cross_rows,
            "cross_dataset_monitor_ood": monitor_ood_rows,
        }.items()
    }
    all_rows = (
        [row for rows in rows_by_split.values() for row in rows]
        + cross_rows
        + monitor_ood_rows
    )
    failed_decode_count = (
        ffpp_processing["failed_decode_count"]
        + cross_processing["failed_video_decode_count"]
    )
    audit = {
        "dataset_root": dataset_root.as_posix(),
        "dataset_root_exists": dataset_root.is_dir(),
        "available_datasets": ["FaceForensics++", "Celeb-DF-v2"],
        "ffpp_exists": (dataset_root / "FFpp").is_dir(),
        "celebdf_v2_exists": (dataset_root / "celeb-df-v2").is_dir(),
        "mode": args.mode,
        "frames_per_video": frames_per_video,
        "number_of_videos": len({row["video_path"] for row in all_rows}),
        "number_of_frames": len(all_rows),
        "number_of_face_crops": len(all_rows),
        "video_formats": sorted(VIDEO_EXTENSIONS),
        "image_formats": sorted(IMAGE_EXTENSIONS),
        "has_existing_frames": True,
        "has_existing_face_crops": True,
        "failed_decode_count": failed_decode_count,
        "failed_decode_ratio": failed_decode_count / len(all_rows) if all_rows else 0.0,
        "missing_files": sum(
            summary["missing_face_path_count"] for summary in summaries.values()
        ),
        "source_group_overlap": overlap,
        "ffpp_discovery": ffpp_discovery,
        "ffpp_processing": ffpp_processing,
        "celebdf_processing": cross_processing,
        "splits": summaries,
        "config_hash": config_hash(config),
        "random_seed": seed,
    }
    preprocessing_report = {
        "face_crop_source": {
            "FaceForensics++": "existing FFpp_Faces crops",
            "Celeb-DF-v2": "GenD RetinaFace + 5-point alignment",
        },
        "retinaface_model_path": model_path.as_posix(),
        "detection_threshold": face_config["detection_threshold"],
        "enlargement_ratio": face_config["enlargement_ratio"],
        "target_size": face_config["target_size"],
        "frame_sampling": {
            "mode": "uniform",
            "frames_per_video": frames_per_video,
        },
        "config_hash": config_hash(config),
        "run_metadata": metadata,
    }
    _write_json(metadata_dir / "dataset_audit.json", audit)
    _write_json(metadata_dir / "preprocessing_report.json", preprocessing_report)

    if any(overlap.values()):
        raise RuntimeError(f"Source-group overlap detected: {overlap}")
    return {
        "dataset_audit": str(metadata_dir / "dataset_audit.json"),
        "preprocessing_report": str(metadata_dir / "preprocessing_report.json"),
        "split_sample_counts": {
            split: summary["sample_count"] for split, summary in summaries.items()
        },
        "source_group_overlap": overlap,
    }
