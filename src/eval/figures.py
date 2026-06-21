"""Generate publication-ready figures and result tables from saved outputs."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.patches import FancyBboxPatch
from PIL import Image

from src.utils.config import LoadedConfig
from src.utils.paths import resolve_project_path

LOGGER = logging.getLogger("defense_leakage")
COLORS = {
    "blue": "#2878B5",
    "red": "#D64F4F",
    "green": "#3A923A",
    "gold": "#D9A21B",
    "gray": "#6B7280",
    "teal": "#168C8C",
    "purple": "#7851A9",
}


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _system_overview(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(14, 4.2))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 4)
    ax.axis("off")
    boxes = [
        (0.3, 1.35, 2.0, 1.2, "Face crop\nx", COLORS["gray"]),
        (2.8, 1.35, 2.2, 1.2, "Frozen GenD\nlogits + embedding", COLORS["blue"]),
        (5.5, 1.35, 2.1, 1.2, "V_MVP\nK=5 features", COLORS["teal"]),
        (8.1, 1.35, 2.1, 1.2, "M3 monitor\nS(x)", COLORS["purple"]),
        (10.7, 2.25, 2.7, 1.05, "Trust-Paralysis\nPGD / EOT", COLORS["red"]),
        (10.7, 0.45, 2.7, 1.05, "Randomized defense\nS_dyn = mean S(Tk(x))", COLORS["green"]),
    ]
    for x, y, width, height, label, color in boxes:
        patch = FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.03,rounding_size=0.08",
            linewidth=1.5,
            edgecolor=color,
            facecolor="white",
        )
        ax.add_patch(patch)
        ax.text(
            x + width / 2,
            y + height / 2,
            label,
            ha="center",
            va="center",
            fontsize=11,
            color="#111827",
        )
    arrows = [
        ((2.3, 1.95), (2.8, 1.95)),
        ((5.0, 1.95), (5.5, 1.95)),
        ((7.6, 1.95), (8.1, 1.95)),
        ((10.2, 2.15), (10.7, 2.65)),
        ((10.2, 1.75), (10.7, 1.0)),
    ]
    for start, end in arrows:
        ax.annotate(
            "",
            xy=end,
            xytext=start,
            arrowprops={"arrowstyle": "->", "lw": 1.7, "color": "#374151"},
        )
    ax.text(
        7,
        3.75,
        "Defense Leakage Experiment Pipeline",
        ha="center",
        va="center",
        fontsize=16,
        fontweight="bold",
    )
    _save(fig, path)


def _embedding_umap(path: Path, seed: int, maximum: int) -> None:
    import umap

    payload = torch.load(
        resolve_project_path("outputs/detector_outputs/test_embeddings.pt"),
        map_location="cpu",
        weights_only=False,
    )
    embeddings = payload["embedding"].numpy()
    labels = payload["label"].numpy()
    rng = np.random.default_rng(seed)
    selected = []
    per_class = maximum // 2
    for label in [0, 1]:
        indices = np.flatnonzero(labels == label)
        selected.extend(
            rng.choice(
                indices,
                size=min(per_class, len(indices)),
                replace=False,
            ).tolist()
        )
    selected = np.array(selected)
    reducer = umap.UMAP(
        n_neighbors=15,
        min_dist=0.1,
        n_components=2,
        metric="cosine",
        random_state=seed,
        n_jobs=1,
    )
    coordinates = reducer.fit_transform(embeddings[selected])
    fig, ax = plt.subplots(figsize=(7.2, 6))
    for label, name, color in [
        (0, "Real", COLORS["blue"]),
        (1, "Fake", COLORS["red"]),
    ]:
        mask = labels[selected] == label
        ax.scatter(
            coordinates[mask, 0],
            coordinates[mask, 1],
            s=9,
            alpha=0.55,
            c=color,
            label=name,
            linewidths=0,
        )
    ax.set_title(f"GenD Test Embeddings (UMAP, n={len(selected):,})")
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.legend(frameon=False)
    ax.grid(alpha=0.15)
    _save(fig, path)


def _monitor_comparison(path: Path, metrics_root: Path) -> None:
    frame = pd.read_csv(metrics_root / "monitor_comparison_table.csv")
    frame = frame.sort_values("monitor_auc")
    colors = [
        COLORS["gray"],
        COLORS["gold"],
        COLORS["teal"],
        COLORS["purple"],
        COLORS["green"],
    ]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    bars = ax.barh(frame["setting"], frame["monitor_auc"], color=colors)
    ax.set_xlim(0.6, 1.0)
    ax.set_xlabel("Monitor AUC")
    ax.set_title("Reliability Monitor Comparison")
    ax.grid(axis="x", alpha=0.2)
    for bar, value in zip(bars, frame["monitor_auc"]):
        ax.text(
            value + 0.004,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.3f}",
            va="center",
            fontsize=9,
        )
    _save(fig, path)


def _attack_examples(path: Path) -> None:
    frame = pd.read_csv(
        resolve_project_path("outputs/attacks/static/per_sample_results.csv")
    )
    frame = frame[frame["alarm_after"] == 1].copy()
    frame["score_shift"] = (
        frame["monitor_score_after"] - frame["monitor_score_before"]
    )
    frame["video_key"] = frame["sample_id"].str.rsplit(":", n=1).str[0]
    selected = frame.sort_values(
        ["ssim", "score_shift"],
        ascending=[False, False],
    ).drop_duplicates("video_key").head(3)
    fig, axes = plt.subplots(len(selected), 3, figsize=(10.5, 9))
    for row_index, row in enumerate(selected.itertuples(index=False)):
        original = np.asarray(Image.open(row.original_path).convert("RGB"))
        adversarial = np.asarray(Image.open(row.adversarial_path).convert("RGB"))
        if original.shape != adversarial.shape:
            original = np.asarray(
                Image.open(row.original_path)
                .convert("RGB")
                .resize(
                    (adversarial.shape[1], adversarial.shape[0]),
                    Image.Resampling.BICUBIC,
                )
            )
        perturbation = np.abs(
            adversarial.astype(np.float32) - original.astype(np.float32)
        ).mean(axis=2)
        axes[row_index, 0].imshow(original)
        axes[row_index, 1].imshow(adversarial)
        heat = axes[row_index, 2].imshow(
            perturbation,
            cmap="magma",
            vmin=0,
            vmax=max(perturbation.max(), 1),
        )
        axes[row_index, 0].set_ylabel(
            f"{row.sample_id}\nS: {row.monitor_score_before:.4f}"
            f" -> {row.monitor_score_after:.4f}\n"
            f"p_fake: {row.p_fake_before:.3f} -> {row.p_fake_after:.3f}",
            fontsize=8,
        )
        fig.colorbar(heat, ax=axes[row_index, 2], fraction=0.046, pad=0.04)
    for column, title in enumerate(
        ["Original", "Adversarial", "Absolute perturbation"]
    ):
        axes[0, column].set_title(title)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Trust-Paralysis Attack Examples", fontsize=15)
    fig.tight_layout()
    _save(fig, path)


def _defense_far(path: Path, metrics_root: Path) -> None:
    frame = pd.read_csv(metrics_root / "ablation_table.csv")
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(frame))
    width = 0.36
    ax.bar(
        x - width / 2,
        frame["clean_car"],
        width,
        label="Clean CAR",
        color=COLORS["blue"],
    )
    ax.bar(
        x + width / 2,
        frame["attack_far"],
        width,
        label="Attack FAR",
        color=COLORS["red"],
    )
    ax.set_xticks(x, frame["setting"], rotation=20, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Rate")
    ax.set_title("Dynamic Defense Ablation")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    _save(fig, path)


def _static_eot_comparison(path: Path, metrics_root: Path) -> None:
    static = _json(metrics_root / "static_attack_metrics.json")
    defense = _json(metrics_root / "dynamic_defense_metrics.json")
    eot = _json(metrics_root / "eot_attack_metrics.json")
    labels = ["Static PGD", "EOT-PGD"]
    attack_far = [
        static["metrics"]["attack_far"],
        eot["metrics"]["eot_attack_far"],
    ]
    defense_far = [
        defense["settings"]["full"]["attack_far"],
        eot["metrics"]["defense_far_under_eot"],
    ]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    x = np.arange(2)
    width = 0.34
    ax.bar(
        x - width / 2,
        attack_far,
        width,
        label="Before defense",
        color=COLORS["red"],
    )
    ax.bar(
        x + width / 2,
        defense_far,
        width,
        label="Full defense",
        color=COLORS["green"],
    )
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1)
    ax.set_ylabel("False alarm rate")
    ax.set_title("Static and Adaptive Attack Comparison")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    _save(fig, path)


def _quality_comparison(path: Path, metrics_root: Path) -> None:
    frame = pd.read_csv(metrics_root / "quality_filtered_table.csv")
    frame = frame[frame["attack_metric_applicable"] == True].copy()  # noqa: E712
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(frame))
    width = 0.34
    ax.bar(
        x - width / 2,
        frame["attack_far_all"],
        width,
        label="All",
        color=COLORS["gray"],
    )
    ax.bar(
        x + width / 2,
        frame["attack_far_filtered"],
        width,
        label="Quality filtered",
        color=COLORS["gold"],
    )
    ax.set_xticks(x, frame["setting"], rotation=15)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Attack FAR")
    ax.set_title("Quality-Filtered Attack Results")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    for index, ratio in enumerate(frame["removed_ratio"]):
        ax.text(
            index,
            max(
                frame.iloc[index]["attack_far_all"],
                frame.iloc[index]["attack_far_filtered"],
            )
            + 0.035,
            f"removed {ratio:.1%}",
            ha="center",
            fontsize=8,
        )
    _save(fig, path)


def _score_distribution(path: Path) -> None:
    static = pd.read_csv(
        resolve_project_path("outputs/attacks/static/per_sample_results.csv")
    )
    eot = pd.read_csv(
        resolve_project_path("outputs/attacks/eot/per_sample_results.csv")
    )
    fig, ax = plt.subplots(figsize=(8.5, 5))
    bins = np.linspace(0, 1, 31)
    ax.hist(
        static["monitor_score_before"],
        bins=bins,
        alpha=0.55,
        label="Clean originals",
        color=COLORS["blue"],
        density=True,
    )
    ax.hist(
        static["monitor_score_after"],
        bins=bins,
        alpha=0.5,
        label="Static PGD",
        color=COLORS["red"],
        density=True,
    )
    ax.hist(
        eot["eot_attack_score"],
        bins=bins,
        alpha=0.5,
        label="EOT-PGD",
        color=COLORS["purple"],
        density=True,
    )
    ax.set_xlabel("Monitor suspiciousness S(x)")
    ax.set_ylabel("Density")
    ax.set_title("Monitor Score Distribution on Attempted Samples")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    _save(fig, path)


def _format_rate(value: Any) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "N/A"
    return f"{float(value):.2%}"


def _result_tables(metrics_root: Path, output: Path) -> None:
    detector = _json(metrics_root / "detector_metrics.json")
    monitor = _json(metrics_root / "monitor_metrics.json")
    static = _json(metrics_root / "static_attack_metrics.json")
    defense = _json(metrics_root / "dynamic_defense_metrics.json")
    eot = _json(metrics_root / "eot_attack_metrics.json")
    quality = pd.read_csv(metrics_root / "quality_filtered_table.csv")
    comparison = pd.read_csv(metrics_root / "monitor_comparison_table.csv")

    lines = [
        "# Result Tables",
        "",
        "Generated automatically from saved metrics.",
        "",
        "## Detector Summary",
        "",
        "| Split | Samples | AUC | Accuracy |",
        "|---|---:|---:|---:|",
    ]
    for split in ["train", "val", "test"]:
        value = detector["metrics"][split]
        lines.append(
            f"| {split} | {value['sample_count']:,} | "
            f"{value['auc']:.4f} | {value['accuracy']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Table A: Monitor Comparison",
            "",
            "| Monitor | Samples | Monitor AUC |",
            "|---|---:|---:|",
        ]
    )
    for row in comparison.itertuples(index=False):
        lines.append(
            f"| {row.setting} | {row.sample_count:,} | {row.monitor_auc:.4f} |"
        )
    lines.extend(
        [
            "",
            "Validation clean-real CAR at the M3 threshold: "
            f"{monitor['metrics']['calibration']['clean_real_car']:.2%}.",
            "",
            "## Table B: Main Attack and Defense Results",
            "",
            "| Setting | Clean FAR | Attack FAR | Defense FAR | "
            "Real Preservation | Runtime x |",
            "|---|---:|---:|---:|---:|---:|",
            f"| Static attack A1 | {static['metrics']['clean_car']:.2%} | "
            f"{static['metrics']['attack_far']:.2%} | N/A | "
            f"{static['metrics']['real_preservation_rate']:.2%} | 1.00 |",
            f"| Dynamic defense vs A1 | "
            f"{defense['settings']['full']['clean_car']:.2%} | "
            f"{defense['settings']['no_defense']['attack_far']:.2%} | "
            f"{defense['settings']['full']['attack_far']:.2%} | "
            f"{defense['settings']['full']['attack_real_preservation_rate']:.2%} | "
            f"{defense['settings']['full']['runtime_multiplier']:.2f} |",
            f"| Adaptive EOT A2 | 0.00% | "
            f"{eot['metrics']['eot_attack_far']:.2%} | "
            f"{eot['metrics']['defense_far_under_eot']:.2%} | "
            f"{eot['metrics']['real_preservation_rate_under_eot']:.2%} | "
            f"{eot['metrics']['attack_runtime_multiplier_vs_static']:.2f} |",
            "",
            "## Table C: Quality-Filtered Results",
            "",
            "| Setting | CAR All | CAR Filtered | Attack-FAR All | "
            "Attack-FAR Filtered | Removed Ratio | Real Preservation |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in quality.itertuples(index=False):
        lines.append(
            f"| {row.setting} | {_format_rate(row.car_all)} | "
            f"{_format_rate(row.car_filtered)} | "
            f"{_format_rate(row.attack_far_all)} | "
            f"{_format_rate(row.attack_far_filtered)} | "
            f"{_format_rate(row.removed_ratio)} | "
            f"{_format_rate(row.real_preservation_filtered)} |"
        )
    lines.extend(
        [
            "",
            "## Sources",
            "",
            "- `outputs/metrics/detector_metrics.json`",
            "- `outputs/metrics/monitor_metrics.json`",
            "- `outputs/metrics/monitor_comparison_table.csv`",
            "- `outputs/metrics/static_attack_metrics.json`",
            "- `outputs/metrics/dynamic_defense_metrics.json`",
            "- `outputs/metrics/eot_attack_metrics.json`",
            "- `outputs/metrics/quality_filtered_table.csv`",
            "",
        ]
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")


def _verify_figures(paths: list[Path]) -> list[dict[str, Any]]:
    reports = []
    for path in paths:
        with Image.open(path) as image:
            array = np.asarray(image.convert("RGB"), dtype=np.float32)
        reports.append(
            {
                "path": str(path),
                "bytes": path.stat().st_size,
                "width": int(array.shape[1]),
                "height": int(array.shape[0]),
                "pixel_std": float(array.std()),
                "nonblank": bool(path.stat().st_size > 0 and array.std() > 1),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    return reports


def make_figures(
    config: LoadedConfig,
    args: Any,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    started = time.perf_counter()
    metrics_root = args.metrics_root.resolve()
    output_dir = args.output_dir.resolve()
    figure_paths = [
        output_dir / "figure_01_system_overview.png",
        output_dir / "figure_02_embedding_umap.png",
        output_dir / "figure_03_monitor_comparison.png",
        output_dir / "figure_04_attack_examples.png",
        output_dir / "figure_05_dynamic_defense_far.png",
        output_dir / "figure_06_static_vs_eot.png",
        output_dir / "figure_07_quality_filtered.png",
        output_dir / "figure_08_monitor_score_distribution.png",
    ]
    LOGGER.info("Generating system overview")
    _system_overview(figure_paths[0])
    LOGGER.info("Generating embedding UMAP")
    _embedding_umap(
        figure_paths[1],
        metadata["random_seed"],
        args.max_embedding_samples,
    )
    _monitor_comparison(figure_paths[2], metrics_root)
    _attack_examples(figure_paths[3])
    _defense_far(figure_paths[4], metrics_root)
    _static_eot_comparison(figure_paths[5], metrics_root)
    _quality_comparison(figure_paths[6], metrics_root)
    _score_distribution(figure_paths[7])
    _result_tables(metrics_root, args.tables_output.resolve())

    verification = _verify_figures(figure_paths)
    if not all(item["nonblank"] for item in verification):
        raise RuntimeError("At least one generated figure is blank.")
    manifest = {
        "script_name": "scripts/09_make_figures.py",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "random_seed": metadata["random_seed"],
        "sample_count": {
            "figures": len(figure_paths),
            "embedding": args.max_embedding_samples,
        },
        "thresholds": {},
        "metrics_root": str(metrics_root),
        "figures": verification,
        "result_tables": str(args.tables_output.resolve()),
        "runtime_seconds": time.perf_counter() - started,
    }
    manifest_path = args.manifest_output.resolve()
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return {
        "figure_count": len(figure_paths),
        "all_nonblank": True,
        "manifest": str(manifest_path),
        "result_tables": str(args.tables_output.resolve()),
    }
