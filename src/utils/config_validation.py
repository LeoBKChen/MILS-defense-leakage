"""Stage-specific validation for experiment configuration files."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .config import ConfigError, LoadedConfig
from .paths import resolve_project_path


STAGE_CONFIG_KIND = {
    "prepare_data": "dataset",
    "run_gend_detector": "detector",
    "extract_monitor_features": "monitor",
    "train_monitor": "monitor",
    "attack_static_monitor": "attack",
    "attack_eot": "attack",
    "eval_dynamic_defense": "defense",
    "quality_filtered_eval": "quality",
}


def _value(data: Mapping[str, Any], path: str) -> Any:
    current: Any = data
    for part in path.split("."):
        if not isinstance(current, Mapping) or part not in current:
            raise ConfigError(f"Missing required config field: {path}")
        current = current[part]
    return current


def _mapping(data: Mapping[str, Any], path: str) -> Mapping[str, Any]:
    value = _value(data, path)
    if not isinstance(value, Mapping):
        raise ConfigError(f"Config field {path} must be a mapping.")
    return value


def _sequence(data: Mapping[str, Any], path: str) -> Sequence[Any]:
    value = _value(data, path)
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ConfigError(f"Config field {path} must be a list.")
    if not value:
        raise ConfigError(f"Config field {path} must not be empty.")
    return value


def _number(
    data: Mapping[str, Any],
    path: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    strictly_positive: bool = False,
) -> float:
    value = _value(data, path)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"Config field {path} must be numeric.")
    numeric = float(value)
    if strictly_positive and numeric <= 0:
        raise ConfigError(f"Config field {path} must be greater than 0.")
    if minimum is not None and numeric < minimum:
        raise ConfigError(f"Config field {path} must be >= {minimum}.")
    if maximum is not None and numeric > maximum:
        raise ConfigError(f"Config field {path} must be <= {maximum}.")
    return numeric


def _integer(
    data: Mapping[str, Any],
    path: str,
    *,
    minimum: int = 0,
) -> int:
    value = _value(data, path)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"Config field {path} must be an integer.")
    if value < minimum:
        raise ConfigError(f"Config field {path} must be >= {minimum}.")
    return value


def _boolean(data: Mapping[str, Any], path: str) -> bool:
    value = _value(data, path)
    if not isinstance(value, bool):
        raise ConfigError(f"Config field {path} must be true or false.")
    return value


def _string(data: Mapping[str, Any], path: str) -> str:
    value = _value(data, path)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"Config field {path} must be a non-empty string.")
    return value


def _numeric_list(
    data: Mapping[str, Any],
    path: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    strictly_positive: bool = False,
) -> None:
    for index, value in enumerate(_sequence(data, path)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"Config field {path}[{index}] must be numeric.")
        if strictly_positive and value <= 0:
            raise ConfigError(
                f"Config field {path}[{index}] must be greater than 0."
            )
        if minimum is not None and value < minimum:
            raise ConfigError(
                f"Config field {path}[{index}] must be >= {minimum}."
            )
        if maximum is not None and value > maximum:
            raise ConfigError(
                f"Config field {path}[{index}] must be <= {maximum}."
            )


def _validate_dataset(data: Mapping[str, Any]) -> None:
    dataset_root = Path(_string(data, "dataset_root")).expanduser()
    if not dataset_root.is_absolute():
        dataset_root = resolve_project_path(dataset_root)
    if not dataset_root.is_dir():
        raise ConfigError(f"Dataset root does not exist: {dataset_root}")

    _string(data, "splits_output_dir")
    _mapping(data, "frame_sampling")
    _mapping(data, "face_crop")
    _mapping(data, "datasets.cross_dataset")
    _integer(data, "frame_sampling.pilot_frames_per_video", minimum=1)
    _integer(data, "frame_sampling.main_frames_per_video", minimum=1)
    _integer(data, "frame_sampling.sensitivity_frames_per_video", minimum=1)
    _integer(data, "random_seed", minimum=0)
    _string(data, "face_crop.retinaface_model_path")
    _number(data, "face_crop.detection_threshold", minimum=0, maximum=1)
    _number(data, "face_crop.enlargement_ratio", strictly_positive=True)
    target_size = _sequence(data, "face_crop.target_size")
    if len(target_size) != 2 or any(
        isinstance(value, bool) or not isinstance(value, int) or value <= 0
        for value in target_size
    ):
        raise ConfigError(
            "Config field face_crop.target_size must contain two positive integers."
        )
    _string(data, "face_crop.generated_output_dir")
    _boolean(data, "datasets.cross_dataset.use_official_test_list")
    _boolean(data, "datasets.cross_dataset.balance_classes")
    _number(
        data,
        "datasets.cross_dataset.monitor_ood_ratio",
        minimum=0,
        maximum=0.5,
    )
    ratios = [
        _number(data, "train_ratio", minimum=0, maximum=1),
        _number(data, "val_ratio", minimum=0, maximum=1),
        _number(data, "test_ratio", minimum=0, maximum=1),
    ]
    if abs(sum(ratios) - 1.0) > 1e-9:
        raise ConfigError("train_ratio + val_ratio + test_ratio must equal 1.0.")
    if _string(data, "split_level") != "video":
        raise ConfigError("Config field split_level must be 'video'.")


def _validate_detector(data: Mapping[str, Any]) -> None:
    if _string(data, "model_name") != "yermandy/GenD_CLIP_L_14":
        raise ConfigError(
            "Config field model_name must be yermandy/GenD_CLIP_L_14."
        )
    dimensions = _sequence(data, "input_size")
    if len(dimensions) != 2 or any(
        isinstance(value, bool) or not isinstance(value, int) or value <= 0
        for value in dimensions
    ):
        raise ConfigError("Config field input_size must contain two positive integers.")
    _mapping(data, "preprocessing")
    _mapping(data, "model_source")
    _mapping(data, "loader")
    _string(data, "model_source.repo")
    _string(data, "model_source.hf_model")
    _string(data, "loader.import_path")
    _string(data, "loader.function")
    code_path = resolve_project_path(_string(data, "loader.actual_code_path"))
    if not code_path.is_file():
        raise ConfigError(f"GenD loader code path does not exist: {code_path}")
    _string(data, "preprocessing.function")
    preprocess_path = resolve_project_path(
        _string(data, "preprocessing.actual_code_path")
    )
    if not preprocess_path.is_file():
        raise ConfigError(
            f"GenD preprocessing code path does not exist: {preprocess_path}"
        )
    _integer(data, "batch_size", minimum=1)
    _integer(data, "sample_selection.minimum_attempted_samples", minimum=1)
    _integer(data, "sample_selection.attempted_samples", minimum=1)
    if _string(data, "device") not in {"cuda", "cpu"}:
        raise ConfigError("Config field device must be 'cuda' or 'cpu'.")
    _number(data, "tau_f", minimum=0, maximum=1)
    _boolean(data, "save_embeddings")
    _boolean(data, "save_logits")


def _validate_monitor(data: Mapping[str, Any]) -> None:
    if _string(data, "feature_set") != "V_MVP":
        raise ConfigError("Config field feature_set must be V_MVP.")
    if _integer(data, "K_views", minimum=1) != 5:
        raise ConfigError("Config field K_views must be 5 for the MVP.")
    views = _sequence(data, "multi_view.views")
    if len(views) != 5:
        raise ConfigError("Config field multi_view.views must contain 5 views.")
    if not isinstance(views[0], Mapping) or views[0].get("name") != "identity":
        raise ConfigError("The first multi-view transform must be identity.")
    _integer(data, "multi_view.batch_size", minimum=1)
    models = list(_sequence(data, "monitor_models"))
    required_models = {"logistic_regression", "mlp"}
    if not required_models.issubset(models):
        raise ConfigError(
            "monitor_models must include logistic_regression and mlp."
        )
    feature_names = list(_sequence(data, "feature_names"))
    if len(feature_names) != 10 or len(set(feature_names)) != 10:
        raise ConfigError("feature_names must contain 10 unique V_MVP fields.")
    _integer(data, "mlp.hidden_dim", minimum=1)
    if _string(data, "mlp.activation").lower() != "relu":
        raise ConfigError("Config field mlp.activation must be relu.")
    _number(
        data,
        "threshold.target_clean_alarm_rate",
        minimum=0,
        maximum=1,
    )
    _number(data, "detector_threshold.tau_f", minimum=0, maximum=1)
    if _string(data, "primary_attack_target") != "M3_MLPFusion":
        raise ConfigError("primary_attack_target must be M3_MLPFusion.")
    _string(data, "inputs.detector_config")
    _string(data, "inputs.detector_outputs_dir")
    _number(data, "label_pool.low_margin_percentile", minimum=0, maximum=100)
    _number(
        data,
        "label_pool.corruption_instability_percentile",
        minimum=0,
        maximum=100,
    )
    _number(data, "label_pool.cross_ood_train_ratio", minimum=0, maximum=1)
    _integer(data, "training.batch_size", minimum=1)
    _integer(data, "training.epochs", minimum=1)
    _number(data, "training.learning_rate", strictly_positive=True)
    _number(data, "training.weight_decay", minimum=0)
    _integer(data, "training.early_stopping_patience", minimum=1)


def _validate_attack(data: Mapping[str, Any]) -> None:
    _string(data, "attack_type")
    epsilon = _number(data, "epsilon", strictly_positive=True, maximum=1)
    _integer(data, "steps", minimum=1)
    step_size = _number(data, "step_size", strictly_positive=True, maximum=1)
    if step_size > epsilon:
        raise ConfigError("Config field step_size must not exceed epsilon.")
    _boolean(data, "random_start")
    _number(data, "lambda_real_preserve", minimum=0)
    _number(data, "lambda_l2", minimum=0)
    if _string(data, "target_monitor") != "M3_MLPFusion":
        raise ConfigError("Config field target_monitor must be M3_MLPFusion.")
    if _integer(data, "eot_samples", minimum=1) != 3:
        raise ConfigError("Config field eot_samples must be 3 for the MVP.")
    _integer(data, "batch_size", minimum=1)
    _numeric_list(data, "sweep.epsilon", minimum=0, maximum=1)
    _numeric_list(data, "sweep.steps", minimum=1)
    _sequence(data, "eot.differentiable_transforms")
    _numeric_list(
        data,
        "eot.color_jitter_brightness",
        strictly_positive=True,
    )
    _integer(data, "eot.sampling_seed", minimum=0)
    _string(data, "inputs.detector_config")
    _string(data, "inputs.monitor_config")
    _string(data, "inputs.defense_config")
    _string(data, "inputs.monitor_checkpoint")
    if _boolean(data, "eot.include_jpeg_in_main_objective"):
        raise ConfigError("JPEG must be excluded from the MVP main EOT objective.")


def _validate_defense(data: Mapping[str, Any]) -> None:
    if _integer(data, "K_views", minimum=1) != 5:
        raise ConfigError("Config field K_views must be 5 for the MVP.")
    _numeric_list(data, "transforms.jpeg_quality", minimum=1, maximum=100)
    _numeric_list(
        data, "transforms.resize_scale", strictly_positive=True
    )
    _numeric_list(
        data,
        "transforms.crop_ratio",
        strictly_positive=True,
        maximum=1,
    )
    _numeric_list(data, "transforms.blur_sigma", minimum=0)
    _boolean(data, "sampling.sample_each_view_independently")
    _boolean(data, "sampling.random_seed_logged")
    if _string(data, "aggregation.method") != "mean_suspiciousness":
        raise ConfigError(
            "Config field aggregation.method must be mean_suspiciousness."
        )
    if _string(data, "aggregation.threshold") != "static_tau_s":
        raise ConfigError(
            "Config field aggregation.threshold must be static_tau_s."
        )
    _integer(data, "sampling.random_seed", minimum=0)
    _integer(data, "evaluation.batch_size", minimum=1)
    _integer(data, "evaluation.maximum_samples", minimum=1)
    expected = {
        "no_defense",
        "jpeg_only",
        "crop_only",
        "resize_only",
        "multi_view_only",
        "full",
    }
    settings = set(_sequence(data, "ablation.settings"))
    if settings != expected:
        raise ConfigError(
            "Config field ablation.settings must contain the six protocol settings."
        )
    _string(data, "inputs.detector_config")
    _string(data, "inputs.monitor_config")
    _string(data, "inputs.static_results_file")
    _string(data, "inputs.static_metrics_file")
    _string(data, "inputs.monitor_checkpoint")
    _string(data, "outputs.metrics_file")
    _string(data, "outputs.ablation_table_file")
    _string(data, "outputs.per_sample_file")


def _validate_quality(data: Mapping[str, Any]) -> None:
    required_nullable = [
        "min_face_width",
        "min_face_height",
        "min_face_area",
        "min_laplacian_variance",
        "min_brightness",
        "max_brightness",
        "min_face_detection_confidence",
    ]
    for path in required_nullable:
        value = _value(data, path)
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, (int, float))
        ):
            raise ConfigError(f"Config field {path} must be numeric or null.")
    if _string(data, "threshold_source") != "validation_clean_real":
        raise ConfigError(
            "Config field threshold_source must be validation_clean_real."
        )
    percentiles = [
        "percentiles.min_face_area",
        "percentiles.min_laplacian_variance",
        "percentiles.min_brightness",
        "percentiles.max_brightness",
        "percentiles.min_face_detection_confidence",
    ]
    for path in percentiles:
        _number(data, path, minimum=0, maximum=100)
    if _string(data, "filter_rule") != "any_condition":
        raise ConfigError("Config field filter_rule must be any_condition.")
    for path in [
        "inputs.validation_split",
        "inputs.detector_config",
        "inputs.monitor_config",
        "inputs.monitor_checkpoint",
        "inputs.static_results_file",
        "inputs.dynamic_results_file",
        "inputs.eot_results_file",
        "outputs.thresholds_file",
        "outputs.metrics_file",
        "outputs.table_file",
    ]:
        _string(data, path)
    _number(
        data,
        "threshold_sensitive_removed_ratio",
        minimum=0,
        maximum=1,
    )


VALIDATORS = {
    "dataset": _validate_dataset,
    "detector": _validate_detector,
    "monitor": _validate_monitor,
    "attack": _validate_attack,
    "defense": _validate_defense,
    "quality": _validate_quality,
}


def validate_stage_config(stage: str, config: LoadedConfig) -> str | None:
    """Validate the config associated with a pipeline stage."""

    kind = STAGE_CONFIG_KIND.get(stage)
    if kind is None:
        return None
    VALIDATORS[kind](config.data)
    return kind
