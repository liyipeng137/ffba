"""Configuration for the standalone depth workflows."""

from pathlib import Path

from ffba.config_io import lookup, read_config, validate_fields


DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "depth.yaml"
FIELD_TYPES = {"runtime.device": "str"}

for _key, _kind in {
    "mode": "str", "min_anchors": "int", "ratio_clip": "float",
    "clamp": "float", "min_depth_span": "float", "depth_min": "float", "depth_max": "float",
    "detector.min_obs": "int", "detector.outlier_rel": "float", "detector.sep_ratio": "float",
    "detector.min_observed": "int", "detector.k_sigma": "float", "detector.abs_floor": "float",
    "detector.max_frac": "float", "detector.per_round_cap": "int", "detector.max_rounds": "int",
    "fusion_admission.enabled": "bool", "fusion_admission.min_anchors": "int",
    "fusion_admission.min_shared_anchors": "int", "fusion_admission.min_track_views": "int",
    "fusion_admission.grid_size": "int", "fusion_admission.min_grid_coverage": "float",
    "fusion_admission.max_median_rel": "float", "fusion_admission.max_p90_rel": "float",
    "tsdf.voxel_length": "float", "tsdf.sdf_trunc": "float", "projection.sparsify_stride": "int",
    "lingbot.model": "str", "lingbot.use_fp16": "bool", "lingbot.enable_depth_mask": "bool",
}.items():
    FIELD_TYPES[f"depth_postprocess.{_key}"] = _kind

for _key, _kind in {
    "checkpoint": "str", "block_size": "int", "context": "int", "long_side": "int", "seed": "int",
    "quality.max_drop_ratio": "float", "quality.gross_rel_threshold": "float",
    "quality.gross_bad_ratio": "float", "quality.min_gross_coverage": "float",
    "quality.min_anchors": "int", "quality.grid_size": "int",
    "quality.min_grid_coverage": "float", "quality.max_median_rel": "float", "quality.max_p90_rel": "float",
    "quality.sample_long_side": "int", "quality.neighbors": "int", "quality.min_support_views": "int",
    "quality.min_valid_ratio": "float", "quality.min_evaluated_ratio": "float",
    "quality.rel_threshold": "float", "quality.pixel_threshold": "float",
    "quality.min_overlap_pixels": "int", "quality.max_inconsistent_ratio": "float",
    "repair.enabled": "bool", "tsdf.enabled": "bool", "tsdf.voxel_length": "float", "tsdf.sdf_trunc": "float",
    "tsdf.depth_min": "float", "tsdf.depth_max": "float", "tsdf.min_valid_pixels": "int",
}.items():
    FIELD_TYPES[f"global_depth.{_key}"] = _kind


def flatten(config):
    values = {path.replace(".", "_"): lookup(config, path) for path in FIELD_TYPES}
    values["device"] = values.pop("runtime_device")
    return values


def load_config(path=None):
    config = read_config(DEFAULT_CONFIG, path, FIELD_TYPES)
    validate_fields(config, FIELD_TYPES)
    values = flatten(config)
    if values["depth_postprocess_mode"] not in {"scalar", "affine", "inv_affine"}:
        raise ValueError("depth_postprocess.mode must be scalar, affine or inv_affine")
    for name in ("min_anchors", "detector_min_obs", "detector_min_observed",
                 "detector_max_rounds", "projection_sparsify_stride"):
        if values[f"depth_postprocess_{name}"] < 1:
            raise ValueError(f"depth_postprocess.{name} must be positive")
    for name in ("ratio_clip", "clamp"):
        if values[f"depth_postprocess_{name}"] < 1:
            raise ValueError(f"depth_postprocess.{name} must be at least 1")
    for name in ("depth_min", "depth_max", "tsdf_voxel_length", "tsdf_sdf_trunc",
                 "detector_outlier_rel", "detector_sep_ratio"):
        if values[f"depth_postprocess_{name}"] <= 0:
            raise ValueError(f"depth_postprocess.{name} must be positive")
    for name in ("min_depth_span", "detector_k_sigma", "detector_per_round_cap"):
        if values[f"depth_postprocess_{name}"] < 0:
            raise ValueError(f"depth_postprocess.{name} must be nonnegative")
    for name in ("detector_abs_floor", "detector_max_frac"):
        if not 0 <= values[f"depth_postprocess_{name}"] <= 1:
            raise ValueError(f"depth_postprocess.{name} must be between 0 and 1")
    if values["depth_postprocess_depth_max"] <= values["depth_postprocess_depth_min"]:
        raise ValueError("depth_postprocess.depth_max must exceed depth_min")
    if values["depth_postprocess_detector_min_obs"] < 2:
        raise ValueError("depth_postprocess.detector.min_obs must be at least 2")
    if values["depth_postprocess_detector_sep_ratio"] < 1:
        raise ValueError("depth_postprocess.detector.sep_ratio must be at least 1")
    for name in ("min_anchors", "min_shared_anchors", "grid_size"):
        if values[f"depth_postprocess_fusion_admission_{name}"] < 1:
            raise ValueError(f"depth_postprocess.fusion_admission.{name} must be positive")
    if values["depth_postprocess_fusion_admission_min_track_views"] < 2:
        raise ValueError("depth_postprocess.fusion_admission.min_track_views must be at least 2")
    if not 0 <= values["depth_postprocess_fusion_admission_min_grid_coverage"] <= 1:
        raise ValueError("depth_postprocess.fusion_admission.min_grid_coverage must be between 0 and 1")
    if not 0 <= values["depth_postprocess_fusion_admission_max_median_rel"] <= values["depth_postprocess_fusion_admission_max_p90_rel"]:
        raise ValueError("depth_postprocess.fusion_admission requires 0 <= max_median_rel <= max_p90_rel")
    if not values["global_depth_checkpoint"].strip():
        raise ValueError("global_depth.checkpoint must name an offline cached model or local checkpoint")
    if values["global_depth_block_size"] < 2:
        raise ValueError("global_depth.block_size must be at least 2")
    if not 0 <= values["global_depth_context"] < values["global_depth_block_size"]:
        raise ValueError("global_depth.context must be nonnegative and smaller than block_size")
    if values["global_depth_long_side"] < 14 or values["global_depth_long_side"] % 14:
        raise ValueError("global_depth.long_side must be a positive multiple of 14")
    if not 0 <= values["global_depth_seed"] < 2**32:
        raise ValueError("global_depth.seed must be between 0 and 2**32 - 1")
    for name in ("min_anchors", "grid_size", "sample_long_side", "neighbors",
                 "min_support_views", "min_overlap_pixels"):
        if values[f"global_depth_quality_{name}"] < 1:
            raise ValueError(f"global_depth.quality.{name} must be positive")
    if not 2 <= values["global_depth_quality_min_support_views"] <= values["global_depth_quality_neighbors"]:
        raise ValueError("global_depth.quality requires at least two independent support views and neighbors >= min_support_views")
    for name in ("max_drop_ratio", "gross_rel_threshold", "gross_bad_ratio", "min_gross_coverage",
                 "max_inconsistent_ratio"):
        if not 0 <= values[f"global_depth_quality_{name}"] <= 1:
            raise ValueError(f"global_depth.quality.{name} must be between 0 and 1")
    for name in ("min_grid_coverage", "min_valid_ratio", "min_evaluated_ratio"):
        if not 0 < values[f"global_depth_quality_{name}"] <= 1:
            raise ValueError(f"global_depth.quality.{name} must be in (0, 1]")
    if not 0 <= values["global_depth_quality_max_median_rel"] <= values["global_depth_quality_max_p90_rel"]:
        raise ValueError("global_depth.quality requires 0 <= max_median_rel <= max_p90_rel")
    for name in ("rel_threshold", "pixel_threshold"):
        if values[f"global_depth_quality_{name}"] <= 0:
            raise ValueError(f"global_depth.quality.{name} must be positive")
    if values["global_depth_quality_rel_threshold"] >= 1:
        raise ValueError("global_depth.quality.rel_threshold must be smaller than 1")
    for name in ("voxel_length", "sdf_trunc", "depth_max", "min_valid_pixels"):
        if values[f"global_depth_tsdf_{name}"] <= 0:
            raise ValueError(f"global_depth.tsdf.{name} must be positive")
    if not 0 <= values["global_depth_tsdf_depth_min"] < values["global_depth_tsdf_depth_max"]:
        raise ValueError("global_depth.tsdf requires 0 <= depth_min < depth_max")
    if values["global_depth_repair_enabled"] and not values["depth_postprocess_lingbot_model"].strip():
        raise ValueError("global_depth.repair.enabled requires depth_postprocess.lingbot.model")
    return config
