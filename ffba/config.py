"""One configuration source for the formal pipeline, without GPU imports."""

import argparse
import math
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"


class UniqueKeyLoader(yaml.SafeLoader):
    """Reject duplicate keys instead of silently accepting the last value."""


def _mapping(loader, node, deep=False):
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if not isinstance(key, str) or key in result:
            raise ValueError(f"Configuration keys must be unique strings: {key!r}")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping
)


def _read(path):
    data = yaml.load(Path(path).read_text(), Loader=UniqueKeyLoader)
    if not isinstance(data, dict):
        raise ValueError("Configuration must be a YAML mapping")
    return data


def _merge(base, override, prefix=""):
    for key, value in override.items():
        path = f"{prefix}.{key}" if prefix else key
        if key not in base:
            raise ValueError(f"Unknown configuration field: {path}")
        default = base[key]
        if isinstance(default, dict):
            if not isinstance(value, dict):
                raise ValueError(f"{path} must be a mapping")
            _merge(default, value, path)
        else:
            if value is None and path == "bae.final_huber_delta":
                base[key] = value
                continue
            expected_type = FIELD_TYPES.get(path, type(default).__name__)
            valid = type(value).__name__ == expected_type
            if expected_type == "float":
                valid = type(value) in (float, int)
            if not valid:
                raise ValueError(f"Invalid type for {path}: expected {expected_type}")
            base[key] = value
    return base


def _lookup(config, path):
    value = config
    for key in path.split("."):
        value = value[key]
    return value


def flatten(config):
    values = {name: _lookup(config, path) for path, name in FIELD_MAP.items()}
    values.update(FIXED)
    values["input_order"] = config["pipeline"]["input_order"]
    values["mode"] = config["pipeline"]["mode"]
    values["prior_provider"] = {"standard": "vggsfm", "lite": "loma"}[values["mode"]]
    values["work_image_workers"] = values["image_pyramid_workers"]
    # Temporal settings are disabled by input semantics, not by DINO ordering.
    if values["input_order"] == "unordered":
        values["sift_temporal_window"] = 0
    return values


def validate(config):
    leaves = {}

    def walk(value, prefix=""):
        if isinstance(value, dict):
            for name, item in value.items():
                walk(item, f"{prefix}.{name}" if prefix else name)
        else:
            leaves[prefix] = value

    walk(config)
    expected = set(FIELD_MAP) | {"pipeline.mode", "pipeline.input_order"}
    if set(leaves) != expected:
        raise ValueError(
            f"Configuration schema mismatch: unknown={sorted(set(leaves) - expected)}, missing={sorted(expected - set(leaves))}"
        )
    for path, value in leaves.items():
        kind = FIELD_TYPES[path]
        if path == "bae.final_huber_delta" and value is None:
            continue
        valid = type(value).__name__ == kind
        if kind == "float":
            valid = type(value) in (int, float)
        if not valid or (type(value) is float and not math.isfinite(value)):
            raise ValueError(f"Invalid value/type for {path}: expected finite {kind}")
    choices = {
        "input.format": {"pinhole", "dualfisheye"},
        "dualfisheye.input_type": {"images", "insv"},
        "dualfisheye.profile": {"panorama", "drone"},
        "dualfisheye.ground_camera": {"", "camera1", "camera2"},
        "dualfisheye.back_view": {"center", "left", "right", "up", "down"},
        "dualfisheye.sequence_order": {"temporal", "appearance"},
        "pipeline.mode": {"standard", "lite"},
        "pipeline.input_order": {"ordered", "unordered"},
        "prior.vggsfm.group_strategy": {"projected_overlap", "sift_pose_dino"},
        "prior.loma.feature_cache": {"cpu", "cuda"},
        "initialization.feedforward.model": {"pi3x", "vggt_omega", "solv3r"},
        "initialization.feedforward.intrinsics_method": {"moge", "lstsq"},
        "initialization.feedforward.splitting_type": {
            "interleave",
            "zigzag",
            "threshold",
            "original",
            "original_threshold",
        },
        "refinement.filter_reproj_error_type": {"angular", "pixel", "normalized"},
        "depth_postprocess.mode": {"scalar", "affine", "inv_affine"},
        "bae.fix_gauge": {"none", "two_cams", "three_points", "two_cams_full"},
        "bae.robust_loss": {"none", "huber"},
    }
    for path, allowed in choices.items():
        if _lookup(config, path) not in allowed:
            raise ValueError(f"{path} must be one of {sorted(allowed)}")
    values = flatten(config)
    positive = [
        "subsample",
        "stage1_downscale_n",
        "stage1_multiple",
        "prior_dino_long_side",
        "prior_dino_batch_size",
        "subset_size",
        "pair_k_pose",
        "sift_schedule_grid_size",
        "sift_schedule_min_inliers_per_cell",
        "neighbors_per_center",
        "vggsfm_group_batch_size",
        "vggsfm_max_center_gap",
        "projected_overlap_dino_candidates",
        "projected_overlap_samples",
        "projected_overlap_reproj_threshold",
        "vggsfm_query_points",
        "loma_dino_candidates",
        "loma_match_batch_size",
        "loma_extract_batch_size",
        "loma_geometry_workers",
        "num_refinement_iterations",
        "augmented_ba_max_filter_iterations",
        "augmented_ba_normalized_reproj_threshold",
        "bae_max_num_iterations",
        "bae_huber_delta",
        "image_pyramid_workers",
        "filter_reproj_error_threshold",
    ]
    for name in positive:
        if values[name] <= 0:
            raise ValueError(f"{name} must be positive")
    if values["solv3r_calls"] <= 0:
        raise ValueError("initialization.feedforward.solv3r.calls must be positive")
    if values["solv3r_long_side"] < 14 or values["solv3r_long_side"] % 14:
        raise ValueError("initialization.feedforward.solv3r.long_side must be a positive multiple of 14")
    if not values["solv3r_checkpoint"].strip():
        raise ValueError("initialization.feedforward.solv3r.checkpoint must name an offline cached model or local checkpoint")
    if values["feedforward_model"] == "vggt_omega" and values["stage1_multiple"] != 16:
        raise ValueError("initialization.feedforward.model=vggt_omega requires input.stage1_multiple=16")
    for name in [
        "stage2_scale_factor",
        "sift_temporal_window",
        "sift_schedule_min_pair_inliers",
        "loma_sufficient_neighbors",
        "loma_insufficient_neighbors",
        "loma_untried_neighbors",
        "loma_preprocess_workers",
        "select_track_min_support",
        "min_frame_observations",
    ]:
        if values[name] < 0:
            raise ValueError(f"{name} must be nonnegative")
    for name in [
        "alpha",
        "sift_schedule_min_grid_coverage",
        "projected_overlap_conf_quantile",
        "vggsfm_vis_threshold",
        "vggsfm_score_threshold",
    ]:
        if not 0 <= values[name] <= 1:
            raise ValueError(f"{name} must be between 0 and 1")
    if not 0 <= values["overlap"] < values["subset_size"]:
        raise ValueError("overlap must be nonnegative and smaller than subset_size")
    if not 0 < values["pair_pose_rotation_threshold"] <= 180:
        raise ValueError("pose_rotation_threshold must be in (0, 180]")
    if (
        values["final_bae_huber_delta"] is not None
        and values["final_bae_huber_delta"] <= 0
    ):
        raise ValueError("final_huber_delta must be positive or null")
    if values["mode"] == "lite" and values["bae_max_observations"] > 0:
        raise ValueError(
            "LoMa lite has no observation cap; set bae.max_observations to 0"
        )
    if values["person_enabled"] and not values["person_detector"].strip():
        raise ValueError("person.detector must name a YOLO detector")
    if values["sky_enabled"]:
        if not values["device"].startswith("cuda"):
            raise ValueError("sky.enabled requires a CUDA runtime.device")
        if not values["sky_model_dir"].strip():
            raise ValueError("sky.model_dir must name a local DA3 model directory")
        if values["sky_process_res"] <= 0:
            raise ValueError("sky.process_res must be positive")
        if not 0 <= values["sky_threshold"] <= 1:
            raise ValueError("sky.threshold must be between 0 and 1")
        if values["sky_erp_width"] < 16 or values["sky_erp_width"] % 2:
            raise ValueError("sky.erp_width must be even and at least 16")
    if not 0 <= values["dualfish_final_min_tri_angle"] <= 90:
        raise ValueError("dualfisheye.final_min_tri_angle must be between 0 and 90 degrees (0 disables)")
    if values["dualfish_max_point_distance_ratio"] < 0:
        raise ValueError("dualfisheye.max_point_distance_ratio must be nonnegative (0 disables)")
    if not 0 <= values["final_min_tri_angle"] <= 90:
        raise ValueError("refinement.final_min_tri_angle must be between 0 and 90 degrees (0 disables)")
    if values["max_point_distance_ratio"] < 0:
        raise ValueError("refinement.max_point_distance_ratio must be nonnegative (0 disables)")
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
    if values["depth_postprocess_enabled"]:
        if values["input_format"] != "pinhole":
            raise ValueError("depth_postprocess.enabled is supported for pinhole input only")
        if values["feedforward_model"] == "solv3r":
            raise ValueError("SOLV3R depth is diagnostic-only; depth_postprocess.enabled is not supported")
        if not values["depth_postprocess_lingbot_model"].strip():
            raise ValueError("depth_postprocess.lingbot.model must name a model or local directory")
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
    if values["input_format"] == "dualfisheye":
        if values["feedforward_model"] != "pi3x":
            raise ValueError("Dual-fisheye requires initialization.feedforward.model=pi3x")
        if values["dualfish_profile"] == "drone":
            if not values["dualfish_ground_camera"]:
                raise ValueError("dualfisheye.profile=drone requires explicit ground_camera: camera1 or camera2")
        elif values["dualfish_ground_camera"] or values["dualfish_initial_rig_path"]:
            raise ValueError("ground_camera and initial_rig_path require dualfisheye.profile=drone")
        if values["dualfish_sampling_fps"] < 0:
            raise ValueError("dualfisheye.sampling_fps must be nonnegative")
        maximum = values["dualfish_max_frame_pairs"]
        if values["dualfish_input_type"] == "insv" and (
            maximum < 3 and not (maximum == -1 and values["dualfish_sampling_fps"] > 0)
        ):
            raise ValueError(
                "dualfisheye.max_frame_pairs must be at least 3, "
                "or -1 with positive dualfisheye.sampling_fps"
            )
        if values["dualfish_input_type"] == "insv" and (
            values["subsample"] != 1 or values["num_images"] != -1
        ):
            raise ValueError(
                "INSV uses dualfisheye.max_frame_pairs / sampling_fps for uniform sampling or timestamp sampling; "
                "leave input.subsample=1 and input.num_images=-1"
            )
        if values["dualfish_input_type"] == "images":
            if values["dualfish_sampling_fps"]:
                raise ValueError("dualfisheye.sampling_fps requires dualfisheye.input_type=insv")
            if values["dualfish_insv_companion_path"]:
                raise ValueError("INSV companion requires dualfisheye.input_type=insv")
            if values["dualfish_insv_mapping_json"] and not values["dualfish_insv_calibration_path"]:
                raise ValueError("Image insv_mapping_json requires insv_calibration_path")
        elif values["dualfish_insv_calibration_path"]:
            raise ValueError("INSV input reads calibration from dataset; insv_calibration_path is for images")
        if values["bae_optimize_intrinsics"]:
            raise ValueError("Dual-fisheye requires bae.optimize_intrinsics=false: work K is fixed by rendering")
        if values["bae_fix_gauge"] != "two_cams" or values["bae_robust_loss"] != "huber":
            raise ValueError("Dual-fisheye currently requires bae.fix_gauge=two_cams and robust_loss=huber")
        if not values["device"].startswith("cuda"):
            raise ValueError("Dual-fisheye rig BAE currently requires a CUDA device")
        if values["mode"] != "lite" or values["input_order"] != "ordered":
            raise ValueError("Dual-fisheye currently requires pipeline.mode=lite and ordered synchronized captures")
        for key in ("low_size", "bridge_batches", "bridge_captures", "pose_neighbors",
                    "sift_center_budget", "sift_side_budget", "loma_center_budget", "loma_side_budget"):
            if values[f"dualfish_{key}"] <= 0:
                raise ValueError(f"dualfisheye.{key} must be positive")
        for key in ("source_max_side", "pinhole_size", "pinhole_max_size"):
            if values[f"dualfish_{key}"] < 0:
                raise ValueError(f"dualfisheye.{key} must be nonnegative (0 selects automatic/unlimited)")
        if not 0 < values["dualfish_pinhole_fov"] < 180:
            raise ValueError("dualfisheye.pinhole_fov must be in (0, 180)")
        if (values["dualfish_pinhole_max_size"] > 0
                and values["dualfish_pinhole_size"] > values["dualfish_pinhole_max_size"]):
            raise ValueError("dualfisheye.pinhole_size exceeds pinhole_max_size; raise the limit or set it to 0")
        if values["dualfish_low_size"] % 14:
            raise ValueError("dualfisheye.low_size must be a multiple of 14")
        if not 180 < values["dualfish_source_fov"] <= 220 or values["dualfish_radius_scale"] <= 0:
            raise ValueError("Dual-fisheye source_fov must be in (180, 220] and radius_scale positive")
        if values["dualfish_bridge_captures"] < 3 or values["overlap"] < 2:
            raise ValueError("Dual-fisheye requires bridge_captures>=3 and feedforward.overlap>=2")
    return config


def load_config(path=None, *, mode=None, input_order=None):
    config = _read(DEFAULT_CONFIG)
    if path is not None and Path(path).resolve() != DEFAULT_CONFIG.resolve():
        _merge(config, _read(path))
    if mode is not None:
        config["pipeline"]["mode"] = mode
    if input_order is not None:
        config["pipeline"]["input_order"] = input_order
    return validate(config)


@lru_cache(maxsize=1)
def default_values():
    return flatten(load_config())


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="SIFT + sparse VGGSfM / LoMa + BAE reconstruction"
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--prior_transforms_json")
    parser.add_argument("--input_order", choices=["ordered", "unordered"])
    parser.add_argument("--mode", choices=["standard", "lite"])
    cli = parser.parse_args(argv)
    try:
        config = load_config(cli.config, mode=cli.mode, input_order=cli.input_order)
        if config["input"]["format"] == "dualfisheye" and cli.prior_transforms_json:
            raise ValueError("Dual-fisheye prior_transforms_json is not supported")
        if config["depth_postprocess"]["enabled"] and cli.prior_transforms_json:
            raise ValueError("depth_postprocess requires feedforward depth; prior_transforms_json does not provide it")
    except (ValueError, OSError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    values = flatten(config)
    values.update(
        dataset=str(
            Path(cli.dataset).expanduser().absolute()
            if values["input_format"] == "dualfisheye" and values["dualfish_input_type"] == "insv"
            else Path(cli.dataset).expanduser().resolve()
        ),
        output_dir=str(Path(cli.output_dir).expanduser().resolve()),
        prior_transforms_json=(
            str(Path(cli.prior_transforms_json).expanduser().resolve())
            if cli.prior_transforms_json
            else None
        ),
        config_path=str(cli.config.resolve()),
        resolved_config=deepcopy(config),
    )
    return SimpleNamespace(**values)


def save_resolved_config(args, output_dir, *, group_resolution=None, projection_resolution=None):
    config = deepcopy(args.resolved_config)
    config["run"] = {
        "dataset": args.dataset,
        "output_dir": args.output_dir,
        "prior_transforms_json": args.prior_transforms_json,
        "initial_geometry_source": "prior_pose"
        if args.prior_transforms_json
        else "feedforward",
        "feedforward_model": None if args.prior_transforms_json else args.feedforward_model,
        "effective_temporal_window": args.sift_temporal_window,
        "ba_backend": "bae",
        "ignore_two_view_tracks": True,
        "selection_scope": "all_sources",
        "loma_torch_threads": 8,
        "pi3x_cuda_allocator": getattr(args, "pi3x_cuda_allocator", None),
    }
    config["run"]["group_resolution"] = group_resolution
    if projection_resolution is not None:
        config["run"]["projection_resolution"] = projection_resolution
    import subprocess

    try:
        config["run"]["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=DEFAULT_CONFIG.parent,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        config["run"]["git_dirty"] = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=DEFAULT_CONFIG.parent, text=True
            ).strip()
        )
    except (OSError, subprocess.CalledProcessError):
        config["run"]["git_commit"] = None
    Path(output_dir, "resolved_config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False)
    )


FIELD_MAP = {
    "input.format": "input_format",
    "input.num_images": "num_images",
    "input.subsample": "subsample",
    "input.stage1_downscale_n": "stage1_downscale_n",
    "input.stage1_multiple": "stage1_multiple",
    "input.stage2_scale_factor": "stage2_scale_factor",
    "person.enabled": "person_enabled",
    "person.detector": "person_detector",
    "sky.enabled": "sky_enabled",
    "sky.model_dir": "sky_model_dir",
    "sky.source_dir": "sky_source_dir",
    "sky.process_res": "sky_process_res",
    "sky.threshold": "sky_threshold",
    "sky.erp_width": "sky_erp_width",
    "retrieval.long_side": "prior_dino_long_side",
    "retrieval.batch_size": "prior_dino_batch_size",
    "retrieval.alpha": "alpha",
    "initialization.feedforward.model": "feedforward_model",
    "initialization.feedforward.intrinsics_method": "pi3x_intrinsics_method",
    "initialization.feedforward.subset_size": "subset_size",
    "initialization.feedforward.overlap": "overlap",
    "initialization.feedforward.splitting_type": "splitting_type",
    "initialization.feedforward.solv3r.checkpoint": "solv3r_checkpoint",
    "initialization.feedforward.solv3r.calls": "solv3r_calls",
    "initialization.feedforward.solv3r.long_side": "solv3r_long_side",
    "sift.pose_neighbors": "pair_k_pose",
    "sift.pose_rotation_threshold": "pair_pose_rotation_threshold",
    "sift.temporal_window": "sift_temporal_window",
    "sift.grid_size": "sift_schedule_grid_size",
    "sift.min_inliers_per_cell": "sift_schedule_min_inliers_per_cell",
    "sift.min_pair_inliers": "sift_schedule_min_pair_inliers",
    "sift.min_grid_coverage": "sift_schedule_min_grid_coverage",
    "prior.vggsfm.weights": "path_tracker",
    "prior.vggsfm.neighbors_per_center": "neighbors_per_center",
    "prior.vggsfm.group_strategy": "vggsfm_group_strategy",
    "prior.vggsfm.group_batch_size": "vggsfm_group_batch_size",
    "prior.vggsfm.max_center_gap": "vggsfm_max_center_gap",
    "prior.vggsfm.dino_candidates": "projected_overlap_dino_candidates",
    "prior.vggsfm.overlap_samples": "projected_overlap_samples",
    "prior.vggsfm.overlap_reproj_threshold": "projected_overlap_reproj_threshold",
    "prior.vggsfm.overlap_conf_quantile": "projected_overlap_conf_quantile",
    "prior.vggsfm.query_points": "vggsfm_query_points",
    "prior.vggsfm.aliked_detection_threshold": "aliked_detection_threshold",
    "prior.vggsfm.vis_threshold": "vggsfm_vis_threshold",
    "prior.vggsfm.score_threshold": "vggsfm_score_threshold",
    "prior.vggsfm.fine_tracking": "vggsfm_fine_tracking",
    "prior.vggsfm.snap_threshold": "prior_snap_threshold",
    "prior.vggsfm.keypoint_merge_threshold": "prior_keypoint_merge_threshold",
    "prior.loma.dino_candidates": "loma_dino_candidates",
    "prior.loma.sufficient_neighbors": "loma_sufficient_neighbors",
    "prior.loma.insufficient_neighbors": "loma_insufficient_neighbors",
    "prior.loma.untried_neighbors": "loma_untried_neighbors",
    "prior.loma.match_batch_size": "loma_match_batch_size",
    "prior.loma.extract_batch_size": "loma_extract_batch_size",
    "prior.loma.preprocess_workers": "loma_preprocess_workers",
    "prior.loma.geometry_workers": "loma_geometry_workers",
    "prior.loma.feature_cache": "loma_feature_cache",
    "refinement.min_frame_observations": "min_frame_observations",
    "refinement.iterations": "num_refinement_iterations",
    "refinement.final_extract_colors": "final_extract_colors",
    "refinement.drop_zero_observation_frames": "drop_zero_observation_frames",
    "refinement.post_ba_filter_iterations": "augmented_ba_max_filter_iterations",
    "refinement.post_ba_normalized_reproj_threshold": "augmented_ba_normalized_reproj_threshold",
    "refinement.tri_min_angle": "tri_min_angle",
    "refinement.tri_create_max_angle_error": "tri_create_max_angle_error",
    "refinement.select_track_min_support": "select_track_min_support",
    "refinement.filter_reproj_error_type": "filter_reproj_error_type",
    "refinement.filter_reproj_error_threshold": "filter_reproj_error_threshold",
    "refinement.final_min_tri_angle": "final_min_tri_angle",
    "refinement.max_point_distance_ratio": "max_point_distance_ratio",
    "bae.matrix_free_normal": "bae_matrix_free_normal",
    "bae.max_iterations": "bae_max_num_iterations",
    "bae.max_observations": "bae_max_observations",
    "bae.optimize_intrinsics": "bae_optimize_intrinsics",
    "bae.fix_gauge": "bae_fix_gauge",
    "bae.robust_loss": "bae_robust_loss",
    "bae.huber_delta": "bae_huber_delta",
    "bae.final_huber_delta": "final_bae_huber_delta",
    "runtime.image_workers": "image_pyramid_workers",
    "runtime.debug_print": "debug_print",
    "runtime.device": "device",
}

FIXED = {
    "image_pyramid": True,
    "sequence_type": "shortest_path",
    "alignment_type": "weighted_iterative",
    "prior_match_topology": "star",
    "ba_backend": "bae",
    "vggsfm_schedule_mode": "sift_first_sparse",
    "loma_pair_selection": "sift_guided",
    "multi_dirs": False,
}

FIELD_TYPES = {
    "input.format": "str",
    "input.num_images": "int",
    "input.subsample": "int",
    "input.stage1_downscale_n": "int",
    "input.stage1_multiple": "int",
    "input.stage2_scale_factor": "int",
    "person.enabled": "bool",
    "person.detector": "str",
    "sky.enabled": "bool",
    "sky.model_dir": "str",
    "sky.source_dir": "str",
    "sky.process_res": "int",
    "sky.threshold": "float",
    "sky.erp_width": "int",
    "retrieval.long_side": "int",
    "retrieval.batch_size": "int",
    "retrieval.alpha": "float",
    "initialization.feedforward.model": "str",
    "initialization.feedforward.intrinsics_method": "str",
    "initialization.feedforward.subset_size": "int",
    "initialization.feedforward.overlap": "int",
    "initialization.feedforward.splitting_type": "str",
    "initialization.feedforward.solv3r.checkpoint": "str",
    "initialization.feedforward.solv3r.calls": "int",
    "initialization.feedforward.solv3r.long_side": "int",
    "sift.pose_neighbors": "int",
    "sift.pose_rotation_threshold": "float",
    "sift.temporal_window": "int",
    "sift.grid_size": "int",
    "sift.min_inliers_per_cell": "int",
    "sift.min_pair_inliers": "int",
    "sift.min_grid_coverage": "float",
    "prior.vggsfm.weights": "str",
    "prior.vggsfm.neighbors_per_center": "int",
    "prior.vggsfm.group_strategy": "str",
    "prior.vggsfm.group_batch_size": "int",
    "prior.vggsfm.max_center_gap": "int",
    "prior.vggsfm.dino_candidates": "int",
    "prior.vggsfm.overlap_samples": "int",
    "prior.vggsfm.overlap_reproj_threshold": "float",
    "prior.vggsfm.overlap_conf_quantile": "float",
    "prior.vggsfm.query_points": "int",
    "prior.vggsfm.aliked_detection_threshold": "float",
    "prior.vggsfm.vis_threshold": "float",
    "prior.vggsfm.score_threshold": "float",
    "prior.vggsfm.fine_tracking": "bool",
    "prior.vggsfm.snap_threshold": "float",
    "prior.vggsfm.keypoint_merge_threshold": "float",
    "prior.loma.dino_candidates": "int",
    "prior.loma.sufficient_neighbors": "int",
    "prior.loma.insufficient_neighbors": "int",
    "prior.loma.untried_neighbors": "int",
    "prior.loma.match_batch_size": "int",
    "prior.loma.extract_batch_size": "int",
    "prior.loma.preprocess_workers": "int",
    "prior.loma.geometry_workers": "int",
    "prior.loma.feature_cache": "str",
    "refinement.min_frame_observations": "int",
    "refinement.iterations": "int",
    "refinement.final_extract_colors": "bool",
    "refinement.drop_zero_observation_frames": "bool",
    "refinement.post_ba_filter_iterations": "int",
    "refinement.post_ba_normalized_reproj_threshold": "float",
    "refinement.tri_min_angle": "float",
    "refinement.tri_create_max_angle_error": "float",
    "refinement.select_track_min_support": "int",
    "refinement.filter_reproj_error_type": "str",
    "refinement.filter_reproj_error_threshold": "float",
    "refinement.final_min_tri_angle": "float",
    "refinement.max_point_distance_ratio": "float",
    "bae.matrix_free_normal": "bool",
    "bae.max_iterations": "int",
    "bae.max_observations": "int",
    "bae.optimize_intrinsics": "bool",
    "bae.fix_gauge": "str",
    "bae.robust_loss": "str",
    "bae.huber_delta": "float",
    "bae.final_huber_delta": "float",
    "runtime.image_workers": "int",
    "runtime.debug_print": "bool",
    "runtime.device": "str",
    "pipeline.mode": "str",
    "pipeline.input_order": "str",
}

for _key, _kind in {
    "enabled": "bool", "mode": "str", "min_anchors": "int", "ratio_clip": "float",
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
    FIELD_MAP[f"depth_postprocess.{_key}"] = f"depth_postprocess_{_key.replace('.', '_')}"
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
    FIELD_MAP[f"global_depth.{_key}"] = f"global_depth_{_key.replace('.', '_')}"
    FIELD_TYPES[f"global_depth.{_key}"] = _kind

for _key, _kind in {
    "input_type": "str", "max_frame_pairs": "int", "sampling_fps": "float",
    "profile": "str", "ground_camera": "str",
    "insv_companion_path": "str", "insv_calibration_path": "str", "insv_mapping_json": "str",
    "source_max_side": "int", "pinhole_size": "int", "pinhole_max_size": "int", "pinhole_fov": "float",
    "source_fov": "float", "radius_scale": "float",
    "low_size": "int", "back_view": "str",
    "sequence_order": "str",
    "initial_rig_path": "str",
    "bridge_batches": "int", "bridge_captures": "int", "bridge_pose_conditioning": "bool",
    "pose_neighbors": "int", "sift_center_budget": "int", "sift_side_budget": "int",
    "loma_center_budget": "int", "loma_side_budget": "int", "optimize_extrinsics": "bool",
    "final_min_tri_angle": "float", "max_point_distance_ratio": "float",
}.items():
    FIELD_MAP[f"dualfisheye.{_key}"] = f"dualfish_{_key}"
    FIELD_TYPES[f"dualfisheye.{_key}"] = _kind
