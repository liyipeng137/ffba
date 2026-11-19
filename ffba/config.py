"""One configuration source for the formal pipeline, without GPU imports."""

import argparse
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import yaml

from ffba.config_io import lookup, read_config, validate_fields

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"
PRIOR_PROVIDERS = ("vggsfm", "loma")


def flatten(config):
    values = {name: lookup(config, path) for path, name in FIELD_MAP.items()}
    values.update(FIXED)
    values["work_image_workers"] = values["image_pyramid_workers"]
    # Temporal settings are disabled by input semantics, not by DINO ordering.
    if values["input_order"] == "unordered":
        values["sift_temporal_window"] = 0
    return values


def validate(config):
    validate_fields(config, FIELD_TYPES, nullable=("bae.final_huber_delta",))
    choices = {
        "input.format": {"pinhole", "dualfisheye"},
        "dualfisheye.input_type": {"images", "insv"},
        "dualfisheye.profile": {"panorama", "drone"},
        "dualfisheye.ground_camera": {"", "camera1", "camera2"},
        "dualfisheye.back_view": {"center", "left", "right", "up", "down"},
        "dualfisheye.sequence_order": {"temporal", "appearance"},
        "prior.provider": PRIOR_PROVIDERS,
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
        "bae.fix_gauge": {"none", "two_cams", "three_points", "two_cams_full"},
        "bae.robust_loss": {"none", "huber"},
    }
    for path, allowed in choices.items():
        if lookup(config, path) not in allowed:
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
    if values["feedforward_model"] == "solv3r" and values["stage1_multiple"] % 14:
        raise ValueError("initialization.feedforward.model=solv3r requires input.stage1_multiple divisible by 14")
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
    if values["prior_provider"] == "loma" and values["bae_max_observations"] > 0:
        raise ValueError(
            "LoMa has no observation cap; set bae.max_observations to 0"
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
        if values["prior_provider"] != "loma" or values["input_order"] != "ordered":
            raise ValueError("Dual-fisheye currently requires prior.provider=loma and ordered synchronized captures")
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


def load_config(path=None, *, prior_provider=None, input_order=None):
    config = read_config(DEFAULT_CONFIG, path, FIELD_TYPES, nullable=("bae.final_huber_delta",))
    if prior_provider is not None:
        config["prior"]["provider"] = prior_provider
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
    parser.add_argument("--prior_provider", choices=PRIOR_PROVIDERS,
                        help="Feature matcher supplying the SPV prior alongside SIFT")
    cli = parser.parse_args(argv)
    try:
        config = load_config(cli.config, prior_provider=cli.prior_provider, input_order=cli.input_order)
        if config["input"]["format"] == "dualfisheye" and cli.prior_transforms_json:
            raise ValueError("Dual-fisheye prior_transforms_json is not supported")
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
    "pipeline.input_order": "input_order",
    "prior.provider": "prior_provider",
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
    "prior.provider": "str",
    "pipeline.input_order": "str",
}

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
