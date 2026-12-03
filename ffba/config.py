"""Pinhole configuration and command-line overrides, without GPU imports."""

import argparse
from functools import lru_cache
from pathlib import Path

import yaml

from ffba.config_io import lookup, validate_fields
from ffba.reconstruction_config import (
    NULLABLE, SHARED_FIELDS, add_path_arguments, read_reconstruction_config, reconstruction_args,
    validate_choices, validate_shared,
)
from ffba.reconstruction_config import save_resolved_config as save_resolved_config


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"
FEEDFORWARD_PROVIDERS = ("pi3x", "solv3r", "vggt_omega")
PRIOR_PROVIDERS = ("vggsfm", "loma")
PINHOLE_NULLABLE = (*NULLABLE, "retrieval.dinov3_model_dir")


def flatten(config):
    values = {name: lookup(config, path) for path, name in FIELD_MAP.items()}
    values.update(FIXED)
    values["work_image_workers"] = values["image_pyramid_workers"]
    # Temporal settings are disabled by input semantics, not by DINO ordering.
    if values["input_order"] == "unordered":
        values["sift_temporal_window"] = 0
    return values


def validate(config):
    validate_fields(config, FIELD_TYPES, nullable=PINHOLE_NULLABLE)
    if config["input"]["format"] != "pinhole":
        raise ValueError("run.py requires input.format=pinhole. Use run_dualfisheye.py for a rig.")
    validate_choices(config, {
        "pipeline.input_order": {"ordered", "unordered"},
        "prior.provider": PRIOR_PROVIDERS,
        "prior.vggsfm.group_strategy": {"projected_overlap", "sift_pose_dino"},
        "initialization.feedforward.model": FEEDFORWARD_PROVIDERS,
        "initialization.feedforward.intrinsics_method": {"moge", "lstsq"},
        "bae.fix_gauge": {"none", "two_cams", "three_points", "two_cams_full"},
        "bae.robust_loss": {"none", "huber"},
    })
    values = flatten(config)
    validate_shared(config, values)
    model_dir = values["dinov3_model_dir"]
    if model_dir is not None and not model_dir.strip():
        raise ValueError("retrieval.dinov3_model_dir must be a non-empty directory path or null")
    for name in (
        "stage1_downscale_n", "stage1_multiple", "prior_dino_long_side", "prior_dino_batch_size",
        "pair_k_pose", "neighbors_per_center", "vggsfm_group_batch_size", "vggsfm_max_center_gap",
        "projected_overlap_dino_candidates", "projected_overlap_samples", "projected_overlap_reproj_threshold",
        "vggsfm_query_points", "augmented_ba_max_filter_iterations",
        "augmented_ba_normalized_reproj_threshold", "image_pyramid_workers", "loma_max_keypoints",
    ):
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
    for name in ("stage2_scale_factor", "min_frame_observations"):
        if values[name] < 0:
            raise ValueError(f"{name} must be nonnegative")
    for name in ("alpha", "projected_overlap_conf_quantile", "vggsfm_vis_threshold", "vggsfm_score_threshold"):
        if not 0 <= values[name] <= 1:
            raise ValueError(f"{name} must be between 0 and 1")
    if not 0 < values["pair_pose_rotation_threshold"] <= 180:
        raise ValueError("pose_rotation_threshold must be in (0, 180]")
    if not 0 <= values["final_min_tri_angle"] <= 90:
        raise ValueError("refinement.final_min_tri_angle must be between 0 and 90 degrees (0 disables)")
    if values["max_point_distance_ratio"] < 0:
        raise ValueError("refinement.max_point_distance_ratio must be nonnegative (0 disables)")
    return config


def load_config(path=None, *, ff_provider=None, prior_provider=None, input_order=None):
    config = read_reconstruction_config(
        DEFAULT_CONFIG, path, FIELD_TYPES, {"input.format": "pinhole"}, nullable=PINHOLE_NULLABLE,
    )
    if ff_provider is not None:
        config["initialization"]["feedforward"]["model"] = ff_provider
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
        description="Pinhole reconstruction with SIFT + VGGSfM / LoMa + BAE"
    )
    add_path_arguments(parser, DEFAULT_CONFIG)
    parser.add_argument("--prior_transforms_json")
    parser.add_argument("--input_order", choices=["ordered", "unordered"])
    parser.add_argument(
        "--ff_provider", choices=FEEDFORWARD_PROVIDERS,
        help="Pinhole initialization model (vggt_omega requires input.stage1_multiple=16)",
    )
    parser.add_argument("--prior_provider", choices=PRIOR_PROVIDERS,
                        help="Feature matcher supplying the SPV prior alongside SIFT")
    cli = parser.parse_args(argv)
    try:
        config = load_config(
            cli.config, ff_provider=cli.ff_provider, prior_provider=cli.prior_provider,
            input_order=cli.input_order,
        )
    except (ValueError, OSError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    return reconstruction_args(cli, config, flatten(config))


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

FIELDS = {
    **SHARED_FIELDS,
    "prior.loma.max_keypoints": ("loma_max_keypoints", "int"),
    "input.stage1_downscale_n": ("stage1_downscale_n", "int"),
    "input.stage1_multiple": ("stage1_multiple", "int"),
    "input.stage2_scale_factor": ("stage2_scale_factor", "int"),
    "retrieval.dinov3_model_dir": ("dinov3_model_dir", "str"),
    "retrieval.long_side": ("prior_dino_long_side", "int"),
    "retrieval.batch_size": ("prior_dino_batch_size", "int"),
    "retrieval.alpha": ("alpha", "float"),
    "initialization.feedforward.intrinsics_method": ("pi3x_intrinsics_method", "str"),
    "initialization.feedforward.solv3r.checkpoint": ("solv3r_checkpoint", "str"),
    "initialization.feedforward.solv3r.calls": ("solv3r_calls", "int"),
    "sift.pose_neighbors": ("pair_k_pose", "int"),
    "sift.pose_rotation_threshold": ("pair_pose_rotation_threshold", "float"),
    "prior.vggsfm.weights": ("path_tracker", "str"),
    "prior.vggsfm.neighbors_per_center": ("neighbors_per_center", "int"),
    "prior.vggsfm.group_strategy": ("vggsfm_group_strategy", "str"),
    "prior.vggsfm.group_batch_size": ("vggsfm_group_batch_size", "int"),
    "prior.vggsfm.max_center_gap": ("vggsfm_max_center_gap", "int"),
    "prior.vggsfm.dino_candidates": ("projected_overlap_dino_candidates", "int"),
    "prior.vggsfm.overlap_samples": ("projected_overlap_samples", "int"),
    "prior.vggsfm.overlap_reproj_threshold": ("projected_overlap_reproj_threshold", "float"),
    "prior.vggsfm.overlap_conf_quantile": ("projected_overlap_conf_quantile", "float"),
    "prior.vggsfm.query_points": ("vggsfm_query_points", "int"),
    "prior.vggsfm.aliked_detection_threshold": ("aliked_detection_threshold", "float"),
    "prior.vggsfm.vis_threshold": ("vggsfm_vis_threshold", "float"),
    "prior.vggsfm.score_threshold": ("vggsfm_score_threshold", "float"),
    "prior.vggsfm.fine_tracking": ("vggsfm_fine_tracking", "bool"),
    "prior.vggsfm.snap_threshold": ("prior_snap_threshold", "float"),
    "prior.vggsfm.keypoint_merge_threshold": ("prior_keypoint_merge_threshold", "float"),
    "refinement.min_frame_observations": ("min_frame_observations", "int"),
    "refinement.final_extract_colors": ("final_extract_colors", "bool"),
    "refinement.drop_zero_observation_frames": ("drop_zero_observation_frames", "bool"),
    "refinement.post_ba_filter_iterations": ("augmented_ba_max_filter_iterations", "int"),
    "refinement.post_ba_normalized_reproj_threshold": ("augmented_ba_normalized_reproj_threshold", "float"),
    "refinement.tri_create_max_angle_error": ("tri_create_max_angle_error", "float"),
    "refinement.final_min_tri_angle": ("final_min_tri_angle", "float"),
    "refinement.max_point_distance_ratio": ("max_point_distance_ratio", "float"),
    "runtime.image_workers": ("image_pyramid_workers", "int"),
}
FIELD_MAP = {path: name for path, (name, _) in FIELDS.items()}
FIELD_TYPES = {path: kind for path, (_, kind) in FIELDS.items()}
