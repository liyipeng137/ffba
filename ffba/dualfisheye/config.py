"""Configuration for synchronized dual-fisheye reconstruction."""

import argparse
from pathlib import Path

import yaml

from ffba.config_io import lookup, validate_fields
from ffba.reconstruction_config import (
    NULLABLE, SHARED_FIELDS, add_path_arguments, read_reconstruction_config, reconstruction_args,
    validate_choices, validate_shared,
)


DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "dualfisheye.yaml"
# The rig fixes these settings. Matching declarations from older presets remain valid.
FIXED_FIELDS = {
    "input.format": "dualfisheye",
    "pipeline.input_order": "ordered",
    "initialization.feedforward.model": "pi3x",
    "prior.provider": "loma",
    "bae.optimize_intrinsics": False,
    "bae.fix_gauge": "two_cams",
    "bae.robust_loss": "huber",
}

FIELDS = {
    **SHARED_FIELDS,
    "sky.erp_width": ("sky_erp_width", "int"),
    "dualfisheye.input_type": ("dualfish_input_type", "str"),
    "dualfisheye.max_frame_pairs": ("dualfish_max_frame_pairs", "int"),
    "dualfisheye.sampling_fps": ("dualfish_sampling_fps", "float"),
    "dualfisheye.profile": ("dualfish_profile", "str"),
    "dualfisheye.ground_camera": ("dualfish_ground_camera", "str"),
    "dualfisheye.insv_companion_path": ("dualfish_insv_companion_path", "str"),
    "dualfisheye.insv_calibration_path": ("dualfish_insv_calibration_path", "str"),
    "dualfisheye.insv_mapping_json": ("dualfish_insv_mapping_json", "str"),
    "dualfisheye.source_max_side": ("dualfish_source_max_side", "int"),
    "dualfisheye.pinhole_size": ("dualfish_pinhole_size", "int"),
    "dualfisheye.pinhole_max_size": ("dualfish_pinhole_max_size", "int"),
    "dualfisheye.pinhole_fov": ("dualfish_pinhole_fov", "float"),
    "dualfisheye.source_fov": ("dualfish_source_fov", "float"),
    "dualfisheye.radius_scale": ("dualfish_radius_scale", "float"),
    "dualfisheye.low_size": ("dualfish_low_size", "int"),
    "dualfisheye.back_view": ("dualfish_back_view", "str"),
    "dualfisheye.sequence_order": ("dualfish_sequence_order", "str"),
    "dualfisheye.initial_rig_path": ("dualfish_initial_rig_path", "str"),
    "dualfisheye.bridge_batches": ("dualfish_bridge_batches", "int"),
    "dualfisheye.bridge_captures": ("dualfish_bridge_captures", "int"),
    "dualfisheye.bridge_pose_conditioning": ("dualfish_bridge_pose_conditioning", "bool"),
    "dualfisheye.pose_neighbors": ("dualfish_pose_neighbors", "int"),
    "dualfisheye.sift_center_budget": ("dualfish_sift_center_budget", "int"),
    "dualfisheye.sift_side_budget": ("dualfish_sift_side_budget", "int"),
    "dualfisheye.loma_center_budget": ("dualfish_loma_center_budget", "int"),
    "dualfisheye.loma_side_budget": ("dualfish_loma_side_budget", "int"),
    "dualfisheye.optimize_extrinsics": ("dualfish_optimize_extrinsics", "bool"),
    "dualfisheye.final_min_tri_angle": ("dualfish_final_min_tri_angle", "float"),
    "dualfisheye.max_point_distance_ratio": ("dualfish_max_point_distance_ratio", "float"),
}
FIELD_MAP = {path: name for path, (name, _) in FIELDS.items()}
FIELD_TYPES = {path: kind for path, (_, kind) in FIELDS.items()}



def flatten(config):
    return {name: lookup(config, path) for path, name in FIELD_MAP.items()}


def validate(config):
    validate_fields(config, FIELD_TYPES, nullable=NULLABLE)
    for path, required in FIXED_FIELDS.items():
        if lookup(config, path) != required:
            raise ValueError(f"Dual-fisheye requires {path}={str(required).lower()}")
    validate_choices(config, {
        "dualfisheye.input_type": {"images", "insv"},
        "dualfisheye.profile": {"panorama", "drone"},
        "dualfisheye.ground_camera": {"", "camera1", "camera2"},
        "dualfisheye.back_view": {"center", "left", "right", "up", "down"},
        "dualfisheye.sequence_order": {"temporal", "appearance"},
    })
    values = flatten(config)
    validate_shared(config, values)
    if values["sky_enabled"] and (values["sky_erp_width"] < 16 or values["sky_erp_width"] % 2):
        raise ValueError("sky.erp_width must be even and at least 16")
    if not 0 <= values["dualfish_final_min_tri_angle"] <= 90:
        raise ValueError("dualfisheye.final_min_tri_angle must be between 0 and 90 degrees (0 disables)")
    if values["dualfish_max_point_distance_ratio"] < 0:
        raise ValueError("dualfisheye.max_point_distance_ratio must be nonnegative (0 disables)")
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
    if not values["device"].startswith("cuda"):
        raise ValueError("Dual-fisheye rig BAE currently requires a CUDA device")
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


def load_config(path=None):
    # LoMa accepts any nonpositive observation cap to mean unlimited.
    config = read_reconstruction_config(DEFAULT_CONFIG, path, FIELD_TYPES,
                                        {**FIXED_FIELDS, "bae.max_observations": 0})
    return validate(config)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Synchronized dual-fisheye rig reconstruction with Pi3X + SIFT/LoMa + BAE")
    add_path_arguments(parser, DEFAULT_CONFIG)
    cli = parser.parse_args(argv)
    try:
        config = load_config(cli.config)
    except (ValueError, OSError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    return reconstruction_args(cli, config, flatten(config),
                               preserve_dataset_symlink=config["dualfisheye"]["input_type"] == "insv")
