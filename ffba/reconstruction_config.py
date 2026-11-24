"""Settings and run metadata shared by the two sparse reconstruction entry points."""

import subprocess
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import yaml

from ffba.config_io import _merge, _read, lookup


REPO_ROOT = Path(__file__).resolve().parents[1]
NULLABLE = ("bae.final_huber_delta",)

# YAML path -> (pipeline argument, YAML scalar type).
SHARED_FIELDS = {
    "pipeline.input_order": ("input_order", "str"),
    "prior.provider": ("prior_provider", "str"),
    "input.format": ("input_format", "str"),
    "input.num_images": ("num_images", "int"),
    "input.subsample": ("subsample", "int"),
    "person.enabled": ("person_enabled", "bool"),
    "person.detector": ("person_detector", "str"),
    "sky.enabled": ("sky_enabled", "bool"),
    "sky.model_dir": ("sky_model_dir", "str"),
    "sky.source_dir": ("sky_source_dir", "str"),
    "sky.process_res": ("sky_process_res", "int"),
    "sky.threshold": ("sky_threshold", "float"),
    "initialization.feedforward.model": ("feedforward_model", "str"),
    "initialization.feedforward.subset_size": ("subset_size", "int"),
    "initialization.feedforward.overlap": ("overlap", "int"),
    "initialization.feedforward.splitting_type": ("splitting_type", "str"),
    "sift.temporal_window": ("sift_temporal_window", "int"),
    "sift.grid_size": ("sift_schedule_grid_size", "int"),
    "sift.min_inliers_per_cell": ("sift_schedule_min_inliers_per_cell", "int"),
    "sift.min_pair_inliers": ("sift_schedule_min_pair_inliers", "int"),
    "sift.min_grid_coverage": ("sift_schedule_min_grid_coverage", "float"),
    "prior.loma.dino_candidates": ("loma_dino_candidates", "int"),
    "prior.loma.sufficient_neighbors": ("loma_sufficient_neighbors", "int"),
    "prior.loma.insufficient_neighbors": ("loma_insufficient_neighbors", "int"),
    "prior.loma.untried_neighbors": ("loma_untried_neighbors", "int"),
    "prior.loma.match_batch_size": ("loma_match_batch_size", "int"),
    "prior.loma.extract_batch_size": ("loma_extract_batch_size", "int"),
    "prior.loma.preprocess_workers": ("loma_preprocess_workers", "int"),
    "prior.loma.geometry_workers": ("loma_geometry_workers", "int"),
    "prior.loma.feature_cache": ("loma_feature_cache", "str"),
    "refinement.iterations": ("num_refinement_iterations", "int"),
    "refinement.tri_min_angle": ("tri_min_angle", "float"),
    "refinement.select_track_min_support": ("select_track_min_support", "int"),
    "refinement.filter_reproj_error_type": ("filter_reproj_error_type", "str"),
    "refinement.filter_reproj_error_threshold": ("filter_reproj_error_threshold", "float"),
    "bae.matrix_free_normal": ("bae_matrix_free_normal", "bool"),
    "bae.max_iterations": ("bae_max_num_iterations", "int"),
    "bae.max_observations": ("bae_max_observations", "int"),
    "bae.optimize_intrinsics": ("bae_optimize_intrinsics", "bool"),
    "bae.fix_gauge": ("bae_fix_gauge", "str"),
    "bae.robust_loss": ("bae_robust_loss", "str"),
    "bae.huber_delta": ("bae_huber_delta", "float"),
    "bae.final_huber_delta": ("final_bae_huber_delta", "float"),
    "runtime.debug_print": ("debug_print", "bool"),
    "runtime.device": ("device", "str"),
}


def read_reconstruction_config(default_path, override_path, field_types, implicit, *, nullable=NULLABLE):
    config = _read(default_path)
    # Accept older overrides that spell out the settings fixed by the entry point.
    for path, value in implicit.items():
        *parents, key = path.split(".")
        section = config
        for parent in parents:
            section = section.setdefault(parent, {})
            if not isinstance(section, dict):
                raise ValueError(f"{parent} must be a mapping")
        section.setdefault(key, value)
    if override_path is not None and Path(override_path).resolve() != default_path.resolve():
        _merge(config, _read(override_path), field_types, nullable)
    return config


def validate_choices(config, choices):
    for path, allowed in choices.items():
        if lookup(config, path) not in allowed:
            raise ValueError(f"{path} must be one of {sorted(allowed)}")


def validate_shared(config, values):
    validate_choices(config, {
        "initialization.feedforward.splitting_type": {"interleave", "zigzag", "threshold", "original", "original_threshold"},
        "prior.loma.feature_cache": {"cpu", "cuda"},
        "refinement.filter_reproj_error_type": {"angular", "pixel", "normalized"},
    })
    for name in (
        "subsample", "subset_size", "sift_schedule_grid_size", "sift_schedule_min_inliers_per_cell",
        "loma_dino_candidates", "loma_match_batch_size", "loma_extract_batch_size", "loma_geometry_workers",
        "num_refinement_iterations", "bae_max_num_iterations", "bae_huber_delta", "filter_reproj_error_threshold",
    ):
        if values[name] <= 0:
            raise ValueError(f"{name} must be positive")
    for name in (
        "sift_temporal_window", "sift_schedule_min_pair_inliers", "select_track_min_support",
        "loma_sufficient_neighbors", "loma_insufficient_neighbors", "loma_untried_neighbors", "loma_preprocess_workers",
    ):
        if values[name] < 0:
            raise ValueError(f"{name} must be nonnegative")
    if not 0 <= values["sift_schedule_min_grid_coverage"] <= 1:
        raise ValueError("sift_schedule_min_grid_coverage must be between 0 and 1")
    if not 0 <= values["overlap"] < values["subset_size"]:
        raise ValueError("overlap must be nonnegative and smaller than subset_size")
    if values["final_bae_huber_delta"] is not None and values["final_bae_huber_delta"] <= 0:
        raise ValueError("final_huber_delta must be positive or null")
    if values["prior_provider"] == "loma" and values["bae_max_observations"] > 0:
        raise ValueError("LoMa has no observation cap; set bae.max_observations to 0")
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


def add_path_arguments(parser, default_config):
    parser.add_argument("--config", type=Path, default=default_config)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output_dir", required=True)


def reconstruction_args(cli, config, values, *, preserve_dataset_symlink=False):
    dataset = Path(cli.dataset).expanduser()
    prior = getattr(cli, "prior_transforms_json", None)
    return SimpleNamespace(
        **values,
        ff_provider=values["feedforward_model"],
        dataset=str(dataset.absolute() if preserve_dataset_symlink else dataset.resolve()),
        output_dir=str(Path(cli.output_dir).expanduser().resolve()),
        prior_transforms_json=str(Path(prior).expanduser().resolve()) if prior else None,
        config_path=str(cli.config.resolve()),
        resolved_config=deepcopy(config),
    )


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
    try:
        config["run"]["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        config["run"]["git_dirty"] = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True
            ).strip()
        )
    except (OSError, subprocess.CalledProcessError):
        config["run"]["git_commit"] = None
    Path(output_dir, "resolved_config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False)
    )
