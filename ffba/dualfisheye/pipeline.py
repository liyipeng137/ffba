"""Path-based dual-fisheye entry point; never load all full-size views into RAM."""

import json
import time
from pathlib import Path

from ffba.config import save_resolved_config

from .initialization import initialize_dataset
from .inputs import resolve_input, validate_output_location
from .masks import PORTRAIT_REVISION, PortraitMasker
from .matching import match_sift_dataset, run_loma_and_merge
from .preparation import prepare_dataset
from .reconstruction import refine_rig_database


def run_pipeline(args):
    output = Path(args.output_dir)
    validate_output_location(args, output)
    output.mkdir(parents=True, exist_ok=True)
    save_resolved_config(args, output)
    started = time.time()
    prepared, initialization, matching = (
        output / name for name in ("prepared", "initialization", "matching")
    )
    dataset, calibrations, calibration_selection, input_report = resolve_input(args, output)
    (output / "input.json").write_text(json.dumps(input_report, indent=2))
    (output / "calibration_source.json").write_text(
        json.dumps(calibration_selection, indent=2)
    )
    mask_config = {
        "detector": args.dualfish_detector,
        "detector_confidence": 0.25,
        "model": "ZhengPeng7/BiRefNet-portrait",
        "revision": PORTRAIT_REVISION,
        "dilation_work_pixels": 10,
        "threshold": 0.5,
    }
    masker = PortraitMasker(device=args.device, detector=args.dualfish_detector)
    manifest = prepare_dataset(
        dataset,
        prepared,
        args.dualfish_work_size,
        source_fov=args.dualfish_source_fov,
        radius_scale=args.dualfish_radius_scale,
        calibrations=calibrations,
        subsample=args.subsample,
        num_captures=args.num_images,
        masker=masker,
        mask_config=mask_config,
    )
    del masker
    import torch

    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()
    initialization_prepared = prepared
    if (
        args.dualfish_initialization_projection == "estimated"
        and calibrations is not None
    ):
        initialization_prepared = output / "prepared_initialization"
        prepare_dataset(
            dataset,
            initialization_prepared,
            args.dualfish_work_size,
            source_fov=args.dualfish_source_fov,
            radius_scale=args.dualfish_radius_scale,
            subsample=args.subsample,
            num_captures=args.num_images,
            mask_config=mask_config,
            source_mask_prepared_dir=prepared,
        )
    _, initialization_report = initialize_dataset(
        initialization_prepared,
        initialization,
        device=args.device,
        low_size=args.dualfish_low_size,
        subset_size=args.subset_size,
        overlap=args.overlap,
        splitting_type=args.splitting_type,
        sequence_order=args.dualfish_sequence_order,
        back_view=args.dualfish_back_view,
        bridge_batches=args.dualfish_bridge_batches,
        bridge_captures=args.dualfish_bridge_captures,
        bridge_pose_conditioning=args.dualfish_bridge_pose_conditioning,
        initialization_strategy=args.dualfish_initialization_strategy,
        initial_rig_path=args.dualfish_initial_rig_path,
    )
    _, sift_report = match_sift_dataset(
        prepared,
        initialization,
        matching,
        pose_neighbors=args.dualfish_pose_neighbors,
        temporal_window=args.sift_temporal_window,
        centre_budget=args.dualfish_sift_center_budget,
        side_budget=args.dualfish_sift_side_budget,
        device=args.device,
    )
    database, loma_report = run_loma_and_merge(
        prepared,
        matching,
        feature_cache=args.loma_feature_cache,
        dino_candidates=args.loma_dino_candidates,
        centre_budget=args.dualfish_loma_center_budget,
        side_budget=args.dualfish_loma_side_budget,
        device=args.device,
        temporal_window=args.sift_temporal_window,
        sufficient_neighbors=args.loma_sufficient_neighbors,
        insufficient_neighbors=args.loma_insufficient_neighbors,
        untried_neighbors=args.loma_untried_neighbors,
        match_batch_size=args.loma_match_batch_size,
        extract_batch_size=args.loma_extract_batch_size,
        preprocess_workers=args.loma_preprocess_workers,
        geometry_workers=args.loma_geometry_workers,
        grid_size=args.sift_schedule_grid_size,
        min_inliers_per_cell=args.sift_schedule_min_inliers_per_cell,
        min_pair_inliers=args.sift_schedule_min_pair_inliers,
        min_grid_coverage=args.sift_schedule_min_grid_coverage,
    )
    _, refinement_report = refine_rig_database(
        matching,
        prepared,
        output / "reconstruction",
        database_path=database,
        outer_iterations=args.num_refinement_iterations,
        bae_iterations=args.bae_max_num_iterations,
        optimize_extrinsics=args.dualfish_optimize_extrinsics,
        matrix_free_normal=args.dualfish_bae_matrix_free_normal,
        device=args.device,
        select_track_min_support=args.select_track_min_support,
        tri_min_angle=args.tri_min_angle,
        huber_delta=args.bae_huber_delta,
        final_huber_delta=args.final_bae_huber_delta or args.bae_huber_delta,
        filter_error_type=args.filter_reproj_error_type,
        filter_error_threshold=args.filter_reproj_error_threshold,
    )
    summary = {
        "input_format": "dualfisheye",
        "input_type": args.dualfish_input_type,
        "input": input_report,
        "source_dataset": str(dataset),
        "num_captures": len(manifest["captures"]),
        "num_formal_images": len(manifest["images"]),
        "auxiliary_cameras_in_final_model": 0,
        "prepared_fingerprint": manifest["fingerprint"],
        "source_calibration": calibration_selection,
        "initialization_projection": args.dualfish_initialization_projection,
        "initialization_prepared_dir": str(initialization_prepared.resolve()),
        "initialization": initialization_report,
        "sift": sift_report,
        "loma": loma_report,
        "refinement": refinement_report,
        "seconds": time.time() - started,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"[DUALFISH] Final model: {refinement_report['output']}", flush=True)
    return summary
