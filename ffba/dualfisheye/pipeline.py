"""Path-based dual-fisheye entry point; never load all full-size views into RAM."""

import json
import time
from pathlib import Path

import numpy as np

from ffba.masks import combine_feature_masks
from ffba.reconstruction_config import save_resolved_config

from .initialization import initialize_dataset
from .inputs import resolve_input, validate_output_location
from .masks import PORTRAIT_REVISION, PortraitMasker
from .matching import match_sift_dataset, run_loma_and_merge
from .preparation import prepare_dataset
from .reconstruction import refine_rig_database


def run_pipeline(args):
    output = Path(args.output_dir)
    validate_output_location(args, output)
    if args.sky_enabled:
        from ffba.sky import validate_sky_runtime

        validate_sky_runtime(args.sky_model_dir, args.sky_source_dir, args.device)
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
        "enabled": args.person_enabled,
        "detector": args.person_detector,
        "detector_confidence": 0.25,
        "model": "ZhengPeng7/BiRefNet-portrait",
        "revision": PORTRAIT_REVISION,
        "dilation_work_pixels": 10,
        "threshold": 0.5,
    }
    masker = PortraitMasker(device=args.device, detector=args.person_detector) if args.person_enabled else None
    try:
        manifest = prepare_dataset(
            dataset,
            prepared,
            size=args.dualfish_pinhole_size,
            fov=args.dualfish_pinhole_fov,
            source_max_side=args.dualfish_source_max_side,
            pinhole_max_size=args.dualfish_pinhole_max_size,
            source_fov=args.dualfish_source_fov,
            radius_scale=args.dualfish_radius_scale,
            calibrations=calibrations,
            subsample=args.subsample,
            num_captures=args.num_images,
            masker=masker,
            mask_config=mask_config,
        )
    finally:
        if masker is not None:
            masker.close()
    del masker
    projection_resolution = manifest.get("projection_resolution")
    if projection_resolution is not None:
        save_resolved_config(args, output, projection_resolution=projection_resolution)
        print(
            f"[DUALFISH] Projection: {projection_resolution['size']}x{projection_resolution['size']}, "
            f"FOV={projection_resolution['fov_degrees']:g}deg, "
            f"pixel_scale={projection_resolution['pixel_scale']:.4f}, "
            f"manual={projection_resolution['manual']}, capped={projection_resolution['capped']}",
            flush=True,
        )
    import torch

    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()
    initial, initialization_report = initialize_dataset(
        prepared,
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
        profile=args.dualfish_profile,
        ground_camera=args.dualfish_ground_camera,
        initial_rig_path=args.dualfish_initial_rig_path,
    )
    sky_report = None
    sky_paths = None
    if args.sky_enabled:
        from .sky import generate_prepared_sky_masks

        sky_report = generate_prepared_sky_masks(
            prepared,
            output / "sky",
            np.asarray(initial["back_from_rig"])[:3, :3],
            model_dir=args.sky_model_dir,
            da3_source_dir=args.sky_source_dir,
            device=args.device,
            eq_width=args.sky_erp_width,
            process_res=args.sky_process_res,
            threshold=args.sky_threshold,
            # Feature-mask paths cover the complete prepared manifest, even
            # when an initialization caller selects only part of the sequence.
            capture_indices=sorted({r["capture_index"] for r in manifest["images"]}),
        )
        sky_report["rotation_source"] = "initial_rig"
        sky_paths = [str(Path(sky_report["view_masks"]) / Path(r["image_name"]).with_suffix(".png"))
                     for r in manifest["images"]]
    feature_report = combine_feature_masks(
        prepared / "images", [r["image_name"] for r in manifest["images"]],
        output / "feature_masks",
        base_masks=[str(prepared / r["mask_path"]) for r in manifest["images"]],
        sky_masks=sky_paths,
        source_fingerprints={"prepared": manifest["fingerprint"],
                             "sky": sky_report["fingerprint"] if sky_report else None},
    )
    matching_masks = {"feature_masks": feature_report["mask_paths"],
                      "feature_mask_fingerprint": feature_report["fingerprint"]}
    _, sift_report = match_sift_dataset(
        prepared,
        initialization,
        matching,
        pose_neighbors=args.dualfish_pose_neighbors,
        temporal_window=args.sift_temporal_window,
        centre_budget=args.dualfish_sift_center_budget,
        side_budget=args.dualfish_sift_side_budget,
        device=args.device,
        **matching_masks,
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
        **matching_masks,
    )
    reconstruction, refinement_report = refine_rig_database(
        matching,
        prepared,
        output / "reconstruction",
        database_path=database,
        outer_iterations=args.num_refinement_iterations,
        bae_iterations=args.bae_max_num_iterations,
        optimize_extrinsics=args.dualfish_optimize_extrinsics,
        matrix_free_normal=args.bae_matrix_free_normal,
        device=args.device,
        select_track_min_support=args.select_track_min_support,
        tri_min_angle=args.tri_min_angle,
        huber_delta=args.bae_huber_delta,
        final_huber_delta=args.final_bae_huber_delta or args.bae_huber_delta,
        filter_error_type=args.filter_reproj_error_type,
        filter_error_threshold=args.filter_reproj_error_threshold,
        debug_print=args.debug_print,
        final_min_tri_angle=args.dualfish_final_min_tri_angle,
        max_point_distance_ratio=args.dualfish_max_point_distance_ratio,
        export_downstream=not args.sky_enabled,
        **matching_masks,
    )
    if args.sky_enabled:
        from .export import export_downstream_dataset
        refinement_report["downstream_dataset"] = export_downstream_dataset(
            reconstruction, prepared, output / "reconstruction" / "downstream",
            sky_dir=sky_report["view_masks"], sky_fingerprint=sky_report["fingerprint"],
        )
        (output / "reconstruction" / "refinement_report.json").write_text(
            json.dumps(refinement_report, indent=2, default=str)
        )
    summary = {
        "input_format": "dualfisheye",
        "prior_provider": args.prior_provider,
        "input_type": args.dualfish_input_type,
        "profile": args.dualfish_profile,
        "input": input_report,
        "source_dataset": str(dataset),
        "num_captures": len(manifest["captures"]),
        "num_formal_images": len(manifest["images"]),
        "auxiliary_cameras_in_final_model": 0,
        "prepared_fingerprint": manifest["fingerprint"],
        "source_calibration": calibration_selection,
        "projection_resolution": projection_resolution,
        "initialization": initialization_report,
        "sift": sift_report,
        "loma": loma_report,
        "refinement": refinement_report,
        "person": {"enabled": args.person_enabled,
                   "configuration": manifest.get("configuration", {}).get("mask", mask_config)},
        "feature_masks": feature_report,
        "sky": sky_report,
        "seconds": time.time() - started,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"[DUALFISH] Final model: {refinement_report['output']}", flush=True)
    return summary
