"""Real-track triangulation and rig BAE, with capture-aware observation audits."""

import hashlib
import json
import time
from collections import Counter
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .bae import bundle_adjust_rig
from .export import export_downstream_dataset
from .geometry import view_rotations
from .matching import resolve_feature_masks
from .point_filter import filter_final_points
from .resolution import projection_fov_degrees, projection_pixel_scale
from .scene import audit_rig, build_rig_reconstruction


def observation_errors(reconstruction):
    errors, frame_support = [], Counter()
    for image in reconstruction.images.values():
        pose = image.cam_from_world().matrix()
        camera = reconstruction.cameras[image.camera_id]
        f, cx, cy = camera.params
        values = [
            (point.point3D_id, np.asarray(point.xy))
            for point in image.points2D
            if point.has_point3D() and point.point3D_id in reconstruction.points3D
        ]
        if not values:
            continue
        xyz = np.stack(
            [reconstruction.points3D[point_id].xyz for point_id, _ in values]
        )
        xy = np.stack([xy for _, xy in values])
        local = xyz @ pose[:, :3].T + pose[:, 3]
        positive = local[:, 2] > 0
        projected = local[:, :2] / np.maximum(local[:, 2:3], 1e-8) * f + [cx, cy]
        norms = np.linalg.norm(projected - xy, axis=-1)
        norms[~positive] = np.inf
        errors.extend(norms.tolist())
        frame_support[image.frame_id] += len(values)
    finite = np.asarray(errors)[np.isfinite(errors)]
    return {
        "num_points": len(reconstruction.points3D),
        "num_observations": len(errors),
        "median_pixels": float(np.median(finite)) if len(finite) else None,
        "p90_pixels": float(np.quantile(finite, 0.9)) if len(finite) else None,
        "num_nonfinite_or_negative_depth": len(errors) - len(finite),
        "frame_observations": {
            str(k): int(frame_support[k]) for k in sorted(reconstruction.frames)
        },
    }


def observation_mask_violations(reconstruction, records, mask_paths):
    """Audit exactly the frozen pixel masks used for feature extraction."""
    from ffba.masks import load_feature_mask, points_valid

    violations = 0
    for record, path in zip(records, mask_paths, strict=True):
        image = reconstruction.images[record["image_id"]]
        camera = reconstruction.cameras[image.camera_id]
        mask = load_feature_mask(path, (camera.height, camera.width))
        points = np.asarray([point.xy for point in image.points2D if point.has_point3D()]).reshape(-1, 2)
        violations += int((~points_valid(points, mask)).sum())
    return violations


def prune_duplicate_observations(reconstruction, min_capture_times=2):
    """A track gets at most one observation per physical lens per capture."""
    duplicates = 0
    removed_points = 0
    # Camera geometry is constant during this pass. A singleton group needs no
    # reprojection ranking, including the already-deduplicated post-BA tracks.
    image_groups = {
        image_id: (image.frame_id, (image.camera_id - 1) // 5)
        for image_id, image in reconstruction.images.items()
    }
    projection = {}

    def observation_error(point, image_id, point2d):
        if image_id not in projection:
            image = reconstruction.images[image_id]
            projection[image_id] = (
                image,
                image.cam_from_world().matrix(),
                reconstruction.cameras[image.camera_id].params,
            )
        image, pose, params = projection[image_id]
        local = pose @ np.r_[point.xyz, 1]
        if not local[2] > 0:
            return np.inf
        f, cx, cy = params
        projected = local[:2] / local[2] * f + [cx, cy]
        return float(np.linalg.norm(projected - image.points2D[point2d].xy))

    for point_id in list(reconstruction.points3D):
        if point_id not in reconstruction.points3D:
            continue
        point = reconstruction.points3D[point_id]
        groups = {}
        for element in point.track.elements:
            group = image_groups[element.image_id]
            groups.setdefault(group, []).append(
                (element.image_id, element.point2D_idx)
            )
        if len({group[0] for group in groups}) < min_capture_times:
            reconstruction.delete_point3D(point_id)
            removed_points += 1
            continue
        for elements in groups.values():
            if len(elements) < 2:
                continue
            ranked = sorted(
                (observation_error(point, image_id, point2d), image_id, point2d)
                for image_id, point2d in elements
            )
            for _, image_id, point2d in ranked[1:]:
                if point_id in reconstruction.points3D:
                    reconstruction.delete_observation(image_id, point2d)
                    duplicates += 1
    return {
        "duplicate_same_lens_capture_observations_removed": duplicates,
        "insufficient_capture_times_points_removed": removed_points,
        "min_capture_times": min_capture_times,
    }


def repair_outlying_capture_poses(reconstruction, database_path=None, pixel_scale=1.0):
    """Recover temporal pose jumps using static 3D tracks in the front lens.

    Repeated projections supply bearings, not extra centers. The central PnP
    camera is temporary and never enters the formal reconstruction.
    """
    import pycolmap

    from .scene import rigid3d

    frame_ids = sorted(reconstruction.frames)
    centers = np.stack(
        [
            -reconstruction.frames[i].rig_from_world.matrix()[:, :3].T
            @ reconstruction.frames[i].rig_from_world.matrix()[:, 3]
            for i in frame_ids
        ]
    )
    steps = np.linalg.norm(np.diff(centers, axis=0), axis=-1)
    median_step = float(np.median(steps))
    if median_step <= 1e-9:
        return {"num_recovered": 0, "reason": "degenerate temporal motion"}
    suspicious = set()
    for i, step in enumerate(steps):
        if step > 6 * median_step:
            suspicious.update((frame_ids[i], frame_ids[i + 1]))
    camera = pycolmap.Camera(
        model="SIMPLE_PINHOLE", width=1024, height=1024, params=[200.0, 512.0, 512.0]
    )
    # All views are mapped to this fixed f=200 virtual camera for central PnP.
    # Its RANSAC threshold stays in virtual pixels as work sampling changes.
    rotations = list(view_rotations().values())
    reports = []
    recovered_matches = {}
    if suspicious and database_path is not None:
        database = pycolmap.Database.open(str(database_path))
        pair_ids, geometries = database.read_two_view_geometries()
        for pair_id, geometry in zip(pair_ids, geometries, strict=True):
            a, b = pycolmap.pair_id_to_image_pair(pair_id)
            for query_id, target_id, columns in ((a, b, (0, 1)), (b, a, (1, 0))):
                query, target = (
                    reconstruction.images[query_id],
                    reconstruction.images[target_id],
                )
                if (
                    query.frame_id not in suspicious
                    or query.camera_id > 5
                    or target.frame_id in suspicious
                ):
                    continue
                for match in geometry.inlier_matches:
                    target_point = target.points2D[int(match[columns[1]])]
                    if target_point.has_point3D():
                        recovered_matches.setdefault(query.frame_id, {})[
                            query_id, int(match[columns[0]])
                        ] = target_point.point3D_id
        database.close()
        del geometries
    for frame_id in sorted(suspicious):
        xy, xyz, observations = [], [], []
        candidates = {}
        for image in reconstruction.images.values():
            if image.frame_id != frame_id or image.camera_id > 5:
                continue
            f, cx, cy = reconstruction.cameras[image.camera_id].params
            for point_index, point in enumerate(image.points2D):
                if not point.has_point3D():
                    continue
                candidates[image.image_id, point_index] = point.point3D_id
        candidates.update(recovered_matches.get(frame_id, {}))
        for (image_id, point_index), point_id in candidates.items():
            image = reconstruction.images[image_id]
            point = image.points2D[point_index]
            f, cx, cy = reconstruction.cameras[image.camera_id].params
            source = reconstruction.points3D[point_id]
            other_times = {
                reconstruction.images[e.image_id].frame_id
                for e in source.track.elements
            } - {frame_id}
            if len(other_times) < 2:
                continue
            ray = rotations[image.camera_id - 1] @ np.r_[(point.xy - [cx, cy]) / f, 1.0]
            if ray[2] / np.linalg.norm(ray) < np.cos(np.deg2rad(80)):
                continue
            xy.append(ray[:2] / ray[2] * 200 + 512)
            xyz.append(source.xyz)
            observations.append((image.camera_id, np.asarray(point.xy)))
        if len(xy) < 30:
            continue
        options = pycolmap.AbsolutePoseEstimationOptions()
        options.ransac.max_error = 6.0
        options.ransac.min_num_trials = 100
        options.ransac.max_num_trials = 10000
        options.ransac.random_seed = 42
        result = pycolmap.estimate_and_refine_absolute_pose(
            np.asarray(xy), np.asarray(xyz), camera, estimation_options=options
        )
        if result is None or result["num_inliers"] < 30:
            continue

        inlier_mask = np.asarray(
            result.get("inlier_mask", np.ones(len(xy))), dtype=bool
        )

        def median_error(
            pose, xyz=xyz, observations=observations, inlier_mask=inlier_mask
        ):
            rig_points = np.asarray(xyz) @ pose[:, :3].T + pose[:, 3]
            errors = []
            for local, (sensor, target) in zip(rig_points, observations, strict=True):
                view = rotations[sensor - 1].T @ local
                f, cx, cy = reconstruction.cameras[sensor].params
                errors.append(
                    np.linalg.norm(view[:2] / view[2] * f + [cx, cy] - target)
                    if view[2] > 0
                    else np.inf
                )
            return float(np.median(np.asarray(errors)[inlier_mask]))

        old = reconstruction.frames[frame_id].rig_from_world.matrix()
        new = result["cam_from_world"].matrix()
        before, after = median_error(old), median_error(new)
        accepted = result["num_inliers"] >= max(30, 0.2 * len(xy)) and after < min(
            4.0 * pixel_scale, 0.7 * before
        )
        if accepted:
            reconstruction.frames[frame_id].rig_from_world = rigid3d(
                np.vstack([new, [0, 0, 0, 1]])
            )
        reports.append(
            {
                "frame_id": frame_id,
                "num_correspondences": len(xy),
                "num_inliers": result["num_inliers"],
                "before_median_pixels": before,
                "after_median_pixels": after,
                "accepted": accepted,
            }
        )
    return {
        "num_recovered": sum(r["accepted"] for r in reports),
        "median_temporal_step": median_step,
        "candidate_frame_ids": sorted(suspicious),
        "poses": reports,
    }


def refine_rig_database(
    matching_dir,
    prepared_dir,
    output_dir,
    database_path=None,
    outer_iterations=3,
    bae_iterations=20,
    optimize_extrinsics=True,
    device="cuda",
    select_track_min_support=512,
    tri_min_angle=1.0,
    huber_delta=2.0,
    final_huber_delta=2.0,
    filter_error_type="angular",
    filter_error_threshold=1.0,
    matrix_free_normal=False,
    export_downstream=True,
    feature_masks=None,
    feature_mask_fingerprint=None,
    debug_print=True,
    final_min_tri_angle=1.0,
    max_point_distance_ratio=10.0,
):
    import pycolmap

    from ffba.runtime import _ensure_gluemap_imports

    _ensure_gluemap_imports()
    from ffba.reconstruction.tracks import (
        run_reprojection_filter_with_stats,
        run_select_tracks,
    )
    from ffba.reporting.tracks import (
        log_angular_errors_by_track_source,
        summarize_angular_errors_by_track_source,
        summarize_reconstruction,
    )

    matching_dir, prepared_dir, output = (
        Path(matching_dir),
        Path(prepared_dir),
        Path(output_dir),
    )
    output.mkdir(parents=True, exist_ok=True)
    database_path = (
        Path(database_path) if database_path else matching_dir / "database_sift.db"
    )
    records = json.loads((matching_dir / "active_images.json").read_text())
    initial = np.load(matching_dir / "active_initialization.npz")
    manifest = json.loads((prepared_dir / "prepared_manifest.json").read_text())
    pixel_scale = projection_pixel_scale(manifest)
    # Configured pixel tolerances retain their meaning at the former 1024/110
    # sampling. Angular/normalized tolerances already describe ray geometry.
    effective_filter_threshold = filter_error_threshold * (
        pixel_scale if filter_error_type == "pixel" else 1.0
    )
    mask_paths, _, mask_identity = resolve_feature_masks(
        prepared_dir, manifest, records, feature_masks, feature_mask_fingerprint
    )
    config = {
        "initialization_sha256": hashlib.sha256(
            (matching_dir / "active_initialization.npz").read_bytes()
        ).hexdigest(),
        "image_identity_sha256": hashlib.sha256(
            (matching_dir / "active_images.json").read_bytes()
        ).hexdigest(),
        "database": str(database_path.resolve()),
        "database_size": database_path.stat().st_size,
        "database_mtime_ns": database_path.stat().st_mtime_ns,
        "prepared_fingerprint": manifest["fingerprint"],
        "outer_iterations": outer_iterations,
        "bae_iterations": bae_iterations,
        "optimize_extrinsics": optimize_extrinsics,
        "select_track_min_support": select_track_min_support,
        "tri_min_angle": tri_min_angle,
        "huber_delta": huber_delta,
        "final_huber_delta": final_huber_delta,
        "filter_error_type": filter_error_type,
        "filter_error_threshold": filter_error_threshold,
        "projection_pixel_scale": pixel_scale,
        "projection_fov_degrees": projection_fov_degrees(manifest),
        "final_min_tri_angle": final_min_tri_angle,
        "max_point_distance_ratio": max_point_distance_ratio,
        "version": 5,
    }
    # Preserve the fingerprint of existing explicit-normal reconstructions.
    if matrix_free_normal:
        config["matrix_free_normal"] = True
    if (matching_dir / "sift_configuration.json").exists():
        sift_config = json.loads((matching_dir / "sift_configuration.json").read_text())
        if "feature_masks" in sift_config and sift_config["feature_masks"] != mask_identity:
            raise ValueError("Refinement feature masks disagree with the masks used for SIFT")
    if feature_masks is not None:
        config["feature_masks"] = mask_identity
    config_path = output / "refinement_configuration.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError(
            "Refinement configuration differs; use another output directory"
        )
    config_path.write_text(json.dumps(config, indent=2))
    final_dir = output / "sparse"
    report_path = output / "refinement_report.json"
    if report_path.exists() and (final_dir / "images.bin").exists():
        cached_report = json.loads(report_path.read_text())
        if "final_observations" in cached_report:
            reconstruction = pycolmap.Reconstruction(str(final_dir))
            if export_downstream:
                cached_report["downstream_dataset"] = export_downstream_dataset(
                    reconstruction, prepared_dir, output / "downstream"
                )
            report_path.write_text(json.dumps(cached_report, indent=2, default=str))
            return reconstruction, cached_report
    database = pycolmap.Database.open(str(database_path))
    keypoints = [
        np.asarray(database.read_keypoints(r["image_id"]))[:, :2] for r in records
    ]
    database.close()
    seed = build_rig_reconstruction(
        records,
        initial["capture_indices"],
        initial["rig_from_world"],
        initial["back_from_rig"],
        initial["intrinsics"],
        manifest["work_size"],
        keypoints,
    )
    # SIFT remains first after merging. Use its actual counts to audit track sources.
    sift_db = pycolmap.Database.open(str(matching_dir / "database_sift.db"))
    features = [
        {"keypoints": np.asarray(sift_db.read_keypoints(r["image_id"]))}
        for r in records
    ]
    sift_db.close()
    started = time.time()
    report = {
        "database": str(database_path),
        "input_rig": audit_rig(seed),
        "iterations": [],
        "optimize_extrinsics": optimize_extrinsics,
        "matrix_free_normal": matrix_free_normal,
        "pixel_thresholds": {
            "reference_size": 1024,
            "reference_fov_degrees": 110.0,
            "projection_pixel_scale": pixel_scale,
            "triangulation_merge_complete": 15.0 * pixel_scale,
            "final_reprojection": 4.0 * pixel_scale,
            "capture_pose_recovery_acceptance": 4.0 * pixel_scale,
            "capture_pose_recovery_virtual_ransac": 6.0,
            "huber_delta": huber_delta * pixel_scale,
            "final_huber_delta": final_huber_delta * pixel_scale,
            "first_huber_delta": max(4.0, huber_delta) * pixel_scale,
        },
    }
    if feature_masks is not None:
        report["feature_masks"] = mask_identity
    report["zero_feature_captures"] = [
        int(capture) for capture in initial["capture_indices"]
        if not any(len(keypoints[index]) for index, record in enumerate(records)
                   if record["capture_index"] == capture)
    ]
    for outer in range(outer_iterations):
        options = pycolmap.IncrementalPipelineOptions()
        options.num_threads = 16
        options.extract_colors = False
        options.ba_global_max_refinements = 0
        options.ba_refine_sensor_from_rig = False
        options.ba_refine_focal_length = False
        options.ba_refine_principal_point = False
        options.ba_refine_extra_params = False
        options.triangulation.min_angle = tri_min_angle
        options.triangulation.ignore_two_view_tracks = True
        options.triangulation.create_max_angle_error = 4.0 if outer == 0 else 2.0
        options.triangulation.continue_max_angle_error = (
            options.triangulation.create_max_angle_error
        )
        options.triangulation.merge_max_reproj_error = 15.0 * pixel_scale
        options.triangulation.complete_max_reproj_error = 15.0 * pixel_scale
        tri_dir = output / f"triangulated_{outer + 1}"
        tri_dir.mkdir(exist_ok=True)
        reconstruction = pycolmap.triangulate_points(
            deepcopy(seed),
            database_path,
            prepared_dir / "images",
            tri_dir,
            clear_points=True,
            refine_intrinsics=False,
            options=options,
        )
        pose_change = max(
            np.max(
                np.abs(
                    reconstruction.frames[i].rig_from_world.matrix()
                    - seed.frames[i].rig_from_world.matrix()
                )
            )
            for i in seed.frames
        )
        sensor_change = np.max(
            np.abs(
                np.asarray(audit_rig(reconstruction)["back_from_rig"])
                - np.asarray(audit_rig(seed)["back_from_rig"])
            )
        )
        if pose_change > 1e-10 or sensor_change > 1e-10:
            raise ValueError(
                "Triangulation unexpectedly optimized seed poses or rig extrinsics"
            )
        before = summarize_reconstruction(reconstruction)
        recovery = (
            repair_outlying_capture_poses(reconstruction, database_path, pixel_scale)
            if outer == 0
            else {"num_recovered": 0}
        )
        dedup = prune_duplicate_observations(reconstruction)
        selection = run_select_tracks(
            reconstruction, features, min_num_support_abs=select_track_min_support
        )
        if len(reconstruction.points3D) < 50:
            raise ValueError(
                f"Insufficient static rig tracks after triangulation: {len(reconstruction.points3D)}"
            )
        if filter_error_type == "angular":
            angular_errors = summarize_angular_errors_by_track_source(
                reconstruction, features, filter_error_threshold
            )
        else:
            angular_errors = {
                "enabled": False,
                "reason": "only computed when filter_reproj_error_type=angular",
            }
        angular_errors["stage"] = "after_select_before_ba"
        log_angular_errors_by_track_source(
            SimpleNamespace(debug_print=debug_print), outer + 1, angular_errors,
            prefix="[DUALFISH]",
            labels={"s_only": "SIFT-only", "p_only": "LoMa-only"},
            stage=angular_errors["stage"],
        )
        reconstruction, bae = bundle_adjust_rig(
            reconstruction,
            iterations=bae_iterations,
            optimize_extrinsics=optimize_extrinsics,
            matrix_free_normal=matrix_free_normal,
            device=device,
            huber_delta=(
                max(4.0, huber_delta) if outer == 0
                else (final_huber_delta if outer == outer_iterations - 1 else huber_delta)
            ) * pixel_scale,
            residual_pixel_scale=pixel_scale,
        )
        filtering = run_reprojection_filter_with_stats(
            reconstruction,
            filter_error_type,
            effective_filter_threshold * (2.0 if outer < outer_iterations - 1 else 1.0),
        )
        pixel_filter = (
            run_reprojection_filter_with_stats(reconstruction, "pixel", 4.0 * pixel_scale)
            if outer == outer_iterations - 1
            else None
        )
        post_filter_dedup = prune_duplicate_observations(reconstruction)
        final_point_filter = None
        if outer == outer_iterations - 1:
            final_point_filter = filter_final_points(
                reconstruction, min_tri_angle=final_min_tri_angle,
                max_distance_ratio=max_point_distance_ratio,
            )
            report["final_point_filter"] = final_point_filter
            (output / "final_point_filter.json").write_text(
                json.dumps(final_point_filter, indent=2)
            )
            if debug_print:
                angle = final_point_filter["triangulation_angle"]
                distance = final_point_filter["distance"]
                print(
                    f"[DUALFISH] Final point filtering: "
                    f"angle<{final_min_tri_angle:g}deg removed {angle['removed_points']} points / "
                    f"{angle['removed_observations']} observations; "
                    f"distance removed {distance['removed_points']} points / "
                    f"{distance['removed_observations']} observations "
                    f"(D={distance['trajectory_diameter90']}, ratio={max_point_distance_ratio:g}, "
                    f"reason={distance['reason']})",
                    flush=True,
                )
        stats = {
            "outer_iteration": outer + 1,
            "triangulation": before,
            "triangulation_max_pose_change": float(pose_change),
            "triangulation_max_shared_extrinsic_change": float(sensor_change),
            "capture_pose_recovery": recovery,
            "deduplication": dedup,
            "selection": selection,
            "angular_errors_by_track_source": angular_errors,
            "bae": bae,
            "filtering": filtering,
            "post_filter_deduplication": post_filter_dedup,
            "final_pixel_filter": pixel_filter,
            "final_point_filter": final_point_filter,
            "observations": observation_errors(reconstruction),
        }
        report["iterations"].append(stats)
        (output / "refinement_report.json").write_text(
            json.dumps(report, indent=2, default=str)
        )
        stage_dir = output / f"refined_{outer + 1}"
        stage_dir.mkdir(exist_ok=True)
        reconstruction.write(str(stage_dir))
        seed = reconstruction
    final_dir.mkdir(exist_ok=True)
    reconstruction.extract_colors_for_all_images(str(prepared_dir / "images"))
    reconstruction.write(str(final_dir))
    reconstruction.export_PLY(str(output / "points.ply"))
    report["final_rig"] = audit_rig(pycolmap.Reconstruction(str(final_dir)))
    # Color extraction and serialization do not alter geometric observations.
    report["final_observations"] = report["iterations"][-1]["observations"]
    mask_violations = observation_mask_violations(reconstruction, records, mask_paths)
    report["mask_violations"] = mask_violations
    if mask_violations:
        raise ValueError(f"Final tracks include {mask_violations} masked observations")
    report["seconds"] = time.time() - started
    report["output"] = str(final_dir)
    if export_downstream:
        report["downstream_dataset"] = export_downstream_dataset(
            reconstruction, prepared_dir, output / "downstream"
        )
    (output / "refinement_report.json").write_text(
        json.dumps(report, indent=2, default=str)
    )
    return reconstruction, report
