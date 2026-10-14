"""Projection A/B diagnostics on fixed source-pixel identities.

Working pixels change when calibration changes. Preserve each feature's source
pixel and graph index instead. Source-pixel reprojection is the primary metric;
angular errors using factory calibration are conditional auxiliary evidence.
Nothing here establishes physical ground truth or filters large residuals.
"""

import sqlite3
from collections import Counter
from copy import deepcopy
from pathlib import Path

import numpy as np

from .geometry import (
    VIEW_NAMES,
    project_lens_rays,
    source_pixels_to_rays,
    view_rotations,
)


def work_to_source_pixels(xy, intrinsics, view_name, calibration):
    xy = np.asarray(xy, dtype=np.float64)
    K = np.asarray(intrinsics)
    rays = np.concatenate(
        [(xy - K[:2, 2]) / [K[0, 0], K[1, 1]], np.ones((*xy.shape[:-1], 1))],
        axis=-1,
    )
    rays = rays @ view_rotations()[view_name].T
    return project_lens_rays(rays, calibration)


def source_to_work_pixels(uv, intrinsics, view_name, calibration, size):
    K = np.asarray(intrinsics)
    rays, valid = source_pixels_to_rays(uv, calibration, return_valid=True)
    local = rays @ view_rotations()[view_name]
    z = local[..., 2]
    safe_z = np.where(z > 1e-12, z, 1)
    xy = local[..., :2] / safe_z[..., None] * [K[0, 0], K[1, 1]] + K[:2, 2]
    valid = (
        valid & np.isfinite(xy).all(-1) & (z > 1e-12)
        & (xy >= .5).all(-1) & (xy <= size - .5).all(-1)
    )
    return xy, valid


def mask_accepts(mask, xy):
    """The same floor/COLMAP pixel convention used by matching and export."""
    xy = np.asarray(xy)
    finite = np.isfinite(xy).all(-1)
    ij = np.floor(np.where(finite[..., None], xy, 0)).astype(np.int64)
    valid = finite & (ij >= 0).all(-1)
    valid &= (ij[..., 0] < mask.shape[1]) & (ij[..., 1] < mask.shape[0])
    accepted = np.zeros(valid.shape, dtype=bool)
    accepted[valid] = mask[ij[valid, 1], ij[valid, 0]] > 0
    return accepted


def remap_feature_pixels(xy, source_calibration, target_calibration,
                         intrinsics, view_name, size,
                         source_mask=None, target_mask=None):
    uv, valid = work_to_source_pixels(xy, intrinsics, view_name, source_calibration)
    target, target_valid = source_to_work_pixels(
        uv, intrinsics, view_name, target_calibration, size
    )
    valid &= target_valid
    if source_mask is not None:
        valid &= mask_accepts(source_mask, xy)
    if target_mask is not None:
        valid &= mask_accepts(target_mask, target)
    return target, uv, valid


def angular_errors_degrees(predicted_rays, observed_rays):
    predicted, observed = np.asarray(predicted_rays), np.asarray(observed_rays)
    good = np.isfinite(predicted).all(-1) & np.isfinite(observed).all(-1)
    good &= (np.linalg.norm(predicted, axis=-1) > 1e-12)
    good &= (np.linalg.norm(observed, axis=-1) > 1e-12)
    angle = np.full(good.shape, np.inf)
    angle[good] = np.rad2deg(np.arctan2(
        np.linalg.norm(np.cross(predicted[good], observed[good]), axis=-1),
        np.sum(predicted[good] * observed[good], axis=-1),
    ))
    return angle


def summarize_errors(errors, thresholds=(2., 4., 10., 20.)):
    errors = np.asarray(errors, dtype=np.float64).reshape(-1)
    finite = errors[np.isfinite(errors)]

    def all_quantile(q):
        # Nearest order statistic is well-defined even if the tail is infinity.
        if not len(errors):
            return None
        value = np.quantile(errors, q, method="nearest")
        return float(value) if np.isfinite(value) else None

    return {
        "num_observations": len(errors),
        "num_nonfinite": int(len(errors) - len(finite)),
        "median_all": all_quantile(.5),
        "p90_all": all_quantile(.9),
        "p95_all": all_quantile(.95),
        "mean_finite": float(finite.mean()) if len(finite) else None,
        "rmse_finite": float(np.sqrt(np.mean(finite ** 2))) if len(finite) else None,
        "fraction_within_threshold_all": {
            str(threshold): float(np.mean(errors <= threshold)) if len(errors) else None
            for threshold in thresholds
        },
    }


def reference_source_tracks(reconstruction, calibrations, max_points=None, seed=42):
    """Freeze identities from a pre-BA reference; never use final residual cuts."""
    point_ids = np.asarray(sorted(reconstruction.points3D))
    if max_points is not None and len(point_ids) > max_points:
        point_ids = np.sort(np.random.default_rng(seed).choice(
            point_ids, max_points, replace=False
        ))
    rotations = tuple(view_rotations())
    tracks = []
    for point_id in point_ids:
        rows = []
        point = reconstruction.points3D[int(point_id)]
        for element in point.track.elements:
            image = reconstruction.images[element.image_id]
            lens, view = divmod(image.camera_id - 1, 5)
            camera = reconstruction.cameras[image.camera_id]
            f, cx, cy = camera.params
            K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]])
            uv, valid = work_to_source_pixels(
                image.points2D[element.point2D_idx].xy,
                K, rotations[view], calibrations[lens],
            )
            if not valid:
                continue
            rows.append({
                "image_name": image.name, "image_id": image.image_id,
                "frame_id": image.frame_id, "lens_index": lens,
                "point2D_idx": element.point2D_idx, "source_uv": uv.tolist(),
            })
        tracks.append({"reference_point_id": int(point_id), "observations": rows})
    return tracks


def partition_tracks(tracks, holdout_fraction=.2, seed=42):
    if not 0 < holdout_fraction < 1:
        raise ValueError("holdout_fraction must be in (0,1)")
    order = np.random.default_rng(seed).permutation(len(tracks))
    count = int(len(tracks) * holdout_fraction)
    selected = set(order[:count].tolist())
    return ([track for i, track in enumerate(tracks) if i not in selected],
            [track for i, track in enumerate(tracks) if i in selected])


def restrict_common_source_domain(tracks, branches, min_capture_times=2):
    """Restrict a frozen split to every branch's work domain and masks.

    Each branch provides reconstruction, calibrations and prepared_dir. This is
    a geometric/mask intersection only: poses, points and residuals never enter
    selection. Call separately on the existing train and heldout lists; do not
    randomly split again after restriction. Returned source UV and feature IDs
    are unchanged. Keep min_capture_times=2 for heldout to count untestable
    two-capture tracks explicitly, or use 3 and report their removal.
    """
    import json

    import cv2

    if min_capture_times < 2 or not branches:
        raise ValueError("Need at least two capture times and one branch")
    grouped = {}
    for track in tracks:
        for row in track["observations"]:
            grouped.setdefault(row["image_name"], {})[row["point2D_idx"]] = row
    common = {name: np.ones(len(rows), dtype=bool) for name, rows in grouped.items()}
    for branch in branches:
        prepared = Path(branch["prepared_dir"])
        manifest = json.loads((prepared / "prepared_manifest.json").read_text())
        records = {record["image_name"]: record for record in manifest["images"]}
        images = _image_lookup(branch["reconstruction"])
        for name, indexed in grouped.items():
            image, record = images.get(name), records.get(name)
            if image is None or record is None:
                common[name][:] = False
                continue
            rows = list(indexed.values())
            lens, view = divmod(image.camera_id - 1, 5)
            camera = branch["reconstruction"].cameras[image.camera_id]
            f, cx, cy = camera.params
            K = np.array([[f, 0., cx], [0., f, cy], [0., 0., 1.]])
            xy, valid = source_to_work_pixels(
                np.asarray([row["source_uv"] for row in rows]), K,
                VIEW_NAMES[view], branch["calibrations"][lens], camera.width,
            )
            mask = cv2.imread(str(prepared / record["mask_path"]), 0)
            if mask is None:
                raise ValueError(f"Missing common-domain mask: {record['mask_path']}")
            common[name] &= valid & mask_accepts(mask, xy)
    valid_keys = {
        (name, index) for name, indexed in grouped.items()
        for index, valid in zip(indexed, common[name], strict=True) if valid
    }
    result, domain_removed, with_track_removed = [], 0, 0
    tracks_with_removed_observations = 0
    for track in tracks:
        rows = [row for row in track["observations"]
                if (row["image_name"], row["point2D_idx"]) in valid_keys]
        dropped = len(track["observations"]) - len(rows)
        domain_removed += dropped
        tracks_with_removed_observations += int(dropped > 0)
        if len({row["frame_id"] for row in rows}) < min_capture_times:
            with_track_removed += len(rows)
            continue
        result.append({**track, "observations": rows})
    return result, {
        "num_original_tracks": len(tracks), "num_common_tracks": len(result),
        "num_tracks_removed": len(tracks) - len(result),
        "num_tracks_with_domain_or_mask_removal": tracks_with_removed_observations,
        "num_original_observations": sum(len(track["observations"]) for track in tracks),
        "num_common_observations": sum(len(track["observations"]) for track in result),
        "num_observations_removed_by_domain_or_mask": domain_removed,
        "num_remaining_observations_removed_with_short_track": with_track_removed,
        "min_capture_times": min_capture_times, "residual_filter_used": False,
        "split_identities_preserved": True,
    }


def _image_lookup(reconstruction):
    return {image.name: image for image in reconstruction.images.values()}


def _source_ray_cache(tracks, images, calibrations):
    """Invert distortion in image batches instead of once per observation."""
    grouped, result = {}, {}
    for track in tracks:
        for row in track["observations"]:
            grouped.setdefault(row["image_name"], {})[row["point2D_idx"]] = row
    for name, indexed in grouped.items():
        image = images.get(name)
        if image is None:
            continue
        rows = list(indexed.values())
        rays, valid = source_pixels_to_rays(
            np.asarray([row["source_uv"] for row in rows]),
            calibrations[(image.camera_id - 1) // 5], return_valid=True,
        )
        result[name] = {row["point2D_idx"]: (ray, bool(good))
                        for row, ray, good in zip(rows, rays, valid, strict=True)}
    return result


def build_fixed_graph_scene(seed, tracks, calibrations, reuse_seed_points=False):
    """Initialize the exact supplied source graph without geometric pruning.

    The seed supplies poses and fixed work cameras. All existing point links
    are removed; only the supplied (training) tracks enter the scene. Use a
    common domain/mask intersection before calling this for calibration A/B.
    Reject invalid candidates rather than silently giving branches different
    graphs. Images keep feature indices, enabling fixed-observation evaluation.
    For a calibration continuation, reuse_seed_points preserves the optimized
    seed XYZ instead of restarting triangulation. Every training track must map
    consistently to one existing finite seed point. Heldout tracks stay absent.
    """
    import pycolmap

    seed_xyz = {}
    if reuse_seed_points:
        seed_images = _image_lookup(seed)
        for reference in tracks:
            point_ids = set()
            for row in reference["observations"]:
                image = seed_images.get(row["image_name"])
                index = row["point2D_idx"]
                if image is None or index >= len(image.points2D):
                    raise ValueError("Cannot reuse XYZ for a missing seed image/feature")
                point_id = image.points2D[index].point3D_id
                if point_id not in seed.points3D:
                    raise ValueError("Cannot reuse XYZ for an unreconstructed seed feature")
                point_ids.add(point_id)
            if len(point_ids) != 1:
                raise ValueError("Frozen track maps to inconsistent seed 3D point identities")
            xyz = np.asarray(seed.points3D[next(iter(point_ids))].xyz).copy()
            if not np.isfinite(xyz).all():
                raise ValueError("Cannot reuse nonfinite seed XYZ")
            seed_xyz[reference["reference_point_id"]] = xyz
    reconstruction = deepcopy(seed)
    for point_id in list(reconstruction.points3D):
        reconstruction.delete_point3D(point_id)
    images = _image_lookup(reconstruction)
    rays = _source_ray_cache(tracks, images, calibrations)
    poses = {name: image.cam_from_world().matrix() for name, image in images.items()}
    rotations = list(view_rotations().values())
    used = set()
    for reference in tracks:
        A, b = np.zeros((3, 3)), np.zeros(3)
        track = pycolmap.Track()
        capture_ids = set()
        for row in reference["observations"]:
            name, index = row["image_name"], row["point2D_idx"]
            image = images.get(name)
            if image is None or index >= len(image.points2D):
                raise ValueError("Frozen track refers to a missing image/feature")
            if (name, index) in used:
                raise ValueError("A frozen feature occurs in multiple tracks")
            _, view = divmod(image.camera_id - 1, 5)
            ray, valid = rays[name][index]
            f, cx, cy = reconstruction.cameras[image.camera_id].params
            local = rotations[view].T @ ray
            z = local[2]
            xy = local[:2] / (z if z > 1e-12 else 1.) * f + [cx, cy]
            size = reconstruction.cameras[image.camera_id].width
            in_view = (z > 1e-12 and np.isfinite(xy).all()
                       and (xy >= .5).all() and (xy <= size - .5).all())
            if not valid or not in_view:
                raise ValueError("Frozen graph must be restricted to common valid domains")
            image.points2D[index].xy = xy
            if not reuse_seed_points:
                pose = poses[name]
                direction = pose[:, :3].T @ rotations[view].T @ ray
                direction /= np.linalg.norm(direction)
                center = -pose[:, :3].T @ pose[:, 3]
                projection = np.eye(3) - np.outer(direction, direction)
                A += projection
                b += projection @ center
            track.add_element(image.image_id, index)
            used.add((name, index))
            capture_ids.add(row["frame_id"])
        if len(capture_ids) < 2:
            raise ValueError("Frozen track is untriangulable; use a shared valid graph")
        if reuse_seed_points:
            xyz = seed_xyz[reference["reference_point_id"]]
        else:
            if not np.isfinite(A).all() or np.linalg.cond(A) >= 1e12:
                raise ValueError("Frozen track is untriangulable; use a shared valid graph")
            xyz = np.linalg.solve(A, b)
        reconstruction.add_point3D(xyz, track)
    return reconstruction


def evaluate_source_observations(reconstruction, tracks, calibrations,
                                 canonical_calibrations=None):
    """Count missing model observations as failures on the fixed reference set."""
    images = _image_lookup(reconstruction)
    canonical = (_source_ray_cache(tracks, images, canonical_calibrations)
                 if canonical_calibrations is not None else None)
    poses = {name: image.cam_from_world().matrix() for name, image in images.items()}
    rotations = list(view_rotations().values())
    pixels, angles, counts, failures = [], [], Counter(), Counter()
    for track in tracks:
        for row in track["observations"]:
            counts[row["frame_id"]] += 1
            image = images.get(row["image_name"])
            index = row["point2D_idx"]
            if image is None or index >= len(image.points2D):
                pixels.append(np.inf); angles.append(np.inf)
                failures["missing_image_or_feature"] += 1
                continue
            point_id = image.points2D[index].point3D_id
            if point_id not in reconstruction.points3D:
                pixels.append(np.inf); angles.append(np.inf)
                failures["unreconstructed_observation"] += 1
                continue
            lens, view = divmod(image.camera_id - 1, 5)
            xyz = reconstruction.points3D[point_id].xyz
            local = poses[row["image_name"]] @ np.r_[xyz, 1]
            ray = rotations[view] @ local
            prediction, valid = project_lens_rays(ray, calibrations[lens])
            valid = bool(valid and local[2] > 0)
            pixels.append(float(np.linalg.norm(prediction - row["source_uv"]))
                          if valid else np.inf)
            if not valid:
                failures["invalid_projection_or_nonpositive_view_depth"] += 1
            if canonical_calibrations is not None:
                observed, valid_observed = canonical[row["image_name"]][index]
                angle = angular_errors_degrees(ray, observed)
                angles.append(float(angle) if valid_observed and local[2] > 0 else np.inf)
    report = {
        "source_pixels": summarize_errors(pixels),
        "failure_counts": dict(failures),
        "reference_observations_per_frame": dict(sorted(counts.items())),
    }
    if canonical_calibrations is not None:
        report["canonical_factory_angular_degrees"] = summarize_errors(
            angles, thresholds=(.1, .5, 1., 2.)
        )
    return report


def evaluate_source_cross_view(reconstruction, tracks, calibrations,
                              canonical_calibrations=None,
                              independent_of_bae=False):
    """Support first/last captures; test other captures on unchanged identities.

    Set independent_of_bae only when every supplied track was entirely excluded
    from BAE. Otherwise this is cross-view consistency, not independent holdout.
    Triangulation uses this branch's source model; primary error returns to the
    same observed source pixels. No residual- or angle-based rejection is used.
    """
    images = _image_lookup(reconstruction)
    branch_rays = _source_ray_cache(tracks, images, calibrations)
    canonical = (_source_ray_cache(tracks, images, canonical_calibrations)
                 if canonical_calibrations is not None else None)
    poses = {name: image.cam_from_world().matrix() for name, image in images.items()}
    frame_ids = sorted(reconstruction.frames)
    frame_quartiles = {frame_id: f"Q{min(3, index * 4 // len(frame_ids)) + 1}"
                       for index, frame_id in enumerate(frame_ids)}
    radius_calibrations = (canonical_calibrations if canonical_calibrations is not None
                           else calibrations)
    radius_labels = ("[0,0.25)", "[0.25,0.5)", "[0.5,0.75)", "[0.75,1)", "[1,inf)")
    strata = []
    rotations = list(view_rotations().values())
    pixels, angles, counts = [], [], Counter()
    failures, testable = Counter(), 0
    for track in tracks:
        rows = track["observations"]
        captures = sorted({row["frame_id"] for row in rows})
        if len(captures) < 3:
            failures["track_with_fewer_than_three_captures"] += 1
            continue
        support_ids = {captures[0], captures[-1]}
        support = [row for row in rows if row["frame_id"] in support_ids]
        tests = [row for row in rows if row["frame_id"] not in support_ids]
        A, b, support_good = np.zeros((3, 3)), np.zeros(3), True
        for row in support:
            image = images.get(row["image_name"])
            if image is None:
                support_good = False
                continue
            lens, view = divmod(image.camera_id - 1, 5)
            ray, valid = branch_rays[row["image_name"]][row["point2D_idx"]]
            if not valid:
                support_good = False
                continue
            pose = poses[row["image_name"]]
            direction = pose[:, :3].T @ rotations[view].T @ ray
            direction /= np.linalg.norm(direction)
            center = -pose[:, :3].T @ pose[:, 3]
            projection = np.eye(3) - np.outer(direction, direction)
            A += projection
            b += projection @ center
        if support_good and np.isfinite(A).all() and np.linalg.cond(A) < 1e12:
            xyz = np.linalg.solve(A, b)
        else:
            xyz = np.full(3, np.nan)
            failures["invalid_support_or_ill_conditioned_triangulation"] += 1
        testable += 1
        for row in tests:
            counts[row["frame_id"]] += 1
            radius_calibration = radius_calibrations[row["lens_index"]]
            radius = np.linalg.norm(np.asarray(row["source_uv"])
                                    - [radius_calibration.cx, radius_calibration.cy])
            radius /= radius_calibration.radius
            strata.append((f"camera{row['lens_index'] + 1}",
                           frame_quartiles.get(row["frame_id"], "missing_frame"),
                           radius_labels[np.searchsorted([.25, .5, .75, 1.], radius, side="right")]))
            image = images.get(row["image_name"])
            if image is None:
                pixels.append(np.inf); angles.append(np.inf)
                failures["missing_test_image"] += 1
                continue
            lens, view = divmod(image.camera_id - 1, 5)
            local = poses[row["image_name"]] @ np.r_[xyz, 1]
            ray = rotations[view] @ local
            prediction, valid = project_lens_rays(ray, calibrations[lens])
            valid = bool(valid and np.isfinite(local).all() and local[2] > 0)
            pixels.append(float(np.linalg.norm(prediction - row["source_uv"]))
                          if valid else np.inf)
            if not valid:
                failures["invalid_test_projection_or_nonpositive_depth"] += 1
            if canonical_calibrations is not None:
                observed, valid_observed = canonical[row["image_name"]][row["point2D_idx"]]
                angle = angular_errors_degrees(ray, observed)
                angles.append(float(angle) if valid_observed and valid else np.inf)
    report = {
        "independent_of_bae": bool(independent_of_bae),
        "num_reference_tracks": len(tracks), "num_testable_tracks": testable,
        "source_pixels": summarize_errors(pixels),
        "failure_counts": dict(failures),
        "test_observations_per_frame": dict(sorted(counts.items())),
    }
    values = np.asarray(pixels)
    report["stratified_source_pixels"] = {
        group_name: {
            label: summarize_errors(values[np.asarray([row[index] == label for row in strata])])
            for label in sorted({row[index] for row in strata})
        }
        for index, group_name in enumerate(("per_lens", "per_time_quartile", "per_source_radius"))
    }
    report["stratification"] = {
        "time_quartile_basis": "sorted registered frame IDs; grouped by test capture",
        "source_radius_basis": "observed source UV distance/principal-point radius; canonical calibration when supplied",
        "radius_calibration": "canonical" if canonical_calibrations is not None else "branch",
        "residual_based_selection": False,
    }
    if canonical_calibrations is not None:
        report["canonical_factory_angular_degrees"] = summarize_errors(
            angles, thresholds=(.1, .5, 1., 2.)
        )
    return report


def trajectory_diagnostics(reconstruction, jump_factor=6.):
    ids = sorted(reconstruction.frames)
    centers = np.stack([
        -reconstruction.frames[i].rig_from_world.matrix()[:, :3].T
        @ reconstruction.frames[i].rig_from_world.matrix()[:, 3] for i in ids
    ])
    steps = np.linalg.norm(np.diff(centers, axis=0), axis=-1)
    median = float(np.median(steps)) if len(steps) else 0.
    limit = jump_factor * max(median, 1e-12)
    return {
        "num_frames": len(ids), "median_step_scene_units": median,
        "jump_factor": jump_factor,
        "jump_edges": [{"from_frame": ids[i], "to_frame": ids[i + 1],
                        "step_scene_units": float(steps[i])}
                       for i in np.flatnonzero(steps > limit)],
    }


def observation_coverage(reconstruction, prepared_dir=None):
    """Actual retained coverage and mask violations; not a fit-quality claim."""
    import json

    by_frame, by_sensor = Counter(), Counter()
    masked = 0
    records = {}
    if prepared_dir is not None:
        import cv2

        manifest = json.loads(
            (Path(prepared_dir) / "prepared_manifest.json").read_text()
        )
        records = {record["image_name"]: record for record in manifest["images"]}
    for image in reconstruction.images.values():
        xy = np.asarray([point.xy for point in image.points2D
                         if point.has_point3D()]).reshape(-1, 2)
        by_frame[image.frame_id] += len(xy)
        by_sensor[image.camera_id] += len(xy)
        if prepared_dir is not None and len(xy):
            record = records[image.name]
            mask = cv2.imread(str(Path(prepared_dir) / record["mask_path"]), 0)
            if mask is None:
                raise ValueError(f"Missing observation mask: {record['mask_path']}")
            masked += int((~mask_accepts(mask, xy)).sum())
    counts = [by_frame[frame_id] for frame_id in reconstruction.frames]
    return {
        "num_points": len(reconstruction.points3D),
        "num_observations": int(sum(by_frame.values())),
        "min_observations_per_frame": min(counts) if counts else 0,
        "median_observations_per_frame": float(np.median(counts)) if counts else 0.,
        "observations_per_frame": dict(sorted(by_frame.items())),
        "observations_per_sensor": dict(sorted(by_sensor.items())),
        "masked_or_outside_observations": masked if prepared_dir is not None else None,
    }


def remap_verified_databases(input_database, rough_output, target_output,
                            records, source_calibrations, target_calibrations,
                            intrinsics, size, source_prepared, target_prepared):
    """Make graph-controlled paired DBs with shared mask/domain intersection.

    Descriptor and feature indices stay unchanged; only target xy coordinates
    move. Old inlier-match topology is reused in both branches. F/E/H and relative
    poses are cleared, so old-coordinate epipolar estimates cannot masquerade as
    new verification. These DBs are for registered-pose triangulation only.
    """
    import cv2

    input_database = Path(input_database).resolve()
    outputs = [Path(rough_output).resolve(), Path(target_output).resolve()]
    if len({input_database, *outputs}) != 3:
        raise ValueError("Input and both outputs must be distinct")
    if any(path.exists() for path in outputs):
        raise FileExistsError("Use new paired database output paths")
    source = sqlite3.connect(f"file:{input_database}?mode=ro", uri=True)
    destinations = []
    try:
        for path in outputs:
            path.parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(path)
            source.backup(connection)
            destinations.append(connection)
        validity, stats = {}, Counter()
        for record in records:
            image_id = int(record["image_id"])
            row = source.execute(
                "SELECT rows,cols,data FROM keypoints WHERE image_id=?", (image_id,)
            ).fetchone()
            if row is None:
                raise ValueError(f"No keypoints for image {image_id}")
            keypoints = (np.frombuffer(row[2], np.float32).reshape(row[:2]).copy()
                         if row[0] else np.empty(row[:2], dtype=np.float32))
            old_mask = cv2.imread(str(Path(source_prepared) / record["mask_path"]), 0)
            new_mask = cv2.imread(str(Path(target_prepared) / record["mask_path"]), 0)
            if old_mask is None or new_mask is None:
                raise ValueError(f"Missing common-domain masks for image {image_id}")
            lens = record["lens_index"]
            new_xy, _, valid = remap_feature_pixels(
                keypoints[:, :2], source_calibrations[lens], target_calibrations[lens],
                intrinsics, record["view_name"], size, old_mask, new_mask,
            )
            validity[image_id] = valid
            keypoints[valid, :2] = new_xy[valid]
            destinations[1].execute("UPDATE keypoints SET data=? WHERE image_id=?",
                                    (keypoints.tobytes(), image_id))
            stats["features_total"] += len(valid)
            stats["features_common_valid"] += int(valid.sum())
        for table in ("matches", "two_view_geometries"):
            for pair_id, rows, cols, blob in source.execute(
                    f"SELECT pair_id,rows,cols,data FROM {table}"):
                left, right = divmod(pair_id, 2147483647)
                matches = (np.frombuffer(blob, np.uint32).reshape(rows, cols)
                           if rows else np.empty((0, cols), dtype=np.uint32))
                valid = validity[left][matches[:, 0]] & validity[right][matches[:, 1]]
                kept = matches[valid].copy()
                for connection in destinations:
                    connection.execute(
                        f"UPDATE {table} SET rows=?,data=? WHERE pair_id=?",
                        (len(kept), kept.tobytes(), pair_id),
                    )
                stats[f"{table}_original_correspondences"] += len(matches)
                stats[f"{table}_common_correspondences"] += len(kept)
        for connection in destinations:
            connection.execute(
                "UPDATE two_view_geometries SET F=NULL,E=NULL,H=NULL,qvec=NULL,tvec=NULL"
            )
            connection.commit()
    finally:
        source.close()
        for connection in destinations:
            connection.close()
    return {"input": str(input_database), "rough_database": str(outputs[0]),
            "target_database": str(outputs[1]), "counts": dict(stats),
            "verified_graph_reused": True, "old_epipolar_matrices_cleared": True,
            "intended_use": "registered-pose triangulation; no new feature matching"}
