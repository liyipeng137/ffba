"""Controlled center-view rectification A/B without factory-calibration scoring.

Feature identities and source pixels are frozen before BA. GeoCalib's selected
calibration captures never contribute a held-out track. Both branches receive
the same Pi3X poses, training graph, masks, gauge, and BAE budget; each branch
triangulates its training points using its own pixel-to-ray map.
"""

import json
import shutil
from collections import Counter
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .evaluation import (
    mask_accepts,
    observation_coverage,
    partition_tracks,
    summarize_errors,
    trajectory_diagnostics,
    work_to_source_pixels,
)
from .geometry import calibration_from_dict, pinhole_intrinsics
from .scene import audit_rig


def freeze_center_tracks(seed, source_calibrations, max_tracks=20000, random_seed=42):
    """Select by center support, then randomly freeze; never select by residual."""
    if max_tracks <= 0:
        raise ValueError("max_tracks must be positive")
    eligible = []
    for point_id, point in sorted(seed.points3D.items()):
        elements = [
            element for element in point.track.elements
            if (seed.images[element.image_id].camera_id - 1) % 5 == 0
        ]
        if len({seed.images[e.image_id].frame_id for e in elements}) >= 3:
            eligible.append((int(point_id), elements))
    if len(eligible) > max_tracks:
        selected = np.sort(np.random.default_rng(random_seed).choice(
            len(eligible), max_tracks, replace=False,
        ))
        selected_tracks = [eligible[int(i)] for i in selected]
    else:
        selected_tracks = eligible
    tracks, lens_rows = [], [[], []]
    for point_id, elements in selected_tracks:
        rows = []
        for element in elements:
            image = seed.images[element.image_id]
            lens = (image.camera_id - 1) // 5
            xy = np.asarray(image.points2D[element.point2D_idx].xy).tolist()
            row = {
                "image_name": image.name, "image_id": image.image_id,
                "frame_id": image.frame_id, "lens_index": lens,
                "point2D_idx": element.point2D_idx, "original_work_xy": xy,
            }
            rows.append(row)
            lens_rows[lens].append(row)
        tracks.append({"reference_point_id": point_id, "observations": rows})
    for lens, rows in enumerate(lens_rows):
        if not rows:
            continue
        camera = seed.cameras[lens * 5 + 1]
        f, cx, cy = camera.params
        K = np.array([[f, 0., cx], [0., f, cy], [0., 0., 1.]])
        uv, valid = work_to_source_pixels(
            [row["original_work_xy"] for row in rows], K, "center",
            source_calibrations[lens],
        )
        if not np.asarray(valid).all():
            raise ValueError("Pre-BA center observation has an invalid source-pixel map")
        for row, pixel in zip(rows, uv, strict=True):
            row["source_uv"] = pixel.tolist()
    return tracks, {"eligible_center_tracks": len(eligible), "frozen_tracks": len(tracks)}


def split_calibration_holdout(tracks, capture_indices, random_seed=42):
    """Exclude entire held-out tracks touching a GeoCalib input capture."""
    train, heldout = partition_tracks(tracks, .2, random_seed)
    calibration_frames = {int(index) + 1 for index in capture_indices}
    untouched = [
        track for track in heldout
        if not any(row["frame_id"] in calibration_frames for row in track["observations"])
    ]
    return train, untouched, {
        "train_tracks": len(train), "heldout_before_calibration_exclusion": len(heldout),
        "heldout_after_calibration_exclusion": len(untouched),
        "excluded_heldout_tracks_touching_calibration_captures": len(heldout) - len(untouched),
        "calibration_capture_indices": list(map(int, capture_indices)),
    }


def restrict_center_common_domain(tracks, prepared_dir, candidates, size, fov_degrees):
    """Same mask/domain intersection for both branches, with full loss counts."""
    from .center_rectification import (
        build_center_rectification_maps,
        original_to_rectified_pixels,
    )

    prepared = Path(prepared_dir)
    manifest = json.loads((prepared / "prepared_manifest.json").read_text())
    records = {row["image_name"]: row for row in manifest["images"]}
    by_image = {}
    for track in tracks:
        for row in track["observations"]:
            by_image.setdefault(row["image_name"], []).append(row)
    maps = {
        label: [build_center_rectification_maps(c, size, fov_degrees) for c in calibrations]
        for label, calibrations in candidates.items()
    }
    status, remapped = {}, {}
    reasons = Counter()
    candidate_reasons = {label: Counter() for label in candidates}
    frame_before, frame_after = Counter(), Counter()
    for name, rows in by_image.items():
        record = records[name]
        mask = cv2.imread(str(prepared / record["mask_path"]), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"Missing prepared mask for {name}")
        lens = rows[0]["lens_index"]
        xy = np.asarray([row["original_work_xy"] for row in rows])
        baseline_valid = (
            np.isfinite(xy).all(-1) & (xy >= .5).all(-1)
            & (xy <= manifest["work_size"] - .5).all(-1)
        )
        baseline_mask = mask_accepts(mask, xy)
        baseline_good = baseline_valid & baseline_mask
        common = baseline_good.copy()
        targets = {}
        for label, calibrations in candidates.items():
            target, valid = original_to_rectified_pixels(xy, calibrations[lens], size, fov_degrees)
            map_x, map_y, map_valid = maps[label][lens]
            target_support = cv2.remap(
                (mask > 0).astype(np.float32), map_x, map_y, cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT, borderValue=0,
            )
            target_mask = (map_valid & (target_support >= 1 - 1e-6)).astype(np.uint8) * 255
            candidate_domain = np.asarray(valid, dtype=bool)
            candidate_mask = mask_accepts(target_mask, target)
            candidate_good = candidate_domain & candidate_mask
            common &= candidate_good
            targets[label] = target
            candidate_reasons[label]["invalid_domain"] += int((~candidate_domain).sum())
            candidate_reasons[label]["mask_rejected"] += int((candidate_domain & ~candidate_mask).sum())
            candidate_reasons[label]["invalid_total"] += int((~candidate_good).sum())
        reasons["original_observations"] += len(rows)
        reasons["baseline_invalid_domain"] += int((~baseline_valid).sum())
        reasons["baseline_mask_rejected"] += int((baseline_valid & ~baseline_mask).sum())
        reasons["baseline_invalid_total"] += int((~baseline_good).sum())
        reasons["common_valid_observations_before_track_support"] += int(common.sum())
        for index, (row, good) in enumerate(zip(rows, common, strict=True)):
            identity = row["image_name"], row["point2D_idx"]
            status[identity] = bool(good)
            remapped[identity] = {
                f"{label}_work_xy": target[index].tolist() for label, target in targets.items()
            }
            frame_before[row["frame_id"]] += 1
    retained = []
    for track in tracks:
        rows = [
            {**row, **remapped[row["image_name"], row["point2D_idx"]]}
            for row in track["observations"]
            if status[row["image_name"], row["point2D_idx"]]
        ]
        if len({row["frame_id"] for row in rows}) < 2:
            reasons["tracks_lost_fewer_than_two_common_captures"] += 1
            continue
        retained.append({**track, "observations": rows})
        for row in rows:
            frame_after[row["frame_id"]] += 1
    reasons["original_tracks"] = len(tracks)
    reasons["retained_tracks"] = len(retained)
    reasons["retained_observations"] = sum(len(t["observations"]) for t in retained)
    return retained, {
        **dict(reasons), "selection": "model domain and cached masks only; no residual filtering",
        "candidate_losses_before_common_intersection": {
            label: dict(counts) for label, counts in candidate_reasons.items()
        },
        "per_frame_support_before": dict(sorted(frame_before.items())),
        "per_frame_support_after": dict(sorted(frame_after.items())),
    }


def build_center_training_scene(seed, tracks, variant, output_K, output_size):
    """Fresh training-only XYZ from the same poses, using branch pixel rays."""
    import pycolmap

    scene = deepcopy(seed)
    for point_id in list(scene.points3D):
        scene.delete_point3D(point_id)
    if variant != "original":
        for camera_id in (1, 6):
            camera = scene.cameras[camera_id]
            camera.params = [output_K[0, 0], output_K[0, 2], output_K[1, 2]]
            camera.width = output_size
            camera.height = output_size
    images = {image.name: image for image in scene.images.values()}
    poses = {name: image.cam_from_world().matrix() for name, image in images.items()}
    used = set()
    for reference in tracks:
        A, b = np.zeros((3, 3)), np.zeros(3)
        track = pycolmap.Track()
        for row in reference["observations"]:
            image = images[row["image_name"]]
            identity = row["image_name"], row["point2D_idx"]
            if identity in used:
                raise ValueError("Feature occurs in more than one frozen center track")
            used.add(identity)
            xy = np.asarray(row[f"{variant}_work_xy"])
            image.points2D[row["point2D_idx"]].xy = xy
            f, cx, cy = scene.cameras[image.camera_id].params
            ray = np.r_[(xy - [cx, cy]) / f, 1.]
            pose = poses[image.name]
            direction = pose[:, :3].T @ ray
            direction /= np.linalg.norm(direction)
            center = -pose[:, :3].T @ pose[:, 3]
            projection = np.eye(3) - np.outer(direction, direction)
            A += projection
            b += projection @ center
            track.add_element(image.image_id, row["point2D_idx"])
        if not np.isfinite(A).all() or np.linalg.cond(A) >= 1e12:
            raise ValueError("Common center training graph contains degenerate triangulation")
        scene.add_point3D(np.linalg.solve(A, b), track)
    return scene


def evaluate_center_cross_view(scene, tracks, variant, source_calibrations,
                               baseline_K, calibrations, output_size, fov_degrees):
    """Triangulate first/last captures; score other captures in raw source pixels."""
    from .center_rectification import rectified_to_original_pixels

    images = {image.name: image for image in scene.images.values()}
    poses = {name: image.cam_from_world().matrix() for name, image in images.items()}
    errors, lenses, test_frames, radii, failures = [], [], [], [], Counter()
    frame_ids = sorted(scene.frames)
    quarters = {frame_id: min(3, index * 4 // len(frame_ids)) + 1
                for index, frame_id in enumerate(frame_ids)}
    testable = 0
    for reference in tracks:
        captures = sorted({row["frame_id"] for row in reference["observations"]})
        if len(captures) < 3:
            failures["track_with_fewer_than_three_captures"] += 1
            continue
        support_ids = {captures[0], captures[-1]}
        A, b = np.zeros((3, 3)), np.zeros(3)
        for row in reference["observations"]:
            if row["frame_id"] not in support_ids:
                continue
            image = images[row["image_name"]]
            f, cx, cy = scene.cameras[image.camera_id].params
            ray = np.r_[(np.asarray(row[f"{variant}_work_xy"]) - [cx, cy]) / f, 1.]
            pose = poses[image.name]
            direction = pose[:, :3].T @ ray
            direction /= np.linalg.norm(direction)
            center = -pose[:, :3].T @ pose[:, 3]
            projection = np.eye(3) - np.outer(direction, direction)
            A += projection
            b += projection @ center
        if np.isfinite(A).all() and np.linalg.cond(A) < 1e12:
            xyz = np.linalg.solve(A, b)
        else:
            xyz = np.full(3, np.nan)
            failures["ill_conditioned_support_triangulation"] += 1
        testable += 1
        for row in reference["observations"]:
            if row["frame_id"] in support_ids:
                continue
            image = images[row["image_name"]]
            local = poses[image.name] @ np.r_[xyz, 1.]
            f, cx, cy = scene.cameras[image.camera_id].params
            valid = bool(np.isfinite(local).all() and local[2] > 1e-12)
            predicted_xy = local[:2] / (local[2] if valid else 1.) * f + [cx, cy]
            camera = scene.cameras[image.camera_id]
            valid = valid and bool(
                np.isfinite(predicted_xy).all() and (predicted_xy >= .5).all()
                and (predicted_xy <= [camera.width - .5, camera.height - .5]).all()
            )
            if variant != "original":
                predicted_xy, mapped_valid = rectified_to_original_pixels(
                    predicted_xy, calibrations[row["lens_index"]], output_size, fov_degrees,
                )
                valid = valid and bool(mapped_valid)
            source_uv, mapped_valid = work_to_source_pixels(
                predicted_xy, baseline_K, "center", source_calibrations[row["lens_index"]],
            )
            valid = valid and bool(mapped_valid) and bool(np.isfinite(source_uv).all())
            error = float(np.linalg.norm(source_uv - row["source_uv"])) if valid else np.inf
            if not valid:
                failures["invalid_test_projection_or_nonpositive_depth"] += 1
            errors.append(error)
            lenses.append(row["lens_index"])
            test_frames.append(row["frame_id"])
            calibration = source_calibrations[row["lens_index"]]
            radius = np.linalg.norm(np.asarray(row["source_uv"]) - [calibration.cx, calibration.cy])
            radii.append(radius / calibration.radius)
    values = np.asarray(errors)
    radius_bins = np.searchsorted([.25, .5, .75, 1.], radii, side="right")
    quarter_indices = np.asarray([quarters[frame_id] for frame_id in test_frames])
    return {
        "independent_of_bae": True, "independent_of_geocalib_inputs": True,
        "num_heldout_tracks": len(tracks), "num_testable_tracks": testable,
        "source_pixels": summarize_errors(values), "failure_counts": dict(failures),
        "per_lens": {f"camera{lens + 1}": summarize_errors(values[np.asarray(lenses) == lens])
                     for lens in (0, 1)},
        "per_time_quartile": {f"Q{quarter}": summarize_errors(values[quarter_indices == quarter])
                              for quarter in range(1, 5)},
        "per_source_radius": {
            label: summarize_errors(values[radius_bins == index])
            for index, label in enumerate(("[0,0.25)", "[0.25,0.5)", "[0.5,0.75)", "[0.75,1)", "[1,inf)"))
        },
        "source_coordinate_basis": "fixed original fisheye pixels through the original estimated projection map",
        "factory_calibration_used": False, "residual_based_selection": False,
    }


def export_center_dataset(scene, prepared_dir, output_dir, calibrations=None,
                          output_size=1024, fov_degrees=110.):
    """Export only the two center sensors, with every registered image available."""
    import pycolmap

    from .center_rectification import build_center_rectification_maps
    from .scene import sensor_id

    prepared, output = Path(prepared_dir), Path(output_dir)
    manifest = json.loads((prepared / "prepared_manifest.json").read_text())
    records = {row["image_name"]: row for row in manifest["images"]}
    center = pycolmap.Reconstruction()
    maps = ([build_center_rectification_maps(c, output_size, fov_degrees) for c in calibrations]
            if calibrations is not None else None)
    effective_fractions = [[], []]
    cleared_unlinked_features = 0
    rig = pycolmap.Rig(rig_id=1)
    rig.add_ref_sensor(sensor_id(1))
    rig.add_sensor(sensor_id(6), scene.rigs[1].sensor_from_rig(sensor_id(6)))
    for camera_id in (1, 6):
        center.add_camera(deepcopy(scene.cameras[camera_id]))
    center.add_rig(rig)
    image_rows = []
    center_images = {image.image_id: image for image in scene.images.values()
                     if image.camera_id in (1, 6)}
    for frame_id, original_frame in sorted(scene.frames.items()):
        frame = pycolmap.Frame(frame_id=frame_id, rig_id=1)
        images = sorted((image for image in center_images.values() if image.frame_id == frame_id),
                        key=lambda image: image.camera_id)
        for image in images:
            frame.add_data_id(pycolmap.data_t(sensor_id=sensor_id(image.camera_id), id=image.image_id))
        center.add_frame(frame)
        for original in images:
            image = pycolmap.Image(
                image_id=original.image_id, camera_id=original.camera_id,
                frame_id=frame_id, name=original.name,
            )
            for point in original.points2D:
                # The experiment transports training observations only. Leave
                # no stale original coordinates in corrected exported images.
                linked = point.has_point3D()
                xy = np.asarray(point.xy) if linked else np.zeros(2)
                image.points2D.append(pycolmap.Point2D(xy))
                cleared_unlinked_features += int(not linked)
            center.add_image(image)
        center.frames[frame_id].rig_from_world = original_frame.rig_from_world
        center.register_frame(frame_id)
    for point in scene.points3D.values():
        if any(element.image_id not in center_images for element in point.track.elements):
            raise ValueError("Center training point unexpectedly references another view")
        center.add_point3D(np.asarray(point.xyz), point.track, np.asarray(point.color))
    for image_id, image in sorted(center.images.items()):
        record = records[image.name]
        source_image = prepared / record["path"]
        source_mask = prepared / record["mask_path"]
        target_image = output / "images" / image.name
        target_mask = output / "masks" / f"{image.name}.png"
        target_image.parent.mkdir(parents=True, exist_ok=True)
        target_mask.parent.mkdir(parents=True, exist_ok=True)
        mask = cv2.imread(str(source_mask), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"Missing center mask: {image.name}")
        if calibrations is None:
            shutil.copyfile(source_image, target_image)
            shutil.copyfile(source_mask, target_mask)
            geometric_fraction = 1.
        else:
            pixels = cv2.imread(str(source_image), cv2.IMREAD_COLOR)
            if pixels is None:
                raise ValueError(f"Missing center image: {image.name}")
            map_x, map_y, valid = maps[record["lens_index"]]
            pixels = cv2.remap(
                pixels, map_x, map_y, cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT, borderValue=0,
            )
            support = cv2.remap(
                (mask > 0).astype(np.float32), map_x, map_y, cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT, borderValue=0,
            )
            accepted = valid & (support >= 1 - 1e-6)
            mask = accepted.astype(np.uint8) * 255
            # Person masks exclude observations while retaining the source RGB.
            # Only geometrically unavailable rays create black output pixels.
            pixels[~valid] = 0
            geometric_fraction = float(valid.mean())
            # Pillow avoids a native libpng/zlib collision when a caller has
            # imported the installed PyCOLMAP/Ceres wheels before OpenCV.
            Image.fromarray(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)).save(
                target_image, quality=95,
            )
            Image.fromarray(mask).save(target_mask)
        mask_fraction = float(np.mean(mask > 0))
        effective_fractions[record["lens_index"]].append(mask_fraction)
        f, cx, cy = center.cameras[image.camera_id].params
        w2c = np.vstack([image.cam_from_world().matrix(), [0., 0., 0., 1.]])
        image_rows.append({
            "image_id": image_id, "frame_id": image.frame_id, "camera_id": image.camera_id,
            "image_name": image.name, "path": f"images/{image.name}",
            "mask_path": f"masks/{image.name}.png", "capture_index": image.frame_id - 1,
            "lens_index": record["lens_index"], "K": [[f, 0., cx], [0., f, cy], [0., 0., 1.]],
            "world_to_camera": w2c.tolist(),
            "geometric_valid_output_pixel_fraction": geometric_fraction,
            "effective_masked_output_pixel_fraction": mask_fraction,
        })
    model_dir = output / "sparse"
    model_dir.mkdir(parents=True, exist_ok=True)
    center.write(str(model_dir))
    export = {
        "num_images": len(center.images), "num_masks": len(center.images),
        "num_frames": len(center.frames), "num_cameras": len(center.cameras),
        "num_rigs": len(center.rigs), "num_training_points": len(center.points3D),
        "source_prepared": str(prepared.resolve()), "sparse_model": "sparse",
        "intrinsics_fixed_in_bae": True, "center_radial_calibrations": (
            [camera.to_dict() for camera in calibrations] if calibrations is not None else None
        ),
        "scope": "center-only diagnostic experiment; source-fisheye calibration unchanged",
        "unlinked_point2D_coordinate_policy": "zero placeholders preserve feature indices; only training-linked coordinates are exported",
        "num_unlinked_point2D_placeholders": cleared_unlinked_features,
        "per_lens_output_coverage": {
            f"camera{lens + 1}": {
                "geometric_valid_fraction": float(maps[lens][2].mean()) if maps is not None else 1.,
                "effective_masked_fraction_min": float(np.min(fractions)),
                "effective_masked_fraction_median": float(np.median(fractions)),
                "effective_masked_fraction_mean": float(np.mean(fractions)),
                "num_images": len(fractions),
            } for lens, fractions in enumerate(effective_fractions)
        },
        "images": image_rows,
    }
    (output / "pose_manifest.json").write_text(json.dumps(export, indent=2, allow_nan=False))
    return {key: value for key, value in export.items() if key != "images"}


def evaluate_geocalib_centers(calibration_json, prepared_dir, seed_model, output_dir,
                              max_tracks=20000, bae_iterations=20, device="cuda",
                              center_shift_control=True):
    import pycolmap

    from .bae import bundle_adjust_rig
    from .center_rectification import CenterRadialCalibration

    prepared = Path(prepared_dir)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((prepared / "prepared_manifest.json").read_text())
    paths = [calibration_json] if isinstance(calibration_json, (str, Path)) else calibration_json
    payloads = [json.loads(Path(path).read_text()) for path in paths]
    payload = payloads[0]
    source_calibrations = [calibration_from_dict(c) for c in manifest["source_calibrations"]]
    if any(c.get("model", "equidistant_theta_polynomial") != "equidistant_theta_polynomial"
           for c in manifest["source_calibrations"]):
        raise ValueError("Center A/B must use estimated source preparation, never INSV calibration")
    candidates = {}
    for current in payloads:
        label = current["variant"]
        if label in candidates or label in {"baseline", "original"}:
            raise ValueError("Each rectification variant must have a unique non-baseline label")
        if (current["calibration_capture_indices"] != payload["calibration_capture_indices"]
                or current["working_output"] != payload["working_output"]):
            raise ValueError("Variants must use identical calibration captures and output K/size")
        cameras = []
        for lens in (0, 1):
            fields = current["cameras"][f"camera{lens + 1}"]
            if fields["pixel_convention"] != "integer_centers":
                raise ValueError("GeoCalib camera convention must be explicit integer_centers")
            camera = CenterRadialCalibration.from_dict(fields)
            if camera.width != manifest["work_size"] or camera.height != manifest["work_size"]:
                raise ValueError("GeoCalib camera dimensions differ from the prepared center image")
            cameras.append(camera)
        candidates[label] = cameras
    size = int(payload["working_output"]["size"])
    fov = float(payload["working_output"]["fov_degrees"])
    K = pinhole_intrinsics(size, fov)
    baseline_K = np.asarray(manifest["work_intrinsics"])
    if center_shift_control:
        reference_cameras = next(iter(candidates.values()))
        for cameras in candidates.values():
            if any((a.cx, a.cy) != (b.cx, b.cy)
                   for a, b in zip(cameras, reference_cameras, strict=True)):
                raise ValueError("A shared center-shift control requires identical restored principal points")
        candidates["center_shift_only"] = [
            CenterRadialCalibration(
                width=camera.width, height=camera.height,
                fx=baseline_K[0, 0], fy=baseline_K[1, 1],
                cx=camera.cx, cy=camera.cy, k1=0.,
            ) for camera in reference_cameras
        ]
    seed = pycolmap.Reconstruction(str(seed_model))
    if any(not np.allclose(seed.cameras[camera_id].params,
                           [baseline_K[0, 0], baseline_K[0, 2], baseline_K[1, 2]])
           for camera_id in (1, 6)):
        raise ValueError("Seed center cameras do not match the estimated prepared K")
    tracks, selection = freeze_center_tracks(seed, source_calibrations, max_tracks)
    (output / "frozen_center_source_tracks.json").write_text(json.dumps(tracks))
    train, heldout, split = split_calibration_holdout(tracks, payload["calibration_capture_indices"])
    train, train_domain = restrict_center_common_domain(train, prepared, candidates, size, fov)
    heldout, heldout_domain = restrict_center_common_domain(heldout, prepared, candidates, size, fov)
    for name, selected in (("train", train), ("heldout", heldout)):
        (output / f"common_{name}_source_tracks.json").write_text(json.dumps(selected))
    if not train or not heldout:
        raise ValueError("Insufficient common training or independently held-out center tracks")
    report = {
        "calibration_json": [str(Path(path).resolve()) for path in paths],
        "prepared_dir": str(prepared.resolve()), "seed_model": str(Path(seed_model).resolve()),
        "selection": selection, "split": split,
        "common_training_domain": train_domain, "common_heldout_domain": heldout_domain,
        "protocol": "Center-only fixed feature identities; same pre-BA Pi3X poses; fresh training-only triangulation; same 20-step BAE budget; no residual filtering",
        "source_error_units": "original fisheye pixels", "factory_calibration_used": False,
        "pixel_conventions": {
            "feature_coordinates": "COLMAP half-pixel centers",
            "geocalib_parameters": "integer array centers; add 0.5 to principal point for COLMAP",
            "baseline_K_colmap": baseline_K.tolist(), "rectified_K_colmap": K.tolist(),
            "center_calibrations": {label: [camera.to_dict() for camera in cameras]
                                    for label, cameras in candidates.items()},
            "zero_distortion_identity_note": "An integer-center GeoCalib principal point becomes cx+0.5 in COLMAP; retaining its restored center at k1=0 and original focal is not necessarily identity to the baseline K",
        },
        "center_shift_control": bool(center_shift_control),
        "limitations": "Pre-BA track selection uses the estimated projection; rectification is a center-only approximation, not a shared physical source-fisheye calibration",
        "candidates": {},
    }
    for label, variant in [("baseline", "original"), *[(label, label) for label in candidates]]:
        cameras = candidates[variant] if variant != "original" else next(iter(candidates.values()))
        print(f"{label}: build {len(train)} training tracks", flush=True)
        scene = build_center_training_scene(seed, train, variant, K, size)
        heldout_links = sum(
            scene.images[row["image_id"]].points2D[row["point2D_idx"]].has_point3D()
            for track in heldout for row in track["observations"]
        )
        if heldout_links:
            raise ValueError("Held-out features leaked into training 3D links")
        before = evaluate_center_cross_view(
            scene, heldout, variant, source_calibrations, baseline_K, cameras, size, fov,
        )
        scene, bae = bundle_adjust_rig(
            scene, iterations=bae_iterations, optimize_extrinsics=True,
            device=device, huber_delta=4.,
        )
        model_dir = output / label / "training_model"
        model_dir.mkdir(parents=True, exist_ok=True)
        scene.write(str(model_dir))
        report["candidates"][label] = {
            "training_model": str(model_dir), "bae": bae, "heldout_3d_links": heldout_links,
            "rig": audit_rig(scene), "trajectory": trajectory_diagnostics(scene),
            "coverage": observation_coverage(scene), "heldout_before": before,
            "heldout_after": evaluate_center_cross_view(
                scene, heldout, variant, source_calibrations, baseline_K, cameras, size, fov,
            ),
            "downstream": export_center_dataset(
                scene, prepared, output / label / "downstream",
                cameras if variant != "original" else None, size, fov,
            ),
        }
        (output / "center_source_pixel_evaluation.json").write_text(
            json.dumps(report, indent=2, allow_nan=False)
        )
        print(label, json.dumps(report["candidates"][label]["heldout_after"]["source_pixels"]), flush=True)
        del scene
    return report
