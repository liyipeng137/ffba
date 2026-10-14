"""Compare source-calibration candidates on one independently held-out graph.

GeoCalib's calibration captures are excluded by entire held-out track. INSV is
one candidate projection, never a scoring ground truth. All branches receive
identical pre-BA rig poses, feature identities, masks/domain intersection, and
BAE budget; scoring returns to fixed pixels of the original fisheye images.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ffba.dualfisheye.evaluation import (
    build_fixed_graph_scene,
    evaluate_source_cross_view,
    evaluate_source_observations,
    observation_coverage,
    partition_tracks,
    reference_source_tracks,
    remap_feature_pixels,
    restrict_common_source_domain,
    trajectory_diagnostics,
)
from ffba.dualfisheye.export import export_downstream_dataset
from ffba.dualfisheye.geometry import VIEW_NAMES, calibration_from_dict
from ffba.dualfisheye.scene import audit_rig


def read_calibration_captures(path):
    payload = json.loads(Path(path).read_text())
    if "calibration_capture_indices" in payload:
        values = payload["calibration_capture_indices"]
    else:
        values = payload["protocol"]["calibration_capture_indices"]
    if not values or any(isinstance(v, bool) or int(v) != v or v < 0 for v in values):
        raise ValueError("Calibration captures must be nonempty zero-based nonnegative integers")
    if len(set(values)) != len(values):
        raise ValueError("Calibration capture indices must be unique")
    return list(map(int, values))


def freeze_three_capture_tracks(reference, calibrations, max_points=20000):
    """Filter by capture support before random sampling; never use residuals."""
    if max_points <= 0:
        raise ValueError("max_points must be positive")
    eligible = []
    for point_id, point in sorted(reference.points3D.items()):
        captures = {reference.images[e.image_id].frame_id for e in point.track.elements}
        if len(captures) >= 3:
            eligible.append(int(point_id))
    if len(eligible) > max_points:
        selected = np.sort(np.random.default_rng(42).choice(eligible, max_points, replace=False))
    else:
        selected = eligible
    # The helper reads only these dictionaries; no copying of the large full
    # reconstruction and no geometry optimization occurs during freezing.
    subset = SimpleNamespace(
        points3D={int(i): reference.points3D[int(i)] for i in selected},
        images=reference.images, cameras=reference.cameras,
    )
    tracks = reference_source_tracks(subset, calibrations)
    return tracks, {
        "selection": "pre-BA tracks with at least three distinct captures, then random seed42 sampling",
        "eligible_preba_tracks": len(eligible), "frozen_tracks": len(tracks),
        "cohort_matches_earlier_insv_ab": False,
        "comparison_limit": "This support-filtered cohort differs from earlier INSV A/B; compare only branches in this report",
    }


def exclude_calibration_tracks(tracks, calibration_captures):
    blocked = {int(index) + 1 for index in calibration_captures}
    retained = [track for track in tracks if not any(
        row["frame_id"] in blocked for row in track["observations"]
    )]
    return retained, {
        "heldout_tracks_before_calibration_exclusion": len(tracks),
        "heldout_tracks_after_calibration_exclusion": len(retained),
        "heldout_tracks_excluded_for_calibration_captures": len(tracks) - len(retained),
        "calibration_capture_indices": list(map(int, calibration_captures)),
    }


def assert_same_seed_poses(reference, candidate, tolerance=1e-10):
    if set(reference.frames) != set(candidate.frames):
        raise ValueError("Candidate and reference registered frame identities differ")
    pose_difference = max(float(np.max(np.abs(
        frame.rig_from_world.matrix() - candidate.frames[frame_id].rig_from_world.matrix()
    ))) for frame_id, frame in reference.frames.items())
    rig_difference = float(np.max(np.abs(
        np.asarray(audit_rig(reference)["back_from_rig"])
        - np.asarray(audit_rig(candidate)["back_from_rig"])
    )))
    identities = {(i.image_id, i.name, i.camera_id, i.frame_id) for i in reference.images.values()}
    candidate_identities = {(i.image_id, i.name, i.camera_id, i.frame_id) for i in candidate.images.values()}
    if identities != candidate_identities:
        raise ValueError("Candidate image/feature identity does not match reference")
    if pose_difference > tolerance or rig_difference > tolerance:
        raise ValueError("Candidate seed poses or shared rig extrinsics differ from reference")
    return {"max_rig_pose_difference": pose_difference,
            "max_shared_back_extrinsic_difference": rig_difference,
            "image_identities_equal": True, "tolerance": tolerance}


def heldout_links(scene, tracks):
    return sum(
        scene.images[row["image_id"]].points2D[row["point2D_idx"]].has_point3D()
        for track in tracks for row in track["observations"]
    )


def remap_seed_feature_coordinates(reference, candidate, reference_calibrations,
                                   candidate_calibrations):
    """Transport every feature from reference source pixels, preserving indices.

    Candidate seed coordinates are never used as observations. Out-of-domain
    features receive an explicit (-1,-1) placeholder and retain their index;
    subsequent training construction independently rewrites valid frozen XY.
    No source/factory parameters are fitted or selected here.
    """
    counts = {"num_features": 0, "num_valid_remapped_features": 0,
              "num_invalid_placeholder_features": 0, "per_image": {}}
    for image_id, original in sorted(reference.images.items()):
        target = candidate.images[image_id]
        if len(original.points2D) != len(target.points2D):
            raise ValueError(f"Candidate feature-index length differs: {original.name}")
        if not original.points2D:
            continue
        lens, view = divmod(original.camera_id - 1, 5)
        source_camera = reference.cameras[original.camera_id]
        target_camera = candidate.cameras[target.camera_id]
        if not np.allclose(source_camera.params, target_camera.params, rtol=0, atol=1e-10):
            raise ValueError("Feature remapping requires identical output pinhole K")
        f, cx, cy = source_camera.params
        K = np.array([[f, 0., cx], [0., f, cy], [0., 0., 1.]])
        xy = np.asarray([point.xy for point in original.points2D])
        transported, _, valid = remap_feature_pixels(
            xy, reference_calibrations[lens], candidate_calibrations[lens],
            K, VIEW_NAMES[view], target_camera.width,
        )
        valid &= (np.isfinite(xy).all(-1) & (xy >= .5).all(-1)
                  & (xy <= [source_camera.width - .5, source_camera.height - .5]).all(-1))
        transported = np.where(valid[:, None], transported, [-1., -1.])
        for point, pixel in zip(target.points2D, transported, strict=True):
            point.xy = pixel
        invalid_count = int((~valid).sum())
        valid_count = int(valid.sum())
        counts["num_features"] += len(xy)
        counts["num_valid_remapped_features"] += valid_count
        counts["num_invalid_placeholder_features"] += invalid_count
        counts["per_image"][original.name] = {
            "num_features": len(xy), "valid_remapped": valid_count,
            "invalid_placeholders": invalid_count,
        }
    return {**counts, "invalid_feature_xy": [-1., -1.],
            "source_coordinates": "reference feature XY transported through reference source model",
            "feature_indices_preserved": True, "candidate_seed_xy_used": False}


def prepared_output_coverage(manifest):
    """Describe output footprint loss separately from the shared track graph."""
    groups = {}
    for row in manifest["images"]:
        groups.setdefault((row["lens_index"], row["view_name"]), []).append(row)
    result = {}
    for (lens, view), rows in sorted(groups.items()):
        stats = {"num_images": len(rows)}
        for key in ("projection_valid_fraction", "valid_fraction"):
            values = [row[key] for row in rows if key in row]
            if values:
                stats[key] = {"min": float(np.min(values)), "median": float(np.median(values)),
                              "mean": float(np.mean(values)), "max": float(np.max(values))}
        result[f"camera{lens + 1}/{view}"] = stats
    return result


def evaluate(args):
    import pycolmap

    from ffba.dualfisheye.bae import bundle_adjust_rig

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    reference = pycolmap.Reconstruction(args.reference_model)
    reference_manifest = json.loads((Path(args.reference_prepared) / "prepared_manifest.json").read_text())
    reference_calibrations = [calibration_from_dict(c) for c in reference_manifest["source_calibrations"]]
    captures = read_calibration_captures(args.calibration_captures_json)
    if not {index + 1 for index in captures} <= set(reference.frames):
        raise ValueError("Calibration captures are missing from the registered reference scene")
    if args.tracks:
        frozen = json.loads(Path(args.tracks).read_text())
        selection = {"selection": "explicit existing frozen tracks", "tracks_path": args.tracks,
                     "frozen_tracks": len(frozen), "cohort_matches_earlier_insv_ab": "not assumed"}
    else:
        print("Freezing pre-BA tracks with >=3 captures", flush=True)
        frozen, selection = freeze_three_capture_tracks(reference, reference_calibrations, args.max_points)
    if not frozen:
        raise ValueError("No frozen reference tracks available")
    track_path = output / "frozen_source_tracks.json"
    track_path.write_text(json.dumps(frozen, allow_nan=False))
    train, heldout = partition_tracks(frozen, .2, 42)
    heldout, exclusion = exclude_calibration_tracks(heldout, captures)
    candidates, labels = [], set()
    for argument in args.candidate:
        label, model, prepared = argument.split(":", 2)
        if not label or label in labels or Path(label).name != label or label in {".", ".."}:
            raise ValueError("Candidate labels must be unique plain directory names")
        labels.add(label)
        reconstruction = pycolmap.Reconstruction(model)
        prepared_manifest = json.loads((Path(prepared) / "prepared_manifest.json").read_text())
        candidate = {
            "label": label, "model": model, "prepared_dir": prepared,
            "reconstruction": reconstruction,
            "calibrations": [calibration_from_dict(c) for c in prepared_manifest["source_calibrations"]],
            "seed_audit": assert_same_seed_poses(reference, reconstruction),
            "prepared_output_coverage": prepared_output_coverage(prepared_manifest),
        }
        if prepared_manifest["work_size"] != reference_manifest["work_size"] or not np.allclose(
            prepared_manifest["work_intrinsics"], reference_manifest["work_intrinsics"], rtol=0, atol=1e-10,
        ):
            raise ValueError("Candidates must share the same output pinhole size and K")
        candidate["feature_coordinate_remapping"] = remap_seed_feature_coordinates(
            reference, reconstruction, reference_calibrations, candidate["calibrations"],
        )
        candidates.append(candidate)
    train, train_domain = restrict_common_source_domain(train, candidates)
    heldout, heldout_domain = restrict_common_source_domain(heldout, candidates)
    if not train or not heldout:
        raise ValueError("Insufficient common train or independently held-out tracks")
    for label, tracks in (("train", train), ("heldout", heldout)):
        (output / f"common_{label}_source_tracks.json").write_text(json.dumps(tracks, allow_nan=False))
    report = {
        "reference_model": args.reference_model, "reference_prepared": args.reference_prepared,
        "selection": selection, "heldout_exclusion": exclusion,
        "frozen_track_sha256": hashlib.sha256(track_path.read_bytes()).hexdigest(),
        "common_training_domain": train_domain, "common_heldout_domain": heldout_domain,
        "protocol": {
            "whole_track_split": "80/20 seed42 before any common-domain restriction",
            "seed": "same pre-BA Pi3X poses and shared back extrinsic in every branch",
            "training_xyz": "fresh branch-specific triangulation; no heldout-fitted XYZ reused",
            "bae_iterations": args.bae_iterations, "huber_work_pixels": 4.,
            "scoring": "first/last capture support; middle captures predicted in fixed original fisheye pixels",
            "residual_filtering": False, "factory_calibration_as_truth": False,
            "source_radius_stratification": "existing helper uses each branch principal point/radius; bin membership may differ slightly",
        },
        "candidates": {},
    }
    for candidate in candidates:
        label = candidate["label"]
        print(f"{label}: build {len(train)} tracks / {train_domain['num_common_observations']} observations", flush=True)
        scene = build_fixed_graph_scene(candidate["reconstruction"], train, candidate["calibrations"])
        links_before = heldout_links(scene, heldout)
        if links_before:
            raise ValueError("Held-out features have training 3D links")
        fitting_before = evaluate_source_observations(scene, train, candidate["calibrations"])
        testing_before = evaluate_source_cross_view(
            scene, heldout, candidate["calibrations"], independent_of_bae=True,
        )
        scene, bae = bundle_adjust_rig(
            scene, iterations=args.bae_iterations, optimize_extrinsics=True,
            device=args.device, huber_delta=4.,
        )
        links_after = heldout_links(scene, heldout)
        if links_after:
            raise ValueError("Held-out features leaked during BAE")
        model_output = output / label / "training_model"
        model_output.mkdir(parents=True, exist_ok=True)
        scene.write(str(model_output))
        entry = {
            "input_model": candidate["model"], "prepared": candidate["prepared_dir"],
            "seed_audit": candidate["seed_audit"], "training_model": str(model_output),
            "feature_coordinate_remapping": candidate["feature_coordinate_remapping"],
            "heldout_links_before": links_before, "heldout_links_after": links_after,
            "training_before": fitting_before,
            "training_after": evaluate_source_observations(scene, train, candidate["calibrations"]),
            "heldout_before": testing_before,
            "heldout_after": evaluate_source_cross_view(
                scene, heldout, candidate["calibrations"], independent_of_bae=True,
            ),
            "bae": bae, "rig": audit_rig(scene), "trajectory": trajectory_diagnostics(scene),
            "coverage": observation_coverage(scene, candidate["prepared_dir"]),
            "prepared_output_coverage": candidate["prepared_output_coverage"],
        }
        entry["heldout_after"]["independent_of_geocalib_inputs"] = True
        entry["downstream"] = export_downstream_dataset(
            scene, candidate["prepared_dir"], output / label / "downstream",
        )
        report["candidates"][label] = entry
        (output / "source_calibration_evaluation.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        print(label, json.dumps(entry["heldout_after"]["source_pixels"]), flush=True)
        del scene
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-model", required=True)
    parser.add_argument("--reference-prepared", required=True)
    parser.add_argument("--candidate", action="append", required=True,
                        help="Repeat label:preBA_seed_model:prepared_directory")
    parser.add_argument("--calibration-captures-json", required=True)
    parser.add_argument("--tracks")
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-points", type=int, default=20000)
    parser.add_argument("--bae-iterations", type=int, default=20)
    parser.add_argument("--device", default="cuda")
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
