"""Fit shared source focal lengths while keeping source pixels and geometry fixed.

This is one outer-loop calibration step, not a change to the working camera K.
Its candidate needs image/feature reprojection followed by pinhole rig BAE before
the final images and poses can be exported together.
"""

from collections import Counter
from dataclasses import replace

import numpy as np
from scipy.optimize import least_squares

from .evaluation import evaluate_source_cross_view, partition_tracks, summarize_errors
from .geometry import project_lens_rays, view_rotations


def _fixed_observations(reconstruction, tracks, calibrations):
    images = {image.name: image for image in reconstruction.images.values()}
    poses = {name: image.cam_from_world().matrix() for name, image in images.items()}
    rotations = list(view_rotations().values())
    factors, observed, lenses, track_indices, eligible = [], [], [], [], []
    failures = Counter()
    for track_index, track in enumerate(tracks):
        for row in track["observations"]:
            lens = int(row["lens_index"])
            if not 0 <= lens < len(calibrations):
                raise ValueError("Frozen source observation has invalid lens index")
            calibration = calibrations[lens]
            uv = np.asarray(row["source_uv"], dtype=np.float64)
            if uv.shape != (2,):
                raise ValueError("Frozen source_uv must contain two pixel coordinates")
            factor, good, reason = np.zeros(2), False, None
            image = images.get(row["image_name"])
            index = int(row["point2D_idx"])
            if image is None or index < 0 or index >= len(image.points2D):
                reason = "missing_image_or_feature"
            elif not np.isfinite(uv).all():
                reason = "nonfinite_source_observation"
            elif (image.camera_id - 1) // 5 != lens:
                raise ValueError("Frozen source lens index differs from model camera")
            else:
                point_id = image.points2D[index].point3D_id
                if point_id not in reconstruction.points3D:
                    reason = "unreconstructed_observation"
                else:
                    xyz = reconstruction.points3D[point_id].xyz
                    local = poses[image.name] @ np.r_[xyz, 1.0]
                    _, view = divmod(image.camera_id - 1, 5)
                    ray = rotations[view] @ local
                    theta = np.arctan2(np.linalg.norm(ray[:2]), ray[2])
                    if (
                        not np.isfinite(ray).all()
                        or np.linalg.norm(ray) <= 1e-12
                        or local[2] <= 1e-12
                        or theta > np.deg2rad(calibration.fov_degrees / 2)
                    ):
                        reason = "invalid_ray_or_nonpositive_work_depth"
                    else:
                        pixel, _ = project_lens_rays(ray, calibration)
                        factor = (pixel - [calibration.cx, calibration.cy]) / [
                            calibration.focal,
                            calibration.focal_y,
                        ]
                        good = np.isfinite(factor).all()
                        if not good:
                            reason = "nonfinite_source_projection"
            if reason:
                failures[reason] += 1
            factors.append(factor)
            observed.append(uv)
            lenses.append(lens)
            track_indices.append(track_index)
            eligible.append(good)
    return {
        "factors": np.asarray(factors, dtype=float).reshape(-1, 2),
        "observed": np.asarray(observed, dtype=float).reshape(-1, 2),
        "lenses": np.asarray(lenses, dtype=int),
        "track_indices": np.asarray(track_indices, dtype=int),
        "eligible": np.asarray(eligible, dtype=bool),
        "structural_failure_counts": dict(failures),
    }


def _errors(observations, calibrations, subset):
    result = np.full(len(observations["lenses"]), np.inf)
    for lens, calibration in enumerate(calibrations):
        rows = (observations["lenses"] == lens) & observations["eligible"]
        predicted = observations["factors"][rows] * [
            calibration.focal,
            calibration.focal_y,
        ] + [calibration.cx, calibration.cy]
        in_frame = (
            np.isfinite(predicted).all(-1)
            & (predicted[:, 0] >= 1)
            & (predicted[:, 0] <= calibration.width - 2)
            & (predicted[:, 1] >= 1)
            & (predicted[:, 1] <= calibration.height - 2)
            & (
                np.linalg.norm(predicted - [calibration.cx, calibration.cy], axis=-1)
                <= calibration.radius
            )
        )
        errors = np.linalg.norm(predicted - observations["observed"][rows], axis=-1)
        result[rows] = np.where(in_frame, errors, np.inf)
    return summarize_errors(result[subset])


def _huber_cost(residual, delta):
    absolute = np.abs(residual)
    return float(
        np.where(
            absolute <= delta, 0.5 * residual**2, delta * (absolute - 0.5 * delta)
        ).sum()
    )


def refine_source_intrinsics(
    reconstruction,
    frozen_tracks,
    calibrations,
    holdout_fraction=0.2,
    seed=42,
    focal_ratio_bounds=(0.7, 1.3),
    huber_delta=3.0,
    max_iterations=100,
    training_tracks=None,
    heldout_tracks=None,
    heldout_independent_of_bae=False,
):
    """Return (candidate_calibrations, report); never mutate model or source UV.

    Entire tracks are withheld from this focal fit. Their model points/poses may
    have previously trained on those tracks; this is not independent BAE holdout.
    Projection eligibility is determined once from finite geometry and the lens
    angular domain, with no residual-based selection. Missing observations remain
    failures in all reported denominators. The candidate is not auto-accepted.
    """
    if len(calibrations) != 2 or huber_delta <= 0 or max_iterations <= 0:
        raise ValueError("Need two lenses, frozen tracks, and positive solver settings")
    lower, upper = focal_ratio_bounds
    if not (0 < lower < 1 < upper):
        raise ValueError("Focal ratio bounds must enclose one and be positive")
    if training_tracks is not None or heldout_tracks is not None:
        if training_tracks is None or heldout_tracks is None:
            raise ValueError("Provide both explicit training and heldout tracks")
        train, heldout = list(training_tracks), list(heldout_tracks)
        partition_method = "explicit whole-track sets; no additional split"
    else:
        if not frozen_tracks:
            raise ValueError("Need frozen tracks or explicit training/heldout sets")
        train, heldout = partition_tracks(frozen_tracks, holdout_fraction, seed)
        partition_method = "seeded whole-track split"
    if not train or not heldout:
        raise ValueError("Need at least one training and one heldout track")

    def identity(track):
        if "reference_point_id" in track:
            return ("point", track["reference_point_id"])
        return tuple(
            sorted((r["image_name"], r["point2D_idx"]) for r in track["observations"])
        )

    if {identity(t) for t in train} & {identity(t) for t in heldout}:
        raise ValueError("Training and heldout track identities overlap")
    frozen_tracks = train + heldout
    observations = _fixed_observations(reconstruction, frozen_tracks, calibrations)
    test_mask = observations["track_indices"] >= len(train)
    train_mask = ~test_mask
    candidates, lens_reports = [], []
    for lens, calibration in enumerate(calibrations):
        selected = (
            train_mask & observations["eligible"] & (observations["lenses"] == lens)
        )
        factor = observations["factors"][selected]
        offset = observations["observed"][selected] - [calibration.cx, calibration.cy]
        initial = np.array([calibration.focal, calibration.focal_y])
        observable = np.sum(factor**2, axis=0) > 1e-8
        active = np.flatnonzero(observable)

        def residual(
            parameters, active=active, factor=factor, initial=initial, offset=offset
        ):
            scale = np.ones(2)
            scale[active] = np.exp(parameters)
            return (factor * (initial * scale) - offset).reshape(-1)

        def jacobian(parameters, active=active, factor=factor, initial=initial):
            scale = np.ones(2)
            scale[active] = np.exp(parameters)
            output = np.zeros((len(factor), 2, len(active)))
            for column, axis in enumerate(active):
                output[:, axis, column] = factor[:, axis] * initial[axis] * scale[axis]
            return output.reshape(-1, len(active))

        initial_cost = _huber_cost(residual(np.zeros(len(active))), huber_delta)
        scale = np.ones(2)
        fit = None
        if len(factor) >= 6 and len(active):
            fit = least_squares(
                residual,
                np.zeros(len(active)),
                jac=jacobian,
                bounds=(np.log(lower), np.log(upper)),
                loss="huber",
                f_scale=huber_delta,
                max_nfev=max_iterations,
            )
            scale[active] = np.exp(fit.x)
        candidate = replace(
            calibration,
            focal_pixels=float(initial[0] * scale[0]),
            focal_y_pixels=float(initial[1] * scale[1]),
        )
        candidates.append(candidate)
        lens_reports.append(
            {
                "lens_index": lens,
                "model": calibration.to_dict()["model"],
                "optimized_variables": (
                    [axis for axis, good in zip(("fx", "fy"), observable) if good]
                    if fit is not None
                    else []
                ),
                "num_training_eligible_observations": int(selected.sum()),
                "num_heldout_observations": int(
                    (test_mask & (observations["lenses"] == lens)).sum()
                ),
                "initial_focal_pixels": initial.tolist(),
                "candidate_focal_pixels": (initial * scale).tolist(),
                "candidate_over_initial_ratio": scale.tolist(),
                "deviation_percent": ((scale - 1) * 100).tolist(),
                "ratio_at_bound": bool(
                    np.any(np.isclose(scale, lower, atol=1e-6))
                    or np.any(np.isclose(scale, upper, atol=1e-6))
                ),
                "initial_huber_cost": initial_cost,
                "candidate_huber_cost": float(fit.cost)
                if fit is not None
                else initial_cost,
                "solver_success": bool(fit.success) if fit is not None else False,
                "solver_message": str(fit.message)
                if fit is not None
                else "Insufficient observable training data",
                "function_evaluations": int(fit.nfev) if fit is not None else 0,
                "training_before": _errors(
                    observations,
                    calibrations,
                    train_mask & (observations["lenses"] == lens),
                ),
                "training_after": _errors(
                    observations,
                    candidates + list(calibrations[len(candidates) :]),
                    train_mask & (observations["lenses"] == lens),
                ),
            }
        )
    report = {
        "method": "Shared per-lens fx/fy, fixed poses/3D points/xi/distortion/principal point; robust source-pixel fit",
        "source_observations_frozen": True,
        "num_reference_tracks": len(frozen_tracks),
        "num_training_tracks": len(train),
        "num_heldout_tracks": len(heldout),
        "holdout_fraction": len(heldout) / len(frozen_tracks),
        "seed": seed,
        "partition_method": partition_method,
        "holdout_limit": (
            "Caller declares heldout tracks never entered prior BAE; support triangulation uses fixed poses only"
            if heldout_independent_of_bae
            else "Heldout only from this intrinsic fit; prior point/pose optimization may have seen these tracks"
        ),
        "selection": "Fixed geometric eligibility only; no residual filtering and no holdout-based candidate selection",
        "structural_failure_counts": observations["structural_failure_counts"],
        "focal_ratio_bounds": list(focal_ratio_bounds),
        "huber_delta_source_pixels": huber_delta,
        "initial_calibrations": [c.to_dict() for c in calibrations],
        "candidate_calibrations": [c.to_dict() for c in candidates],
        "lenses": lens_reports,
        "training_before": _errors(observations, calibrations, train_mask),
        "training_after": _errors(observations, candidates, train_mask),
        "heldout_before": _errors(observations, calibrations, test_mask),
        "heldout_after": _errors(observations, candidates, test_mask),
        "heldout_cross_view_before": evaluate_source_cross_view(
            reconstruction,
            heldout,
            calibrations,
            independent_of_bae=heldout_independent_of_bae,
        ),
        "heldout_cross_view_after": evaluate_source_cross_view(
            reconstruction,
            heldout,
            candidates,
            independent_of_bae=heldout_independent_of_bae,
        ),
        "accepted_for_export": False,
        "requires_reprojection_and_pinhole_bae": True,
        "limit": "Fixed geometry may absorb intrinsic errors; this conditional fit alone cannot establish reconstruction improvement or factory accuracy",
    }
    return candidates, report
