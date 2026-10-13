"""Masked shared-image Sim3 alignment and robust lens extrinsic initialization."""

import numpy as np
from scipy.spatial.transform import Rotation


def recover_front_pose_fragments(front, back, back_from_rig):
    """Use the other synchronized lens for isolated front-trajectory jumps.

    Disagreement alone is insufficient: a run needs a front motion jump at its
    boundary and a locally continuous back trajectory. Long rear drift is kept
    out of the front initialization rather than averaged into both sequences.
    """
    front = to_homogeneous(front)
    rear_based = np.linalg.inv(back_from_rig)[None] @ to_homogeneous(back)
    centers = lambda poses: -np.einsum("nji,nj->ni", poses[:, :3, :3], poses[:, :3, 3])
    fc, bc = centers(front), centers(rear_based)
    fs, bs = (
        np.linalg.norm(np.diff(fc, axis=0), axis=-1),
        np.linalg.norm(np.diff(bc, axis=0), axis=-1),
    )
    disagreement = np.linalg.norm(fc - bc, axis=-1)
    threshold = max(6 * float(np.median(disagreement)), 1e-6)
    bad = np.flatnonzero(disagreement > threshold)
    runs = np.split(bad, np.flatnonzero(np.diff(bad) > 1) + 1)
    result = front.copy()
    recovered, rejected = [], []
    front_limit, back_limit = max(6 * np.median(fs), 1e-6), max(4 * np.median(bs), 1e-6)
    for run in runs:
        if not len(run):
            continue
        edges = [i for i in (int(run[0]) - 1, int(run[-1])) if 0 <= i < len(fs)]
        local_edges = np.arange(max(0, int(run[0]) - 1), min(len(bs), int(run[-1]) + 1))
        if (
            edges
            and max(fs[edges]) > front_limit
            and max(bs[local_edges], default=0) < back_limit
        ):
            result[run] = rear_based[run]
            recovered.extend(run.tolist())
        else:
            rejected.extend(run.tolist())
    return result, {
        "recovered_capture_positions": recovered,
        "rejected_disagreement_positions": rejected,
        "disagreement_threshold_scene_units": threshold,
        "front_jump_limit": float(front_limit),
        "back_local_step_limit": float(back_limit),
        "method": "synchronized_rear_pose_only_for_discontinuous_front_fragments",
    }


def world_point_maps(prediction, indices):
    depth = prediction["depth"][indices]
    if depth.ndim == 4:
        depth = depth[..., 0]
    K = prediction["intrinsic"][indices]
    height, width = depth.shape[-2:]
    yy, xx = np.mgrid[:height, :width]
    local = np.stack(
        [
            (xx[None] - K[:, None, None, 0, 2]) / K[:, None, None, 0, 0] * depth,
            (yy[None] - K[:, None, None, 1, 2]) / K[:, None, None, 1, 1] * depth,
            depth,
        ],
        axis=-1,
    )
    c2w = np.linalg.inv(to_homogeneous(prediction["extrinsic"][indices]))
    return (
        np.einsum("nhwj,nij->nhwi", local, c2w[:, :3, :3]) + c2w[:, None, None, :3, 3]
    )


def to_homogeneous(extrinsics):
    extrinsics = np.asarray(extrinsics)
    if extrinsics.shape[-2:] == (4, 4):
        return extrinsics.copy()
    if extrinsics.shape[-2:] != (3, 4):
        raise ValueError("Expected world-to-camera matrices")
    bottom = np.broadcast_to(np.array([0, 0, 0, 1.0]), (*extrinsics.shape[:-2], 1, 4))
    return np.concatenate([extrinsics, bottom], axis=-2)


def align_shared_images(
    target,
    source,
    target_indices,
    source_indices,
    valid_masks,
    quantile=0.7,
    max_points_per_image=12000,
):
    from ffba.initialization.sim3 import robust_weighted_estimate_sim3

    if len(target_indices) != len(source_indices) or len(valid_masks) != len(
        target_indices
    ):
        raise ValueError("Shared-image alignment indices and masks must correspond")
    A, B = (
        world_point_maps(target, target_indices),
        world_point_maps(source, source_indices),
    )
    ca, cb = target["depth_conf"][target_indices], source["depth_conf"][source_indices]
    target_points, source_points, weights = [], [], []
    rng = np.random.default_rng(42)
    for i, mask in enumerate(valid_masks):
        valid = mask & np.isfinite(A[i]).all(axis=-1) & np.isfinite(B[i]).all(axis=-1)
        valid &= np.isfinite(ca[i]) & np.isfinite(cb[i])
        da = np.asarray(target["depth"][target_indices[i]]).reshape(mask.shape)
        db = np.asarray(source["depth"][source_indices[i]]).reshape(mask.shape)
        valid &= (da > 0) & (db > 0)
        if valid.sum() < 32:
            continue
        # Remove distant/sky depths before confidence statistics and fitting.
        valid &= (da < 10 * np.median(da[valid])) & (db < 10 * np.median(db[valid]))
        if valid.sum() < 32:
            continue
        threshold_a = np.quantile(ca[i][valid], quantile)
        threshold_b = np.quantile(cb[i][valid], quantile)
        valid &= (ca[i] >= max(0.05, threshold_a)) & (cb[i] >= max(0.05, threshold_b))
        ids = np.flatnonzero(valid)
        if len(ids) > max_points_per_image:
            ids = rng.choice(ids, max_points_per_image, replace=False)
        target_points.append(A[i].reshape(-1, 3)[ids])
        source_points.append(B[i].reshape(-1, 3)[ids])
        weights.append(np.sqrt(ca[i].ravel()[ids] * cb[i].ravel()[ids]))
    if not weights or sum(len(w) for w in weights) < 100:
        raise ValueError("Insufficient valid static overlap pixels for Sim3")
    A, B, weights = (
        np.concatenate(target_points),
        np.concatenate(source_points),
        np.concatenate(weights),
    )
    extent = float(np.median(np.linalg.norm(A - np.median(A, axis=0), axis=-1)))
    if not np.isfinite(extent) or extent < 1e-8:
        raise ValueError("Degenerate shared point geometry")
    scale, rotation, translation = robust_weighted_estimate_sim3(
        B, A, weights, delta=max(0.03 * extent, 1e-5), max_iters=10, tol=1e-8
    )
    if not np.isfinite([scale, *rotation.ravel(), *translation]).all() or scale <= 0:
        raise ValueError("Invalid Sim3 fit")
    errors = np.linalg.norm(scale * (B @ rotation.T) + translation - A, axis=-1)
    return {
        "scale": float(scale),
        "rotation": rotation,
        "translation": translation,
        "quality": {
            "num_points": len(errors),
            "median_error": float(np.median(errors)),
            "p90_error": float(np.quantile(errors, 0.9)),
            "extent": extent,
            "normalized_median_error": float(np.median(errors) / extent),
        },
    }


def transform_prediction(prediction, similarity):
    s, R, t = similarity["scale"], similarity["rotation"], similarity["translation"]
    transformed = {
        k: v.copy() if isinstance(v, np.ndarray) else v for k, v in prediction.items()
    }
    extrinsic = np.asarray(prediction["extrinsic"])
    rotations = extrinsic[:, :3, :3] @ R.T
    translations = s * extrinsic[:, :3, 3] - np.einsum("nij,j->ni", rotations, t)
    transformed["extrinsic"] = np.concatenate(
        [rotations, translations[..., None]], axis=-1
    )
    transformed["depth"] = prediction["depth"] * s
    return transformed


def robust_relative_extrinsic(front, back):
    relative = to_homogeneous(back) @ np.linalg.inv(to_homogeneous(front))
    finite = np.isfinite(relative).all(axis=(1, 2))
    if finite.sum() < 3:
        raise ValueError(
            "Need at least three valid synchronized poses for lens extrinsics"
        )
    rotations = Rotation.from_matrix(relative[finite, :3, :3])
    mean = rotations.mean()
    translations = relative[finite, :3, 3]
    inliers = np.ones(len(translations), dtype=bool)
    for _ in range(5):
        rotation_errors = (rotations * mean.inv()).magnitude()
        median_translation = np.median(translations[inliers], axis=0)
        translation_errors = np.linalg.norm(translations - median_translation, axis=-1)
        thresholds = []
        for errors in (rotation_errors, translation_errors):
            median = np.median(errors)
            mad = np.median(np.abs(errors - median))
            thresholds.append(max(median + 3 * 1.4826 * mad, 1e-6))
        inliers = (rotation_errors <= thresholds[0]) & (
            translation_errors <= thresholds[1]
        )
        if inliers.sum() < 3:
            raise ValueError("Synchronized lens poses do not yield a consistent rig")
        mean = rotations[inliers].mean()
    result = np.eye(4)
    result[:3, :3] = mean.as_matrix()
    result[:3, 3] = translations[inliers].mean(axis=0)
    return result, {
        "num_synchronized_poses": len(relative),
        "num_inliers": int(inliers.sum()),
        "inlier_indices": np.flatnonzero(finite)[inliers].tolist(),
        "rotation_error_median_degrees": float(
            np.rad2deg(np.median(rotation_errors[inliers]))
        ),
        "translation_error_median": float(np.median(translation_errors[inliers])),
        "baseline_scene_units": float(np.linalg.norm(result[:3, 3])),
    }
