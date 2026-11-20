"""Iterative LayerV2 diagnostics on shared tracks and aligned camera-Z depth."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from .colmap import depth_key, intrinsics_matrix, qvec2rotmat


_DEFAULTS = {
    "depth_min": .05,
    "depth_max": 50.,
    "min_obs": 3,
    "outlier_rel": .03,
    "sep_ratio": 2.,
    "min_observed": 50,
    "k_sigma": 3.,
    "abs_floor": .07,
    "max_frac": .15,
    "per_round_cap": 10,
    "max_rounds": 20,
}


def _collect_point_observations(cameras, images, points, depth_dir, keys, *,
                                min_obs, depth_min, depth_max):
    """Unproject reciprocal COLMAP observations, loading one work-size map at a time."""
    by_image = defaultdict(list)
    for point_id, point in points.items():
        track = zip(point["track_image_ids"], point["track_p2d_idx"], strict=False)
        for order, (image_id, point2d) in enumerate(track):
            if image_id in images:
                by_image[int(image_id)].append((point_id, order, int(point2d)))

    samples = defaultdict(list)
    for image_id, image in images.items():
        camera = cameras[image["camera_id"]]
        path = depth_dir / (keys[image_id] + ".npy")
        depth = np.load(path, mmap_mode="r", allow_pickle=False)
        if depth.shape != (camera["height"], camera["width"]):
            raise ValueError(f"Aligned depth must match the final COLMAP work grid: {path}")
        height, width = depth.shape
        k_inv = np.linalg.inv(intrinsics_matrix(camera))
        rotation = qvec2rotmat(image["qvec"])
        translation = image["tvec"]
        for point_id, order, point2d in by_image[image_id]:
            if not 0 <= point2d < len(image["xys"]):
                continue
            if int(image["point3D_ids"][point2d]) != int(point_id):
                continue
            xy = image["xys"][point2d]
            if not np.isfinite(xy).all():
                continue
            u, v = map(int, np.floor(xy))
            if not (0 <= u < width and 0 <= v < height):
                continue
            d = float(depth[v, u])
            if not depth_min < d < depth_max:
                continue
            ray = k_inv @ np.array([xy[0], xy[1], 1.])
            world = rotation.T @ (d * ray - translation)
            if np.isfinite(world).all():
                samples[point_id].append((order, image_id, world, d))

    observations = []
    for point_id in points:
        obs = sorted(samples.get(point_id, []), key=lambda sample: sample[0])
        if len(obs) >= min_obs:
            observations.append((np.asarray([x[1] for x in obs], np.int64),
                                 np.asarray([x[2] for x in obs], np.float64),
                                 np.asarray([x[3] for x in obs], np.float64)))
    return observations


def _score_round(point_obs, active, min_obs, outlier_rel, sep_ratio):
    observed = defaultdict(int)
    outliers = defaultdict(int)
    n_points = 0
    for ids, world, depths in point_obs:
        mask = np.asarray([image_id in active for image_id in ids], dtype=bool)
        if int(mask.sum()) < min_obs:
            continue
        ids, world, depths = ids[mask], world[mask], depths[mask]
        n_points += 1
        consensus = np.median(world, axis=0)
        rel = np.linalg.norm(world - consensus, axis=1) / max(float(depths.mean()), 1e-6)
        for image_id in ids.tolist():
            observed[image_id] += 1
        order = np.argsort(rel)[::-1]
        worst, second_worst = float(rel[order[0]]), float(rel[order[1]])
        if worst >= outlier_rel and worst >= sep_ratio * max(second_worst, 1e-9):
            outliers[int(ids[order[0]])] += 1
    return observed, outliers, n_points


def detect_layering(cameras, images, points, depth_dir):
    """Return the LayerV2 exclusion keys and round diagnostics without changing inputs."""
    if not points:
        raise ValueError("Refined model has no points3D anchors")
    params = _DEFAULTS.copy()
    keys = {image_id: depth_key(image["name"]) for image_id, image in images.items()}
    point_obs = _collect_point_observations(cameras, images, points, Path(depth_dir), keys,
                                            min_obs=params["min_obs"],
                                            depth_min=params["depth_min"],
                                            depth_max=params["depth_max"])
    active = set(keys)
    flagged = []
    rounds = []
    cap = int(params["max_frac"] * len(keys))
    stop_reason = "max_rounds"
    for round_id in range(1, params["max_rounds"] + 1):
        observed, outliers, n_points = _score_round(
            point_obs, active, params["min_obs"], params["outlier_rel"], params["sep_ratio"]
        )
        fractions = {i: outliers[i] / observed[i] for i in keys
                     if i in active and observed[i] >= params["min_observed"]}
        info = dict(round=round_id, points_used=n_points, scored_frames=len(fractions),
                    median_frac=None, robust_sigma=None, threshold=None, newly=[])
        rounds.append(info)
        if not fractions:
            stop_reason = "no_scored_frames"
            break

        values = np.asarray(list(fractions.values()))
        median = float(np.median(values))
        sigma = 1.4826 * float(np.median(np.abs(values - median)))
        floor = params["abs_floor"]
        threshold = floor if len(values) < 8 else max(median + params["k_sigma"] * sigma, floor)
        candidates = sorted((i for i, fraction in fractions.items() if fraction > threshold),
                            key=fractions.__getitem__, reverse=True)[:params["per_round_cap"]]
        remaining = cap - len(flagged)
        newly = candidates[:remaining]
        info.update(median_frac=round(median, 5), robust_sigma=round(sigma, 5),
                    threshold=round(threshold, 5),
                    newly=[dict(stem=keys[i], image_id=int(i), outlier_fraction=round(fractions[i], 5),
                                outlier_count=outliers[i], observed=observed[i]) for i in newly])
        flagged.extend(keys[i] for i in newly)
        active.difference_update(newly)
        if not candidates:
            stop_reason = "converged_no_new"
            break
        if len(candidates) > remaining:
            stop_reason = "safety_cap_max_frac"
            break

    return {"flagged_frames": flagged, "num_flagged": len(flagged), "n_frames": len(keys),
            "max_allowed": cap, "params": params, "points_used": len(point_obs),
            "stop_reason": stop_reason, "rounds": rounds}
