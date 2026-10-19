"""Small CPU bootstrap of the shared physical-lens rotation.

Synchronized overlap bearings constrain rotation approximately: finite lens
separation is ignored here. Translation starts at zero in reconstruction units
and remains available to the subsequent shared-rig bundle adjustment.
"""

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np

from .geometry import calibration_from_dict, project_lens_rays


@dataclass(frozen=True)
class BootstrapOptions:
    sample_captures: int = 8
    nfeatures: int = 4096
    lowe_ratio: float = 0.75
    polar_min_degrees: float = 70.0
    polar_max_degrees: float = 100.0
    ransac_iterations: int = 3000
    ransac_threshold_degrees: float = 1.5
    min_inliers: int = 50
    min_inlier_fraction: float = 0.2
    min_capture_inliers: int = 10
    min_supported_captures: int = 3
    max_median_degrees: float = 0.5
    max_p90_degrees: float = 1.0
    max_capture_rotation_delta_degrees: float = 2.0
    min_second_bearing_moment: float = 0.05
    seed: int = 42


def fit_rotation(first, second):
    """Proper Wahba rotation mapping row bearings as first @ R.T = second."""
    u, _, vt = np.linalg.svd(np.asarray(first).T @ np.asarray(second))
    correction = np.eye(3)
    correction[-1, -1] = np.linalg.det(vt.T @ u.T)
    return vt.T @ correction @ u.T


def rotation_delta_degrees(first, second):
    cosine = (np.trace(np.asarray(first) @ np.asarray(second).T) - 1) / 2
    return float(np.rad2deg(np.arccos(np.clip(cosine, -1, 1))))


def bearing_errors_degrees(first, second, rotation):
    cosine = np.einsum("ij,ij->i", np.asarray(first) @ rotation.T, second)
    return np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))


def _ransac(first, second, options, seed):
    if len(first) < 3:
        return None
    rng = np.random.default_rng(seed)
    best_mask, best_score = None, (-1, -np.inf)
    threshold = options.ransac_threshold_degrees
    for _ in range(options.ransac_iterations):
        ids = rng.choice(len(first), 3, replace=False)
        # Two separated bearing directions are necessary to constrain SO(3).
        if min(np.linalg.svd(first[ids], compute_uv=False)[1],
               np.linalg.svd(second[ids], compute_uv=False)[1]) < 0.05:
            continue
        rotation = fit_rotation(first[ids], second[ids])
        errors = bearing_errors_degrees(first, second, rotation)
        inside = errors < threshold
        score = (int(inside.sum()), -float(np.minimum(errors, threshold).sum()))
        if score > best_score:
            best_mask, best_score = inside, score
    if best_mask is None or best_mask.sum() < 3:
        return None
    inside = best_mask
    for _ in range(5):
        rotation = fit_rotation(first[inside], second[inside])
        errors = bearing_errors_degrees(first, second, rotation)
        updated = errors < threshold
        if updated.sum() < 3:
            return None
        if np.array_equal(updated, inside):
            break
        inside = updated
    # Ensure both the returned residuals and rotation describe the final set.
    rotation = fit_rotation(first[inside], second[inside])
    errors = bearing_errors_degrees(first, second, rotation)
    return rotation, errors < threshold, errors


def estimate_shared_rotation(first, second, capture_ids, sampled_captures, options=None):
    """Fit SO(3), then require distributed support and agreement across times.

    Returns diagnostics even when support is insufficient. These gates establish
    an initialization candidate, not physical extrinsic calibration accuracy.
    """
    options = options or BootstrapOptions()
    first, second = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    captures = np.asarray(capture_ids)
    if (first.ndim != 2 or first.shape[1:] != (3,) or first.shape != second.shape
            or captures.shape != (len(first),) or not np.isfinite(first).all()
            or not np.isfinite(second).all()):
        raise ValueError("Rotation bootstrap requires finite paired Nx3 bearings and capture IDs")
    if len(first) and (np.any(np.linalg.norm(first, axis=1) < 1e-12)
                       or np.any(np.linalg.norm(second, axis=1) < 1e-12)):
        raise ValueError("Rotation bootstrap bearings must have nonzero length")
    if len(first):
        first = first / np.linalg.norm(first, axis=1, keepdims=True)
        second = second / np.linalg.norm(second, axis=1, keepdims=True)
    fit = _ransac(first, second, options, options.seed)
    report = {"status": "insufficient_support", "matches": len(first),
              "sampled_captures": list(map(int, sampled_captures)), "failures": []}
    if fit is None:
        report["failures"] = ["no nondegenerate rotation consensus"]
        return None, np.zeros(len(first), dtype=bool), np.full(len(first), np.inf), report
    rotation, inside, errors = fit
    count = int(inside.sum())
    moments = np.linalg.eigvalsh(first[inside].T @ first[inside] / count)
    report.update(inliers=count, inlier_fraction=float(inside.mean()),
                  inlier_median_degrees=float(np.median(errors[inside])),
                  inlier_p90_degrees=float(np.percentile(errors[inside], 90)),
                  bearing_moment_eigenvalues=moments.tolist(), per_capture=[])
    supported = 0
    for capture in sampled_captures:
        selected = captures == capture
        local_inliers = int(inside[selected].sum())
        row = {"capture_index": int(capture), "matches": int(selected.sum()),
               "global_inliers": local_inliers, "supported": False}
        if local_inliers >= options.min_capture_inliers:
            local = _ransac(first[selected], second[selected], options, options.seed + int(capture) + 1)
            if local is not None:
                local_rotation, local_mask, _ = local
                delta = rotation_delta_degrees(local_rotation, rotation)
                row.update(independent_inliers=int(local_mask.sum()), rotation_delta_degrees=delta)
                row["supported"] = (int(local_mask.sum()) >= options.min_capture_inliers
                                    and delta <= options.max_capture_rotation_delta_degrees)
                supported += int(row["supported"])
        report["per_capture"].append(row)
    # A competing rotation supported by half the sequence must not pass merely
    # because it wins the aggregate RANSAC tie. Require most sampled times.
    required = max(options.min_supported_captures, (3 * len(sampled_captures) + 3) // 4)
    report.update(supported_captures=supported, required_supported_captures=required)
    gates = (
        (count >= options.min_inliers, "too few inlier bearings"),
        (report["inlier_fraction"] >= options.min_inlier_fraction, "low inlier fraction"),
        (report["inlier_median_degrees"] <= options.max_median_degrees, "large median angular residual"),
        (report["inlier_p90_degrees"] <= options.max_p90_degrees, "large tail angular residual"),
        (moments[1] >= options.min_second_bearing_moment, "inliers concentrated in one bearing direction"),
        (supported >= required, "insufficient consistent support across synchronized times"),
    )
    report["failures"] = [reason for accepted, reason in gates if not accepted]
    if not report["failures"]:
        report["status"] = "accepted"
    return rotation, inside, errors, report


def _collect_bearings(prepared, manifest, captures, options):
    Kinv = np.linalg.inv(np.asarray(manifest["work_intrinsics"], dtype=float))
    calibrations = [calibration_from_dict(value) for value in manifest["source_calibrations"]]
    lookup = {(r["capture_index"], r["lens_index"], r["view_name"]): r for r in manifest["images"]}
    views = ("left", "right", "up", "down")
    detector = cv2.SIFT_create(nfeatures=options.nfeatures, contrastThreshold=0.02)
    cv2.setRNGSeed(options.seed)
    matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=96))
    first, second, capture_ids, source_first, source_second = [], [], [], [], []
    feature_stats, pair_stats, seen = [], [], set()
    raw_matches = 0
    for capture in captures:
        features = {}
        for lens in (0, 1):
            for view in views:
                record = lookup[capture, lens, view]
                image = cv2.imread(str(prepared / record["path"]), cv2.IMREAD_GRAYSCALE)
                mask = cv2.imread(str(prepared / record["mask_path"]), cv2.IMREAD_GRAYSCALE)
                if image is None or mask is None or image.shape != mask.shape:
                    raise ValueError(f"Missing image/mask for rig bootstrap: {record.get('path')}")
                view_from_lens = np.asarray(record["view_from_lens"])[:3, :3]
                yy, xx = np.indices(image.shape)
                rays = np.stack((xx + 0.5, yy + 0.5, np.ones_like(xx)), axis=-1) @ Kinv.T @ view_from_lens
                rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
                valid = ((rays[..., 2] < np.cos(np.deg2rad(options.polar_min_degrees)))
                         & (rays[..., 2] > np.cos(np.deg2rad(options.polar_max_degrees))) & (mask > 127))
                keypoints, descriptors = detector.detectAndCompute(image, (valid * 255).astype(np.uint8))
                xy = np.asarray([point.pt for point in keypoints], dtype=float).reshape(-1, 2)
                bearings = np.column_stack((xy + 0.5, np.ones(len(xy)))) @ Kinv.T @ view_from_lens
                bearings /= np.linalg.norm(bearings, axis=1, keepdims=True)
                source_uv, source_valid = project_lens_rays(bearings, calibrations[lens])
                if descriptors is not None:
                    descriptors = descriptors[source_valid]
                features[lens, view] = (bearings[source_valid], source_uv[source_valid], descriptors)
                feature_stats.append({"capture_index": int(capture), "lens_index": lens, "view": view,
                                      "features": int(source_valid.sum())})
        # No nominal 180-degree orientation is assumed when choosing these pairs.
        for av in views:
            for bv in views:
                a, uv_a, ad = features[0, av]
                b, uv_b, bd = features[1, bv]
                matches = []
                if ad is not None and bd is not None and min(len(ad), len(bd)) >= 2:
                    ab, ba = matcher.knnMatch(ad, bd, k=2), matcher.knnMatch(bd, ad, k=2)
                    reverse = {m[0].queryIdx: m[0].trainIdx for m in ba
                               if len(m) == 2 and m[0].distance < options.lowe_ratio * m[1].distance}
                    matches = [m[0] for m in ab if len(m) == 2
                               and m[0].distance < options.lowe_ratio * m[1].distance
                               and reverse.get(m[0].trainIdx) == m[0].queryIdx]
                raw_matches += len(matches)
                pair_stats.append({"capture_index": int(capture), "camera1_view": av,
                                   "camera2_view": bv, "mutual_lowe_matches": len(matches)})
                for match in matches:
                    i, j = match.queryIdx, match.trainIdx
                    key = (int(capture), *np.round(uv_a[i]).astype(int), *np.round(uv_b[j]).astype(int))
                    if key in seen:
                        continue
                    seen.add(key)
                    first.append(a[i]); second.append(b[j]); capture_ids.append(capture)
                    source_first.append(uv_a[i]); source_second.append(uv_b[j])
    arrays = {"camera1_bearings": np.asarray(first).reshape(-1, 3),
              "camera2_bearings": np.asarray(second).reshape(-1, 3),
              "capture_indices": np.asarray(capture_ids, dtype=int),
              "camera1_source_uv": np.asarray(source_first).reshape(-1, 2),
              "camera2_source_uv": np.asarray(source_second).reshape(-1, 2)}
    return arrays, {"raw_matches": raw_matches, "feature_stats": feature_stats, "pair_stats": pair_stats}


def bootstrap_initial_rig(prepared_dir, output_dir, captures, options=None):
    """Return canonical camera2-from-camera1 E=[R,0], or fail with diagnostics."""
    options = options or BootstrapOptions()
    prepared, output = Path(prepared_dir).resolve(), Path(output_dir).resolve()
    manifest = json.loads((prepared / "prepared_manifest.json").read_text())
    captures = list(map(int, captures))
    if len(captures) < 3:
        raise ValueError("Rig bootstrap requires at least three synchronized captures")
    sampled = [captures[i] for i in np.unique(np.linspace(0, len(captures) - 1,
               min(len(captures), options.sample_captures)).round().astype(int))]
    configuration = {"protocol": "synchronized_side_view_sift_wahba_v1",
                     "prepared_fingerprint": manifest["fingerprint"], "captures": sampled,
                     "options": asdict(options), "pixel_convention": "opencv_integer_to_colmap_half"}
    fingerprint = hashlib.sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    cache_path = output / "rig_bootstrap.json"
    if cache_path.exists():
        report = json.loads(cache_path.read_text())
        if report.get("fingerprint") != fingerprint:
            raise ValueError("Rig bootstrap cache differs; use a separate output directory")
    else:
        started = time.time()
        arrays, matching = _collect_bearings(prepared, manifest, sampled, options)
        rotation, inside, errors, quality = estimate_shared_rotation(
            arrays["camera1_bearings"], arrays["camera2_bearings"], arrays["capture_indices"], sampled, options)
        matrix = np.eye(4)
        if rotation is not None:
            matrix[:3, :3] = rotation
        report = {"fingerprint": fingerprint, "configuration": configuration, "quality": quality,
                  "back_from_rig": matrix.tolist() if rotation is not None else None,
                  "matching": matching, "seconds": time.time() - started,
                  "transform_convention": "X_camera2 = R @ X_camera1 + t; rig reference camera1",
                  "translation_source": "zero-baseline initialization approximation; not physical separation",
                  "limitations": "Rotation residuals include finite-baseline parallax and source calibration error."}
        np.savez_compressed(output / "matched_bearings.npz", **arrays, inlier=inside,
                            angular_error_degrees=errors)
        cache_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if report["quality"]["status"] != "accepted":
        reasons = "; ".join(report["quality"]["failures"])
        raise ValueError(f"Shared rig rotation bootstrap has insufficient support ({reasons}); "
                         f"provide dualfisheye.initial_rig_path with a verified camera2-from-camera1 rig. "
                         f"Diagnostics: {cache_path}")
    matrix = np.asarray(report["back_from_rig"], dtype=float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1])
            or not np.allclose(matrix[:3, 3], 0)
            or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-7)
            or not np.isclose(np.linalg.det(matrix[:3, :3]), 1, atol=1e-7)):
        raise ValueError("Invalid cached rig bootstrap transform")
    source = {"method": "sift_shared_rotation_zero_translation", "fingerprint": fingerprint,
              "path": str(cache_path), "sha256": hashlib.sha256(cache_path.read_bytes()).hexdigest(),
              "evidence": report["quality"]}
    return matrix, source
