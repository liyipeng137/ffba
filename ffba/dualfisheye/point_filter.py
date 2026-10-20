"""Final depth-observability and optional scene-range cleanup for rig outputs."""

from numbers import Real

import numpy as np


def _counts(reconstruction):
    return {
        "points3D": len(reconstruction.points3D),
        "observations": int(reconstruction.compute_num_observations()),
    }


def _removed(before, after):
    return {
        "removed_points": before["points3D"] - after["points3D"],
        "removed_observations": before["observations"] - after["observations"],
    }


def _physical_centres(reconstruction):
    # The ten formal camera IDs are five fixed projections per physical lens.
    # Include registered captures with no surviving tracks: the scale describes
    # the camera trajectory, not the points selected by either filter.
    centres = {}
    for image in sorted(reconstruction.images.values(),
                        key=lambda im: (im.frame_id, im.camera_id, im.image_id)):
        if not image.has_pose:
            continue
        key = (int(image.frame_id), (int(image.camera_id) - 1) // 5)
        if key not in centres:
            centre = np.asarray(image.projection_center(), dtype=np.float64)
            if not np.isfinite(centre).all():
                raise ValueError("Final point filtering requires finite camera centres")
            centres[key] = centre
    return np.asarray(list(centres.values()), dtype=np.float64).reshape(-1, 3)


def filter_final_points(reconstruction, *, min_tri_angle=1.0, max_distance_ratio=10.0):
    """Delete whole tracks after BA, observation filtering and deduplication.

    ``max_distance_ratio=0`` disables range cleanup. Its reference scale is
    ``D = 2 * P90(norm(C - coordinatewise_median(C)))``, calculated once from
    the registered physical lens centres. It is a scene-range heuristic, not
    a test of whether a distant object is real. Camera geometry and retained
    point coordinates/observations are never optimized or reindexed here.
    """
    for name, value in (("min_tri_angle", min_tri_angle),
                        ("max_distance_ratio", max_distance_ratio)):
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
                or not np.isfinite(value) or value < 0):
            raise ValueError(f"{name} must be a finite nonnegative number")
    if min_tri_angle > 90:
        raise ValueError("min_tri_angle must be in [0, 90] degrees")
    min_tri_angle, max_distance_ratio = float(min_tri_angle), float(max_distance_ratio)

    before = _counts(reconstruction)
    angle = {"enabled": min_tri_angle > 0, "min_degrees": float(min_tri_angle),
             "before": before}
    if min_tri_angle > 0 and before["points3D"]:
        import pycolmap

        manager = pycolmap.ObservationManager(reconstruction)
        # Native COLMAP uses the acute angle and requires at least one
        # sufficiently separated pair of actual observing projection centres.
        manager.filter_points3D_with_small_triangulation_angle(
            float(min_tri_angle), set(reconstruction.points3D)
        )
    after_angle = _counts(reconstruction)
    angle.update(after=after_angle, **_removed(before, after_angle))

    distance = {
        "enabled": max_distance_ratio > 0,
        "applied": False,
        "max_distance_ratio": float(max_distance_ratio),
        "scale_definition": "2 * P90(norm(C - coordinatewise_median(C)))",
        "distance_definition": "minimum Euclidean distance to any registered physical lens centre",
        "trajectory_diameter90": None,
        "trajectory_center": None,
        "num_physical_camera_centres": 0,
        "max_distance_scene_units": None,
        "reason": "disabled",
        "before": after_angle,
    }
    if max_distance_ratio > 0:
        centres = _physical_centres(reconstruction)
        distance["num_physical_camera_centres"] = len(centres)
        if not len(centres):
            distance["reason"] = "no_registered_physical_camera_centres"
        else:
            origin = np.median(centres, axis=0)
            radii = np.linalg.norm(centres - origin, axis=1)
            diameter = float(2 * np.quantile(radii, 0.9))
            distance.update(trajectory_center=origin.tolist(), trajectory_diameter90=diameter)
            # A relative tolerance preserves scene-scale equivariance while
            # skipping completely static/common-centre trajectories. Their
            # near-zero range must not erase an otherwise useful scene.
            extent = float(np.max(radii))
            if diameter <= np.finfo(np.float64).eps * extent or diameter == 0:
                distance["reason"] = "degenerate_trajectory_scale"
            elif not np.isfinite(diameter * max_distance_ratio):
                raise ValueError("Final point distance limit is not finite")
            else:
                limit = float(diameter * max_distance_ratio)
                distance.update(applied=True, reason=None, max_distance_scene_units=limit)
                if len(reconstruction.points3D):
                    from scipy.spatial import cKDTree

                    ids = list(reconstruction.points3D)
                    xyz = np.asarray([reconstruction.points3D[i].xyz for i in ids])
                    if not np.isfinite(xyz).all():
                        raise ValueError("Final point filtering requires finite 3D coordinates")
                    nearest = cKDTree(centres).query(xyz)[0]
                    distance["max_nearest_distance_before"] = float(nearest.max())
                    rejected = nearest > limit
                    for point_id, remove in zip(ids, rejected, strict=True):
                        if remove:
                            reconstruction.delete_point3D(point_id)
                    kept = nearest[~rejected]
                    distance["max_nearest_distance_after"] = float(kept.max()) if len(kept) else None
    after = _counts(reconstruction)
    distance.update(after=after, **_removed(after_angle, after))
    return {
        "stage": "after_ba_and_observation_filters",
        "before": before,
        "triangulation_angle": angle,
        "distance": distance,
        "after": after,
        **_removed(before, after),
    }
