"""Dual-fisheye adapter preserving physical-lens weighting and report names."""

import numpy as np

from ffba.reconstruction.point_filter import (
    _counts as _counts,
    _removed as _removed,
    filter_final_points as _filter_final_points,
)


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
    """Apply shared final cleanup using one centre per registered physical lens."""
    report = _filter_final_points(
        reconstruction,
        min_tri_angle=min_tri_angle,
        max_distance_ratio=max_distance_ratio,
        camera_centres_fn=_physical_centres,
    )
    distance = report["distance"]
    distance["num_physical_camera_centres"] = distance.pop("num_camera_centres")
    distance["distance_definition"] = (
        "minimum Euclidean distance to any registered physical lens centre"
    )
    if distance["reason"] == "no_registered_camera_centres":
        distance["reason"] = "no_registered_physical_camera_centres"
    return report
