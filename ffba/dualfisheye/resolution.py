"""Choose one pinhole sampling density for both physical fisheye lenses.

The source budget is virtual: calibration and remapping always refer to the
native source array. This avoids resizing the source and interpolating twice.
"""

import math

from .geometry import MeiCalibration, pinhole_intrinsics


REFERENCE_SIZE = 1024
REFERENCE_FOV_DEGREES = 110.0
SIZE_ALIGNMENT = 16


def projection_pixel_scale(manifest):
    """Scale reference pixel distances to this manifest's angular density."""
    intrinsics = manifest.get("work_intrinsics")
    if intrinsics is not None:
        focal = float(intrinsics[0][0])
    else:
        focal = float(pinhole_intrinsics(
            manifest.get("work_size", REFERENCE_SIZE),
            manifest.get("work_fov_degrees", REFERENCE_FOV_DEGREES),
        )[0, 0])
    if not math.isfinite(focal) or focal <= 0:
        raise ValueError("Working focal must be finite and positive")
    reference_focal = float(pinhole_intrinsics(REFERENCE_SIZE, REFERENCE_FOV_DEGREES)[0, 0])
    return focal / reference_focal


def projection_fov_degrees(manifest):
    """Return the projected field of view, including for older manifests."""
    if "work_intrinsics" in manifest and "work_size" in manifest:
        focal = float(manifest["work_intrinsics"][0][0])
        if not math.isfinite(focal) or focal <= 0:
            raise ValueError("Working focal must be finite and positive")
        fov = math.degrees(2 * math.atan(manifest["work_size"] / (2 * focal)))
    elif "work_fov_degrees" in manifest:
        fov = float(manifest["work_fov_degrees"])
    else:
        fov = REFERENCE_FOV_DEGREES
    if not math.isfinite(fov) or not 0 < fov < 180:
        raise ValueError("Working FOV must be finite and in (0,180)")
    return fov


def _nonnegative_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def resolve_projection_resolution(
    calibrations,
    *,
    fov_degrees=REFERENCE_FOV_DEGREES,
    source_max_side=0,
    pinhole_size=0,
    pinhole_max_size=2048,
):
    """Return an auditable near-axis one-to-one sampling decision.

    A source angular density of ``f`` pixels/radian requires a square pinhole
    edge of ``2*f*tan(FOV/2)``. The maximum over both lenses and both axes keeps
    one common camera size. For Mei, angular density at the axis is f/(1+xi),
    rather than the focal on the unified sphere plane.

    Automatic sizes round upward to 16 pixels, then respect the exact configured
    cap. Manual sizes are exact and must fit the cap. Zero disables a budget or
    cap, and selects automatic sizing for ``pinhole_size``.
    """
    if len(calibrations) != 2:
        raise ValueError("Exactly two source lens calibrations are required")
    source_max_side = _nonnegative_integer(source_max_side, "source_max_side")
    pinhole_size = _nonnegative_integer(pinhole_size, "pinhole_size")
    pinhole_max_size = _nonnegative_integer(pinhole_max_size, "pinhole_max_size")
    if not math.isfinite(fov_degrees) or not 0 < fov_degrees < 180:
        raise ValueError("pinhole_fov must be finite and in (0,180)")
    if pinhole_size and pinhole_max_size and pinhole_size > pinhole_max_size:
        raise ValueError("pinhole_size exceeds pinhole_max_size")

    sources = []
    maximum_density = 0.0
    for lens_index, calibration in enumerate(calibrations):
        scale = (
            min(1.0, source_max_side / max(calibration.width, calibration.height))
            if source_max_side else 1.0
        )
        denominator = 1 + calibration.xi if isinstance(calibration, MeiCalibration) else 1.0
        native_density = [float(calibration.focal / denominator), float(calibration.focal_y / denominator)]
        if not all(math.isfinite(value) and value > 0 for value in native_density):
            raise ValueError("Source near-axis angular density must be finite and positive")
        density = [value * scale for value in native_density]
        maximum_density = max(maximum_density, *density)
        sources.append({
            "lens_index": lens_index,
            "native_size": [calibration.width, calibration.height],
            "budget_scale": scale,
            "virtual_budget_size": [calibration.width * scale, calibration.height * scale],
            "native_pixels_per_radian": native_density,
            "budget_pixels_per_radian": density,
        })

    raw_size = 2 * maximum_density * math.tan(math.radians(fov_degrees / 2))
    if not math.isfinite(raw_size) or raw_size <= 0:
        raise ValueError("Derived pinhole size must be finite and positive")
    aligned_size = max(SIZE_ALIGNMENT, math.ceil(raw_size / SIZE_ALIGNMENT) * SIZE_ALIGNMENT)
    automatic_limit = pinhole_max_size
    size = pinhole_size or (min(aligned_size, automatic_limit) if automatic_limit else aligned_size)
    focal = float(pinhole_intrinsics(size, fov_degrees)[0, 0])
    reference_focal = float(pinhole_intrinsics(REFERENCE_SIZE, REFERENCE_FOV_DEGREES)[0, 0])
    return {
        "method": "near_axis_one_to_one_v1",
        "size": size,
        "fov_degrees": float(fov_degrees),
        "source_max_side": source_max_side,
        "source_resized": False,
        "pinhole_size": pinhole_size,
        "pinhole_max_size": pinhole_max_size,
        "manual": bool(pinhole_size),
        "sources": sources,
        "maximum_budget_pixels_per_radian": maximum_density,
        "unrounded_auto_size": raw_size,
        "aligned_auto_size": aligned_size,
        "automatic_size_limit": automatic_limit,
        "capped": not bool(pinhole_size) and bool(automatic_limit) and aligned_size > automatic_limit,
        "alignment": SIZE_ALIGNMENT,
        "pinhole_focal_pixels": focal,
        "reference_size": REFERENCE_SIZE,
        "reference_fov_degrees": REFERENCE_FOV_DEGREES,
        "pixel_scale": focal / reference_focal,
    }
