"""Secondary rectification of an already projected center view.

GeoCalib's ``simple_radial`` uses integer array coordinates and Brown k1:
``p_distorted = p_ideal * (1 + k1 * ||p_ideal||**2)``. Its focal length
describes this center image, not the original physical fisheye lens. We keep
the estimated parameters in their native convention and explicitly convert
feature coordinates to/from COLMAP's half-pixel convention.

The inverse below solves the forward equation on its strictly increasing
branch. GeoCalib's first-order approximate inverse is deliberately not used.
"""

from dataclasses import asdict, dataclass

import cv2
import numpy as np

from .geometry import pinhole_intrinsics


@dataclass(frozen=True)
class CenterRadialCalibration:
    """GeoCalib parameters after undoing its input resize/crop transforms."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    k1: float
    pixel_convention: str = "integer_centers"

    def __post_init__(self):
        if (
            isinstance(self.width, bool)
            or isinstance(self.height, bool)
            or int(self.width) != self.width
            or int(self.height) != self.height
            or self.width <= 0
            or self.height <= 0
        ):
            raise ValueError("Center image dimensions must be positive integers")
        values = [self.fx, self.fy, self.cx, self.cy, self.k1]
        if not np.isfinite(values).all() or self.fx <= 0 or self.fy <= 0:
            raise ValueError("Center calibration requires finite values and positive focals")
        if self.pixel_convention != "integer_centers":
            raise ValueError("GeoCalib parameters must use integer_centers")

    @classmethod
    def from_dict(cls, parameters):
        parameters = dict(parameters)
        model = parameters.pop("model", "brown_simple_radial")
        if model not in {"brown_simple_radial", "simple_radial"}:
            raise ValueError(f"Unsupported center rectification model: {model}")
        return cls(**parameters)

    def to_dict(self):
        return {"model": "brown_simple_radial", **asdict(self)}

    @property
    def intrinsics_colmap(self):
        """The same estimated K, expressed at COLMAP half-pixel centers."""
        return np.array(
            [[self.fx, 0, self.cx + 0.5], [0, self.fy, self.cy + 0.5], [0, 0, 1]],
            dtype=np.float64,
        )


def _pixels(xy):
    xy = np.asarray(xy, dtype=np.float64)
    if xy.ndim < 1 or xy.shape[-1] != 2:
        raise ValueError("Pixel coordinates must have shape (..., 2)")
    return xy


def _in_image(xy, width, height):
    return (
        np.isfinite(xy).all(axis=-1)
        & (xy[..., 0] >= 0.5)
        & (xy[..., 0] <= width - 0.5)
        & (xy[..., 1] >= 0.5)
        & (xy[..., 1] <= height - 0.5)
    )


def _invert_radial_radius(distorted_radius, k1):
    """Solve rd = ru + k1*ru**3 on the branch starting at the optical axis."""
    rd = np.asarray(distorted_radius, dtype=np.float64)
    valid = np.isfinite(rd) & (rd >= 0)
    if k1 == 0:
        return np.where(valid, rd, 0), valid
    if k1 < 0:
        turning_radius = np.sqrt(-1 / (3 * k1))
        maximum_distorted_radius = (2 / 3) * turning_radius
        valid &= rd < maximum_distorted_radius * (1 - 1e-12)
        hi = np.full_like(rd, turning_radius)
    else:
        hi = np.where(valid, rd, 0)
    target = np.where(valid, rd, 0)
    lo = np.zeros_like(rd)
    radius = np.minimum(target, hi)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for _ in range(48):
            residual = radius * (1 + k1 * radius**2) - target
            lo = np.where(residual < 0, radius, lo)
            hi = np.where(residual >= 0, radius, hi)
            derivative = 1 + 3 * k1 * radius**2
            proposed = radius - residual / np.where(derivative > 0, derivative, 1)
            inside = np.isfinite(proposed) & (proposed >= lo) & (proposed <= hi)
            radius = np.where(inside, proposed, (lo + hi) / 2)
        residual = radius * (1 + k1 * radius**2) - target
        derivative = 1 + 3 * k1 * radius**2
    valid &= np.isfinite(radius) & (derivative > 1e-10)
    valid &= np.abs(residual) <= 1e-10 * np.maximum(1, target)
    return np.where(valid, radius, 0), valid


def original_to_rectified_pixels(xy, calibration, size=1024, fov_degrees=110.0):
    """Map original center COLMAP pixels to fixed-K rectified COLMAP pixels."""
    xy = _pixels(xy)
    K = pinhole_intrinsics(size, fov_degrees)
    valid = _in_image(xy, calibration.width, calibration.height)
    original_integer = np.where(valid[..., None], xy - 0.5, [calibration.cx, calibration.cy])
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        distorted = (original_integer - [calibration.cx, calibration.cy]) / [
            calibration.fx, calibration.fy
        ]
        rd = np.linalg.norm(distorted, axis=-1)
        ru, invertible = _invert_radial_radius(rd, calibration.k1)
        scale = np.divide(ru, rd, out=np.ones_like(ru), where=rd > 0)
        target = distorted * scale[..., None] * [K[0, 0], K[1, 1]] + K[:2, 2]
    valid &= invertible & _in_image(target, size, size)
    return np.where(valid[..., None], target, np.nan), valid


def rectified_to_original_pixels(xy, calibration, size=1024, fov_degrees=110.0):
    """Map fixed-K rectified COLMAP pixels to original center COLMAP pixels."""
    xy = _pixels(xy)
    K = pinhole_intrinsics(size, fov_degrees)
    valid = _in_image(xy, size, size)
    safe_xy = np.where(valid[..., None], xy, K[:2, 2])
    ideal = (safe_xy - K[:2, 2]) / [K[0, 0], K[1, 1]]
    r2 = np.sum(ideal**2, axis=-1)
    radial = 1 + calibration.k1 * r2
    derivative = 1 + 3 * calibration.k1 * r2
    original = ideal * radial[..., None] * [calibration.fx, calibration.fy]
    original += [calibration.cx + 0.5, calibration.cy + 0.5]
    valid &= (radial > 0) & (derivative > 1e-10)
    valid &= _in_image(original, calibration.width, calibration.height)
    return np.where(valid[..., None], original, np.nan), valid


def build_center_rectification_maps(calibration, size=1024, fov_degrees=110.0):
    """Return OpenCV output-to-input remap arrays and their invertible domain."""
    # pinhole_intrinsics validates the FOV/size before allocating a grid.
    pinhole_intrinsics(size, fov_degrees)
    if int(size) != size:
        raise ValueError("Rectified image size must be an integer")
    yy, xx = np.mgrid[:size, :size]
    xy = np.stack([xx + 0.5, yy + 0.5], axis=-1)
    original, valid = rectified_to_original_pixels(xy, calibration, size, fov_degrees)
    maps = np.where(valid[..., None], original - 0.5, -1).astype(np.float32)
    return maps[..., 0], maps[..., 1], valid


def rectify_center_image(image, mask, calibration, size=1024, fov_degrees=110.0):
    """Warp center image and mask together; exclude masked interpolation taps.

    Returns ``(image, uint8_mask, geometric_valid)``. The output mask is 0/255.
    A pixel remains usable only if every contributing bilinear source sample
    is usable, preventing person/black-border pixels leaking into features.
    Masks affect feature eligibility only; RGB is retained wherever the
    geometric mapping is valid.
    """
    image, mask = np.asarray(image), np.asarray(mask)
    expected = (calibration.height, calibration.width)
    if image.ndim not in (2, 3) or image.shape[:2] != expected:
        raise ValueError("Center image shape does not match its calibration")
    if mask.ndim != 2 or mask.shape != expected:
        raise ValueError("Center mask shape does not match its calibration")
    map_x, map_y, valid = build_center_rectification_maps(calibration, size, fov_degrees)
    rectified = cv2.remap(
        image, map_x, map_y, cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    support = cv2.remap(
        (mask > 0).astype(np.float32), map_x, map_y, cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    accepted = valid & (support >= 1 - 1e-6)
    output_mask = accepted.astype(np.uint8) * 255
    rectified[~valid] = 0
    return rectified, output_mask, valid
