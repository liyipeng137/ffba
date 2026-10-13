"""Explicit OpenCV lens/view geometry; source arrays use integer pixel centres.

Working camera pixels use COLMAP's half-pixel centres. A remap array index (x,y)
corresponds to working image coordinates (x+0.5,y+0.5).
"""

from dataclasses import asdict, dataclass

import numpy as np

VIEW_NAMES = ("center", "left", "right", "up", "down")


@dataclass(frozen=True)
class FisheyeCalibration:
    width: int
    height: int
    cx: float
    cy: float
    radius: float
    fov_degrees: float = 200.0
    distortion: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    focal_pixels: float | None = None
    focal_y_pixels: float | None = None

    def __post_init__(self):
        values = [self.cx, self.cy, self.radius, self.fov_degrees, *self.distortion]
        if not np.isfinite(values).all() or min(self.width, self.height) <= 0:
            raise ValueError("Invalid fisheye calibration")
        if self.radius <= 0 or not 0 < self.fov_degrees < 360:
            raise ValueError("Fisheye radius must be positive and FOV in (0,360)")
        if self.focal_pixels is not None and (
            not np.isfinite(self.focal_pixels) or self.focal_pixels <= 0
        ):
            raise ValueError("Fisheye focal_pixels must be positive")
        if self.focal_y_pixels is not None and (
            not np.isfinite(self.focal_y_pixels) or self.focal_y_pixels <= 0
        ):
            raise ValueError("Fisheye focal_y_pixels must be positive")
        theta = np.linspace(0, np.deg2rad(self.fov_degrees / 2), 1000)
        if np.any(np.diff(self.distort_theta(theta)) <= 0):
            raise ValueError("Fisheye radial mapping must be monotonic")

    def distort_theta(self, theta):
        theta2 = np.asarray(theta) ** 2
        k1, k2, k3, k4 = self.distortion
        return theta * (1 + theta2 * (k1 + theta2 * (k2 + theta2 * (k3 + theta2 * k4))))

    @property
    def focal(self):
        if self.focal_pixels is not None:
            return self.focal_pixels
        return self.radius / self.distort_theta(np.deg2rad(self.fov_degrees / 2))

    def to_dict(self):
        return {
            **asdict(self),
            "distortion": list(self.distortion),
            "model": "equidistant_theta_polynomial",
        }

    @property
    def focal_y(self):
        return self.focal if self.focal_y_pixels is None else self.focal_y_pixels


def view_rotations(tilt_degrees=45.0):
    """Return R_lens_from_view, with +Y pointing down."""
    angle = np.deg2rad(tilt_degrees)

    def rx(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)

    def ry(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)

    return dict(
        zip(VIEW_NAMES, (np.eye(3), ry(-angle), ry(angle), rx(angle), rx(-angle)))
    )


def pinhole_intrinsics(size=1024, fov_degrees=110.0):
    if size <= 0 or not 0 < fov_degrees < 180:
        raise ValueError("Pinhole size must be positive and FOV in (0,180)")
    focal = size / (2 * np.tan(np.deg2rad(fov_degrees / 2)))
    return np.array([[focal, 0, size / 2], [0, focal, size / 2], [0, 0, 1]])


def project_lens_rays(rays, calibration):
    rays = np.asarray(rays, dtype=np.float64)
    radial = np.linalg.norm(rays[..., :2], axis=-1)
    theta = np.arctan2(radial, rays[..., 2])
    rho = calibration.focal * calibration.distort_theta(theta)
    factor = np.divide(rho, radial, out=np.zeros_like(rho), where=radial > 1e-12)
    uv = rays[..., :2] * factor[..., None] + [calibration.cx, calibration.cy]
    uv[..., 1] = (
        uv[..., 1] - calibration.cy
    ) * calibration.focal_y / calibration.focal + calibration.cy
    valid = (
        np.isfinite(uv).all(axis=-1)
        & (np.linalg.norm(rays, axis=-1) > 1e-12)
        & (theta <= np.deg2rad(calibration.fov_degrees / 2))
        & (
            np.linalg.norm(uv - [calibration.cx, calibration.cy], axis=-1)
            <= calibration.radius
        )
        & (uv[..., 0] >= 1)
        & (uv[..., 0] <= calibration.width - 2)
        & (uv[..., 1] >= 1)
        & (uv[..., 1] <= calibration.height - 2)
    )
    return uv, valid


def source_pixels_to_rays(uv, calibration):
    offsets = np.asarray(uv, dtype=np.float64) - [calibration.cx, calibration.cy]
    offsets = offsets / [calibration.focal, calibration.focal_y]
    rho = np.linalg.norm(offsets, axis=-1)
    theta_distorted = rho
    lo = np.zeros_like(rho)
    hi = np.full_like(rho, np.deg2rad(calibration.fov_degrees / 2))
    for _ in range(35):
        mid = (lo + hi) / 2
        less = calibration.distort_theta(mid) < theta_distorted
        lo = np.where(less, mid, lo)
        hi = np.where(less, hi, mid)
    theta = (lo + hi) / 2
    factor = np.divide(np.sin(theta), rho, out=np.zeros_like(rho), where=rho > 1e-12)
    return np.concatenate(
        [offsets * factor[..., None], np.cos(theta)[..., None]], axis=-1
    )


def build_projection_maps(calibration, size=1024, fov_degrees=110.0):
    K = pinhole_intrinsics(size, fov_degrees)
    yy, xx = np.mgrid[:size, :size]
    view_rays = np.stack(
        [
            (xx + 0.5 - K[0, 2]) / K[0, 0],
            (yy + 0.5 - K[1, 2]) / K[1, 1],
            np.ones_like(xx),
        ],
        axis=-1,
    )
    maps = {}
    for name, rotation in view_rotations().items():
        rays = view_rays @ rotation.T
        uv, valid = project_lens_rays(rays, calibration)
        maps[name] = (
            uv[..., 0].astype(np.float32),
            uv[..., 1].astype(np.float32),
            valid,
        )
    return maps


def source_to_view_maps(calibration, size=1024, fov_degrees=110.0):
    K = pinhole_intrinsics(size, fov_degrees)
    yy, xx = np.mgrid[: calibration.height, : calibration.width]
    source_uv = np.stack([xx, yy], axis=-1)
    rays = source_pixels_to_rays(source_uv, calibration)
    circle = (
        np.linalg.norm(source_uv - [calibration.cx, calibration.cy], axis=-1)
        <= calibration.radius
    )
    maps = {}
    for name, rotation in view_rotations().items():
        local = rays @ rotation
        z = local[..., 2]
        divisor = np.where(z > 1e-8, z, 1)
        u = K[0, 0] * local[..., 0] / divisor + K[0, 2] - 0.5
        v = K[1, 1] * local[..., 1] / divisor + K[1, 2] - 0.5
        valid = (
            circle
            & (z > 1e-8)
            & (u >= 0)
            & (u <= size - 1)
            & (v >= 0)
            & (v <= size - 1)
        )
        maps[name] = (u.astype(np.float32), v.astype(np.float32), valid)
    return maps


def expand_rig_poses(rig_from_world, back_from_rig):
    """(T,4,4) -> (T,2,5,4,4), fixed virtual rotations and shared lens SE3."""
    transforms = []
    for lens_from_rig in (np.eye(4), np.asarray(back_from_rig)):
        for rotation in view_rotations().values():
            view_from_lens = np.eye(4)
            view_from_lens[:3, :3] = rotation.T
            transforms.append(view_from_lens @ lens_from_rig)
    result = np.stack(transforms)[None] @ np.asarray(rig_from_world)[:, None]
    return result.reshape(-1, 2, 5, 4, 4)
