"""Explicit OpenCV lens/view geometry; source arrays use integer pixel centres.

Working camera pixels use COLMAP's half-pixel centres. A remap array index (x,y)
corresponds to working image coordinates (x+0.5,y+0.5).
"""

from dataclasses import asdict, dataclass, replace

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


@dataclass(frozen=True)
class MeiCalibration:
    """Unified sphere + Brown5; pixel centres are integer array indices.

    This is a different projection from OPENCV_FISHEYE. ``focal_pixels`` is
    the focal on the unified sphere's plane, not the paraxial theta focal.
    ``distortion`` is (k1, k2, k3, p1, p2), with the OpenCV Brown convention.
    """

    width: int
    height: int
    cx: float
    cy: float
    radius: float
    xi: float
    focal_pixels: float
    focal_y_pixels: float | None = None
    distortion: tuple[float, float, float, float, float] = (0, 0, 0, 0, 0)
    fov_degrees: float = 200.0
    _coefficient_count = 5
    _model_name = "mei_brown_v3"

    def __post_init__(self):
        values = [
            self.cx,
            self.cy,
            self.radius,
            self.xi,
            self.focal,
            self.focal_y,
            self.fov_degrees,
            *self.distortion,
        ]
        if (
            len(self.distortion) != self._coefficient_count
            or not np.isfinite(values).all()
            or min(self.width, self.height) <= 0
            or self.radius <= 0
            or self.xi < 0
            or min(self.focal, self.focal_y) <= 0
            or not 0 < self.fov_degrees < 360
        ):
            raise ValueError(f"Invalid {self._model_name} calibration")
        theta_limit = np.deg2rad(self.fov_degrees / 2)
        # The positive denominator and rising branch select a unique sphere ray.
        if (
            np.cos(theta_limit) + self.xi <= 1e-10
            or 1 + self.xi * np.cos(theta_limit) <= 1e-10
        ):
            raise ValueError("Mei FOV exceeds its invertible sphere branch")
        rho_limit = np.sin(theta_limit) / (np.cos(theta_limit) + self.xi)
        phi = np.linspace(0, 2 * np.pi, 32, endpoint=False)
        rho = np.linspace(0, rho_limit, 256)[:, None]
        plane = np.stack(
            np.broadcast_arrays(rho * np.cos(phi), rho * np.sin(phi)), axis=-1
        )
        _, jacobian = _mei_distort(plane, self, jacobian=True)
        symmetric_jacobian = (jacobian + np.swapaxes(jacobian, -1, -2)) / 2
        if np.any(np.linalg.eigvalsh(symmetric_jacobian) <= 1e-9):
            raise ValueError("Mei distortion folds within declared FOV")

    @property
    def focal(self):
        return self.focal_pixels

    @property
    def focal_y(self):
        return self.focal if self.focal_y_pixels is None else self.focal_y_pixels

    def to_dict(self):
        return {
            **asdict(self),
            "distortion": list(self.distortion),
            "model": self._model_name,
        }


@dataclass(frozen=True)
class MeiRadtanProCalibration(MeiCalibration):
    """Insta360 V6 Mei model, preserving all 13 RadtanPro coefficients.

    The order is d0..d12: five radial, four decentring (including radial
    modulation), four thin-prism. It is not OpenCV's 14-term rational model.
    """

    distortion: tuple[float, ...] = (0.0,) * 13
    _coefficient_count = 13
    _model_name = "mei_radtan_pro_v6"


def calibration_from_dict(mapping):
    """Load a model explicitly; never reinterpret a Mei block as theta distortion."""
    fields = dict(mapping)
    model = fields.pop("model", "equidistant_theta_polynomial")
    if model == "equidistant_theta_polynomial":
        calibration_type = FisheyeCalibration
    elif model == "mei_brown_v3":
        calibration_type = MeiCalibration
    elif model == "mei_radtan_pro_v6":
        calibration_type = MeiRadtanProCalibration
    else:
        raise ValueError(f"Unsupported source camera model: {model}")
    if "distortion" in fields:
        fields["distortion"] = tuple(fields["distortion"])
    return calibration_type(**fields)


def transform_calibration(calibration, width, height, rotation_degrees=0):
    """Resize the entire source array, optionally rotate it by 180 degrees.

    Resize uses (centre + 0.5) * scale - 0.5. The circular aperture radius is
    a conservative bounding circle after anisotropic scaling; the declared
    angular FOV and array bounds still define valid rays independently.
    """
    if rotation_degrees not in (0, 180):
        raise ValueError("Only 0/180 degree source rotations are supported")
    if min(width, height) <= 0:
        raise ValueError("Source dimensions must be positive")
    sx, sy = width / calibration.width, height / calibration.height
    cx, cy = (calibration.cx + 0.5) * sx - 0.5, (calibration.cy + 0.5) * sy - 0.5
    distortion = calibration.distortion
    if rotation_degrees == 180:
        cx, cy = width - 1 - cx, height - 1 - cy
        if isinstance(calibration, MeiRadtanProCalibration):
            distortion = (*distortion[:5], *(-v for v in distortion[5:]))
        elif isinstance(calibration, MeiCalibration):
            distortion = (*distortion[:3], -distortion[3], -distortion[4])
    return replace(
        calibration,
        width=width,
        height=height,
        cx=cx,
        cy=cy,
        radius=calibration.radius * max(sx, sy),
        focal_pixels=calibration.focal * sx,
        focal_y_pixels=calibration.focal_y * sy,
        distortion=tuple(distortion),
    )


def _brown_distort(plane, distortion, jacobian=False):
    x, y = np.moveaxis(np.asarray(plane), -1, 0)
    k1, k2, k3, p1, p2 = distortion
    r2 = x * x + y * y
    radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    xy = np.stack(
        [
            x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
            y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y,
        ],
        axis=-1,
    )
    if not jacobian:
        return xy
    dr = 2 * (k1 + r2 * (2 * k2 + 3 * k3 * r2))
    cross = x * y * dr + 2 * p1 * x + 2 * p2 * y
    jxx = radial + x * x * dr + 2 * p1 * y + 6 * p2 * x
    jyy = radial + y * y * dr + 6 * p1 * y + 2 * p2 * x
    return xy, np.stack(
        [np.stack([jxx, cross], axis=-1), np.stack([cross, jyy], axis=-1)], axis=-2
    )


def _mei_distort(plane, calibration, jacobian=False):
    if not isinstance(calibration, MeiRadtanProCalibration):
        return _brown_distort(plane, calibration.distortion, jacobian)
    # video-types 0.1.1 geometry.rs, RadtanPro: this is NOT rational Brown14.
    x, y = np.moveaxis(np.asarray(plane), -1, 0)
    d = calibration.distortion
    r2 = x * x + y * y
    r4 = r2 * r2
    radial = 1 + r2 * (d[0] + r2 * (d[1] + r2 * (d[2] + r2 * (d[3] + r2 * d[4]))))
    a, b = d[5] + d[7] * r2, d[6] + d[8] * r2
    xx = x * radial + (r2 + 2 * x * x) * a + 2 * x * y * b + d[9] * r2 + d[11] * r4
    yy = y * radial + (r2 + 2 * y * y) * b + 2 * x * y * a + d[10] * r2 + d[12] * r4
    distorted = np.stack([xx, yy], axis=-1)
    if not jacobian:
        return distorted
    dr = d[0] + r2 * (2 * d[1] + r2 * (3 * d[2] + r2 * (4 * d[3] + r2 * 5 * d[4])))
    jxx = (
        radial
        + 2 * x * x * dr
        + 6 * x * a
        + 2 * x * (r2 + 2 * x * x) * d[7]
        + 2 * y * b
        + 4 * x * x * y * d[8]
        + 2 * x * d[9]
        + 4 * x * r2 * d[11]
    )
    jxy = (
        2 * x * y * dr
        + 2 * y * a
        + 2 * y * (r2 + 2 * x * x) * d[7]
        + 2 * x * b
        + 4 * x * y * y * d[8]
        + 2 * y * d[9]
        + 4 * y * r2 * d[11]
    )
    jyx = (
        2 * x * y * dr
        + 2 * x * b
        + 2 * x * (r2 + 2 * y * y) * d[8]
        + 2 * y * a
        + 4 * x * x * y * d[7]
        + 2 * x * d[10]
        + 4 * x * r2 * d[12]
    )
    jyy = (
        radial
        + 2 * y * y * dr
        + 6 * y * b
        + 2 * y * (r2 + 2 * y * y) * d[8]
        + 2 * x * a
        + 4 * x * y * y * d[7]
        + 2 * y * d[10]
        + 4 * y * r2 * d[12]
    )
    return distorted, np.stack(
        [np.stack([jxx, jxy], axis=-1), np.stack([jyx, jyy], axis=-1)], axis=-2
    )


def _source_pixel_valid(uv, calibration):
    return (
        np.isfinite(uv).all(axis=-1)
        & (
            np.linalg.norm(uv - [calibration.cx, calibration.cy], axis=-1)
            <= calibration.radius
        )
        & (uv[..., 0] >= 1)
        & (uv[..., 0] <= calibration.width - 2)
        & (uv[..., 1] >= 1)
        & (uv[..., 1] <= calibration.height - 2)
    )


def _project_mei(rays, calibration):
    norm = np.linalg.norm(rays, axis=-1)
    denominator = rays[..., 2] + calibration.xi * norm
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        plane = rays[..., :2] / denominator[..., None]
        uv = _mei_distort(plane, calibration) * [calibration.focal, calibration.focal_y]
    uv += [calibration.cx, calibration.cy]
    theta = np.arctan2(np.linalg.norm(rays[..., :2], axis=-1), rays[..., 2])
    valid = (
        np.isfinite(rays).all(axis=-1)
        & (norm > 1e-12)
        & (denominator > 1e-12)
        & (theta <= np.deg2rad(calibration.fov_degrees / 2))
        & _source_pixel_valid(uv, calibration)
    )
    uv = np.where(np.isfinite(uv), uv, -1.0)
    return uv, valid


def _unproject_mei(uv, calibration):
    """Newton invert Brown distortion, then lift its positive sphere branch."""
    target = (uv - [calibration.cx, calibration.cy]) / [
        calibration.focal,
        calibration.focal_y,
    ]
    plane = np.where(np.isfinite(target), target, 0.0).copy()
    solvable = _source_pixel_valid(uv, calibration)
    theta_limit = np.deg2rad(calibration.fov_degrees / 2)
    rho_limit = np.sin(theta_limit) / (np.cos(theta_limit) + calibration.xi)
    # Cap initial guesses; all legitimate undistorted plane points are in this disc.
    norm = np.linalg.norm(plane, axis=-1)
    plane *= np.minimum(1, rho_limit / np.maximum(norm, 1e-12))[..., None]
    for _ in range(30):
        predicted, jacobian = _mei_distort(plane, calibration, jacobian=True)
        residual = predicted - target
        a, b, c, d = (
            jacobian[..., 0, 0],
            jacobian[..., 0, 1],
            jacobian[..., 1, 0],
            jacobian[..., 1, 1],
        )
        determinant = a * d - b * c
        current_good = (
            np.isfinite(determinant) & (a > 1e-10) & (d > 1e-10) & (determinant > 1e-10)
        )
        solvable &= current_good
        safe_det = np.where(current_good, determinant, 1.0)
        step = np.stack(
            [
                (d * residual[..., 0] - b * residual[..., 1]) / safe_det,
                (a * residual[..., 1] - c * residual[..., 0]) / safe_det,
            ],
            axis=-1,
        )
        step = np.where(solvable[..., None], step, 0)
        # A bounded step prevents distant invalid source pixels causing overflow.
        step *= np.minimum(1, 0.5 / np.maximum(np.linalg.norm(step, axis=-1), 1e-12))[
            ..., None
        ]
        plane -= step
        norm = np.linalg.norm(plane, axis=-1)
        plane *= np.minimum(1, (rho_limit + 1e-9) / np.maximum(norm, 1e-12))[..., None]
        if np.all(np.linalg.norm(step, axis=-1)[solvable] < 1e-12):
            break
    residual = np.linalg.norm(_mei_distort(plane, calibration) - target, axis=-1)
    rho2 = np.sum(plane * plane, axis=-1)
    discriminant = 1 + (1 - calibration.xi**2) * rho2
    alpha = (calibration.xi + np.sqrt(np.maximum(discriminant, 0))) / (1 + rho2)
    rays = np.concatenate(
        [plane * alpha[..., None], (alpha - calibration.xi)[..., None]], axis=-1
    )
    theta = np.arctan2(np.linalg.norm(rays[..., :2], axis=-1), rays[..., 2])
    valid = (
        solvable
        & (residual < 1e-10)
        & (discriminant >= 0)
        & (theta <= theta_limit + 1e-9)
        & _source_pixel_valid(uv, calibration)
    )
    return np.where(valid[..., None], rays, np.nan), valid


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
    if isinstance(calibration, MeiCalibration):
        return _project_mei(rays, calibration)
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


def source_pixels_to_rays(uv, calibration, return_valid=False):
    uv = np.asarray(uv, dtype=np.float64)
    if isinstance(calibration, MeiCalibration):
        rays, valid = _unproject_mei(uv, calibration)
        return (rays, valid) if return_valid else rays
    offsets = uv - [calibration.cx, calibration.cy]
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
    rays = np.concatenate(
        [offsets * factor[..., None], np.cos(theta)[..., None]], axis=-1
    )
    if return_valid:
        valid = _source_pixel_valid(uv, calibration) & (
            rho
            <= calibration.distort_theta(np.deg2rad(calibration.fov_degrees / 2))
            + 1e-12
        )
        return rays, valid
    return rays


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
    rays, source_valid = source_pixels_to_rays(
        source_uv, calibration, return_valid=True
    )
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
            & source_valid
            & (z > 1e-8)
            & (u >= 0)
            & (u <= size - 1)
            & (v >= 0)
            & (v <= size - 1)
        )
        maps[name] = (
            np.where(valid, u, -1).astype(np.float32),
            np.where(valid, v, -1).astype(np.float32),
            valid,
        )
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
