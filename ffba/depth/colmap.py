"""COLMAP dictionary readers and camera-Z depth utilities."""
import struct
from collections import OrderedDict
from pathlib import Path
import numpy as np

# model_id -> (model_name, num_params)
CAMERA_MODEL_IDS = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
}


def _read_next_bytes(fid, num_bytes, fmt, endian="<"):
    data = fid.read(num_bytes)
    if len(data) != num_bytes:
        raise ValueError("Truncated COLMAP binary model")
    return struct.unpack(endian + fmt, data)


def read_cameras_bin(path):
    cameras = {}
    with open(path, "rb") as fid:
        (num,) = _read_next_bytes(fid, 8, "Q")
        for _ in range(num):
            cam_id, model_id, width, height = _read_next_bytes(fid, 24, "IiQQ")
            model_name, num_params = CAMERA_MODEL_IDS[model_id]
            params = _read_next_bytes(fid, 8 * num_params, "d" * num_params)
            if cam_id in cameras:
                raise ValueError(f"Duplicate COLMAP camera ID: {cam_id}")
            cameras[cam_id] = dict(
                model=model_name, width=int(width), height=int(height),
                params=np.array(params, dtype=np.float64),
            )
    return cameras


def read_cameras_txt(path):
    cameras = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            e = line.split()
            if int(e[0]) in cameras:
                raise ValueError(f"Duplicate COLMAP camera ID: {e[0]}")
            cameras[int(e[0])] = dict(
                model=e[1], width=int(e[2]), height=int(e[3]),
                params=np.array(list(map(float, e[4:])), dtype=np.float64),
            )
    return cameras


def read_images_bin(path):
    images = {}
    with open(path, "rb") as fid:
        (num,) = _read_next_bytes(fid, 8, "Q")
        for _ in range(num):
            img_id, qw, qx, qy, qz, tx, ty, tz, cam_id = _read_next_bytes(
                fid, 64, "IdddddddI"
            )
            if img_id in images:
                raise ValueError(f"Duplicate COLMAP image ID: {img_id}")
            name = b""
            while True:
                c = fid.read(1)
                if not c:
                    raise ValueError("Unterminated COLMAP image name")
                if c == b"\x00":
                    break
                name += c
            (num_pts,) = _read_next_bytes(fid, 8, "Q")
            # x(double) y(double) point3D_id(int64) per observation
            buf = fid.read(24 * num_pts)
            arr = np.frombuffer(buf, dtype=np.dtype([("x", "<f8"), ("y", "<f8"), ("pid", "<i8")]))
            images[img_id] = dict(
                name=name.decode("utf-8"),
                qvec=np.array([qw, qx, qy, qz], dtype=np.float64),
                tvec=np.array([tx, ty, tz], dtype=np.float64),
                camera_id=cam_id,
                xys=np.stack([arr["x"], arr["y"]], axis=1) if num_pts else np.zeros((0, 2)),
                point3D_ids=arr["pid"].copy() if num_pts else np.zeros((0,), dtype=np.int64),
            )
    return images


def read_images_txt(path):
    images = {}
    with open(path) as f:
        lines = [ln for ln in f if not ln.lstrip().startswith("#")]
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        e = line.split(maxsplit=9)
        img_id = int(e[0])
        if img_id in images:
            raise ValueError(f"Duplicate COLMAP image ID: {img_id}")
        qvec = np.array(list(map(float, e[1:5])), dtype=np.float64)
        tvec = np.array(list(map(float, e[5:8])), dtype=np.float64)
        cam_id = int(e[8])
        name = e[9]
        pts_line = lines[i + 1].split() if i + 1 < len(lines) else []
        if len(pts_line) >= 3:
            if len(pts_line) % 3:
                raise ValueError("Invalid COLMAP text observation triples")
            xys = np.asarray([(float(pts_line[k]), float(pts_line[k+1]))
                              for k in range(0, len(pts_line), 3)])
            pids = np.asarray([int(pts_line[k]) for k in range(2, len(pts_line), 3)], dtype=np.int64)
        else:
            xys = np.zeros((0, 2))
            pids = np.zeros((0,), dtype=np.int64)
        images[img_id] = dict(
            name=name, qvec=qvec, tvec=tvec, camera_id=cam_id,
            xys=xys, point3D_ids=pids,
        )
        i += 2
    return images


def read_points3d_bin(path):
    points = {}
    with open(path, "rb") as fid:
        (num,) = _read_next_bytes(fid, 8, "Q")
        for _ in range(num):
            pid, x, y, z, r, g, b, err = _read_next_bytes(fid, 43, "QdddBBBd")
            if pid in points:
                raise ValueError(f"Duplicate COLMAP point ID: {pid}")
            (track_len,) = _read_next_bytes(fid, 8, "Q")
            buf = fid.read(8 * track_len)  # (image_id int32, point2D_idx uint32)
            track = np.frombuffer(buf, dtype=np.dtype([("img", "<u4"), ("p2d", "<u4")]))
            points[pid] = dict(
                xyz=np.array([x, y, z], dtype=np.float64),
                error=float(err),
                track_image_ids=track["img"].copy(),
                track_p2d_idx=track["p2d"].copy(),
            )
    return points


def read_points3d_txt(path):
    points = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            e = line.split()
            pid = int(e[0])
            if pid in points:
                raise ValueError(f"Duplicate COLMAP point ID: {pid}")
            xyz = np.array(list(map(float, e[1:4])), dtype=np.float64)
            err = float(e[7])
            track = np.array(list(map(int, e[8:])), dtype=np.int64).reshape(-1, 2)
            points[pid] = dict(
                xyz=xyz, error=err,
                track_image_ids=track[:, 0].astype(np.int64),
                track_p2d_idx=track[:, 1].astype(np.uint32),
            )
    return points


def read_colmap_model(model_dir):
    model_dir = Path(model_dir)
    if (model_dir / "cameras.bin").exists():
        cameras = read_cameras_bin(model_dir / "cameras.bin")
        images = read_images_bin(model_dir / "images.bin")
        p3d_path = model_dir / "points3D.bin"
        points = read_points3d_bin(p3d_path) if p3d_path.exists() else {}
    elif (model_dir / "cameras.txt").exists():
        cameras = read_cameras_txt(model_dir / "cameras.txt")
        images = read_images_txt(model_dir / "images.txt")
        p3d_path = model_dir / "points3D.txt"
        points = read_points3d_txt(p3d_path) if p3d_path.exists() else {}
    else:
        raise FileNotFoundError(f"No COLMAP cameras.bin/.txt found in {model_dir}")
    if not images:
        raise ValueError("COLMAP model has no registered image poses")
    names, keys = set(), set()
    for image_id, image in images.items():
        image["id"] = image_id
        key = depth_key(image["name"])
        if image["name"] in names or key in keys:
            raise ValueError(f"Duplicate COLMAP image name/depth key: {image['name']}")
        if image["camera_id"] not in cameras:
            raise ValueError(f"Unknown camera ID for image {image_id}")
        names.add(image["name"]); keys.add(key)
        qvec2rotmat(image["qvec"])
        if not np.isfinite(image["tvec"]).all():
            raise ValueError(f"Non-finite pose for image {image_id}")
    for camera_id, camera in cameras.items():
        camera["id"] = camera_id
        if min(camera["width"], camera["height"]) <= 0:
            raise ValueError("COLMAP camera dimensions must be positive")
        if not np.isfinite(camera['params']).all():
            raise ValueError("COLMAP camera parameters must be finite")
    for point_id, point in points.items():
        point["id"] = point_id
    return cameras, images, points


# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #

def qvec2rotmat(q):
    q = np.asarray(q, dtype=np.float64)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-12:
        raise ValueError("COLMAP quaternion must be finite and nonzero")
    q = q / np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
        [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
        [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y],
    ], dtype=np.float64)


def intrinsics_matrix(cam):
    p = cam["params"]
    if cam["model"] == "SIMPLE_PINHOLE":
        fx = fy = p[0]; cx, cy = p[1], p[2]
    elif cam["model"] in ("PINHOLE", "OPENCV", "FULL_OPENCV", "OPENCV_FISHEYE", "FOV", "THIN_PRISM_FISHEYE"):
        fx, fy, cx, cy = p[0], p[1], p[2], p[3]
    elif cam["model"] in ("SIMPLE_RADIAL", "SIMPLE_RADIAL_FISHEYE"):
        fx = fy = p[0]; cx, cy = p[1], p[2]
    elif cam["model"] in ("RADIAL", "RADIAL_FISHEYE"):
        fx = fy = p[0]; cx, cy = p[1], p[2]
    else:
        raise ValueError(f"Unsupported camera model: {cam['model']}")
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    if not np.isfinite(K).all() or min(fx, fy) <= 0:
        raise ValueError("Camera intrinsics must be finite with positive focal lengths")
    return K


def camera_center(qvec, tvec):
    R = qvec2rotmat(qvec)
    return -R.T @ tvec


def umeyama_sim3(src, dst):
    """Best similarity (scale s, rotation R, translation t) mapping src->dst.
    Returns s, R, t, and per-point residual (meters in dst space)."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.ndim != 2 or src.shape != dst.shape or src.shape[1] != 3 or len(src) < 3 or not np.isfinite(src).all() or not np.isfinite(dst).all():
        raise ValueError("Sim3 requires at least three finite corresponding 3D points")
    mu_s = src.mean(0)
    mu_d = dst.mean(0)
    sc = src - mu_s
    dc = dst - mu_d
    cov = (dc.T @ sc) / src.shape[0]
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var_s = (sc ** 2).sum() / src.shape[0]
    if var_s < 1e-15:
        raise ValueError("Cannot estimate Sim3 from coincident source centres")
    s = float(np.trace(np.diag(D) @ S) / var_s)
    t = mu_d - s * R @ mu_s
    mapped = (s * (R @ src.T).T) + t
    resid = np.linalg.norm(mapped - dst, axis=1)
    return s, R, t, resid


# --------------------------------------------------------------------------- #
# Depth loading
# --------------------------------------------------------------------------- #

def depth_key(image_name):
    """Relative image path without its final suffix; retain camera subfolders."""
    path = Path(str(image_name))
    if path.is_absolute() or ".." in path.parts or not path.name or str(path) == ".":
        raise ValueError(f"Image/depth name must be a safe relative path: {image_name}")
    return path.with_suffix("").as_posix()


def load_ff_depth(depth_dir, stem, *, depth_scale=1000.0, mmap_mode=None):
    """Load camera-Z depth from a container or a direct NPY/PNG directory.

    Both NPY candidates precede either PNG candidate. Relative directory keys
    are preserved exactly; there is no basename search across cameras.
    """
    key = Path(str(stem))
    if key.is_absolute() or ".." in key.parts or str(key) == ".":
        raise ValueError("Depth key must be a safe relative path")
    root = Path(depth_dir)
    for npy in (root / "depth_npy" / f"{stem}.npy", root / f"{stem}.npy"):
        if npy.exists():
            depth = np.load(npy, mmap_mode=mmap_mode, allow_pickle=False)
            if depth.ndim != 2 or not np.issubdtype(depth.dtype, np.number):
                raise ValueError(f"Depth must be a numeric HxW camera-Z array: {npy}")
            return depth.astype(np.float32, copy=False)
    for png in (root / "depth_u16" / f"{stem}.png", root / f"{stem}.png"):
        if png.exists():
            from PIL import Image
            if not np.isfinite(depth_scale) or depth_scale <= 0:
                raise ValueError("PNG depth_scale must be finite and positive")
            depth = np.asarray(Image.open(png), dtype=np.float32)
            if depth.ndim != 2:
                raise ValueError(f"Depth PNG must be single-channel: {png}")
            return depth / depth_scale
    return None


class DepthStore:
    """Bounded, on-demand disk loader; never retain a full sequence of maps."""

    def __init__(self, depth_dir, max_cache=2, *, depth_scale=1000.0):
        if int(max_cache) < 1:
            raise ValueError("Depth cache must hold at least one frame")
        self.depth_dir, self.max_cache, self.depth_scale = Path(depth_dir), int(max_cache), depth_scale
        self._cache = OrderedDict()

    def __call__(self, key):
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        depth = load_ff_depth(self.depth_dir, key, depth_scale=self.depth_scale, mmap_mode="r")
        self._cache[key] = depth
        while len(self._cache) > self.max_cache:
            self._cache.popitem(last=False)
        return depth


def robust_stats(values):
    v = np.asarray(values, dtype=np.float64)
    med = float(np.median(v))
    mad = float(np.median(np.abs(v - med)))
    cv = float(1.4826 * mad / med) if med > 1e-9 else float("nan")
    return med, mad, cv


# --------------------------------------------------------------------------- #
