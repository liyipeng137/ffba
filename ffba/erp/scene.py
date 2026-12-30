"""Build a co-located six-face rig from named LoopMap horizontal predictions."""

from pathlib import Path

import numpy as np
import pycolmap as pc
from PIL import Image
from scipy.spatial.transform import Rotation

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}

HORIZONTAL = ("front", "left", "right", "back")
FACES = HORIZONTAL + ("up", "down")
# OpenCV axes. These transform a ray in the front (rig) frame to the sensor.
FACE_FROM_RIG = np.concatenate(
    (
        Rotation.from_euler("y", [[0], [90], [-90], [-180]], degrees=True).as_matrix(),
        Rotation.from_euler("x", [[-90], [90]], degrees=True).as_matrix(),
    )
)


def group_views(images):
    """Group by the last underscore. Return a square side or (width, height)."""
    groups = {}
    size = None
    for path in images.iterdir():
        if path.suffix.lower() not in IMAGE_EXTS or not path.is_file():
            continue
        prefix, _, face = path.stem.rpartition("_")
        face = face.lower()
        if not prefix or face not in FACES:
            raise ValueError(f"Expected <ERP>_<face> filename, got {path.name}")
        group = groups.setdefault(prefix, {})
        if face in group:
            raise ValueError(f"Duplicate {face} for {prefix}: {group[face].name}, {path.name}")
        with Image.open(path) as img:
            if size is None:
                size = img.size
            if img.size != size:
                raise ValueError(f"Expected face size {size}, got {img.size} for {path.name}")
        group[face] = path
    ordered = []
    for prefix, group in sorted(groups.items()):
        missing = [face for face in FACES if face not in group]
        if missing:
            raise ValueError(f"Missing faces for {prefix}: {', '.join(missing)}")
        ordered.append([group[f] for f in FACES])
    if len(ordered) < 3:
        raise ValueError("Expected at least three complete six-face ERP groups")
    return ordered, size[0] if size[0] == size[1] else size


def fit_poses(camera_to_world):
    """Undo face rotations and fit a robust centre and orientation."""
    poses = camera_to_world.astype(np.float64).reshape(-1, len(HORIZONTAL), 4, 4)
    centers = poses[:, :, :3, 3]
    rig_centers = np.median(centers, axis=1)
    rig_poses = np.tile(np.eye(4), (len(poses), 1, 1))
    for i, row in enumerate(poses):
        estimates = Rotation.from_matrix(row[:, :3, :3] @ FACE_FROM_RIG[:4])
        mean = estimates.mean()
        for _ in range(8):
            angle = (mean.inv() * estimates).magnitude()
            mean = estimates.mean(weights=1 / np.maximum(angle, np.deg2rad(1)))
        rig_poses[i, :3, :3] = mean.as_matrix()
    # Geometric median of the four c2w translation columns (optical centres).
    for _ in range(8):
        distance = np.linalg.norm(centers - rig_centers[:, None], axis=2)
        weights = 1 / np.maximum(distance, 1e-9)
        rig_centers = np.einsum("ij,ijk->ik", weights, centers) / weights.sum(axis=1)[:, None]
    rig_poses[:, :3, 3] = rig_centers
    return np.linalg.inv(rig_poses)


def build_rig(groups, rig_poses, side, pinhole_fov):
    width, height = (side, side) if np.isscalar(side) else side
    focal = width / (2 * np.tan(np.deg2rad(pinhole_fov / 2)))
    model = pc.Reconstruction()
    rig = pc.Rig(rig_id=1)
    for k, rotation in enumerate(FACE_FROM_RIG, 1):
        camera = pc.Camera(
            camera_id=k,
            model="SIMPLE_PINHOLE",
            width=width,
            height=height,
            params=[focal, width / 2, height / 2],
        )
        camera.has_prior_focal_length = True
        model.add_camera(camera)
        if k == 1:
            rig.add_ref_sensor(camera.sensor_id)
        else:
            rig.add_sensor(
                camera.sensor_id,
                pc.Rigid3d(pc.Rotation3d(rotation), np.zeros(3)),
            )
    model.add_rig(rig)
    for i, (group, pose) in enumerate(zip(groups, rig_poses, strict=True)):
        frame = pc.Frame(frame_id=i + 1, rig_id=1)
        views = []
        for k, path in enumerate(group, 1):
            view = pc.Image(
                image_id=i * len(FACES) + k,
                camera_id=k,
                frame_id=i + 1,
                name=path.name,
            )
            frame.add_data_id(view.data_id)
            views.append(view)
        model.add_frame(frame)
        for view in views:
            model.add_image(view)
        model.frames[i + 1].rig_from_world = pc.Rigid3d(pose[:3])
        model.register_frame(i + 1)
    return model


def _horizontal_predictions(path):
    """Map flat face stems to OpenCV camera-to-world poses and depth archive keys."""
    if not path.is_dir():
        with np.load(path) as raw:
            names = raw["names"].tolist()
            c2w = raw["camera_to_world"]
            if len(set(names)) != len(names) or c2w.shape != (len(names), 4, 4):
                raise ValueError("LoopMap expects unique names and one 4x4 camera_to_world per name")
            return {name: (pose, name) for name, pose in zip(names, c2w, strict=True)}

    model = pc.Reconstruction(path)
    predictions = {}
    for image in model.images.values():
        if not image.has_pose:
            continue
        name = Path(image.name)
        if name.stem in predictions:
            raise ValueError(f"Ambiguous COLMAP face stem: {name.stem}")
        pose = np.eye(4)
        pose[:3] = image.cam_from_world().inverse().matrix()
        # sfm-tools preserves the ordered input subdirectory in depths.pth.
        predictions[name.stem] = pose, name.with_suffix("").as_posix()
    return predictions


def load_scene(images, poses, depths, pinhole_fov):
    """Match the four predictions by stem and assign new frame-major image IDs."""
    import torch

    groups, side = group_views(images)
    # Keep the two polar slots between consecutive groups, even though they
    # have no predicted pose or depth.
    horizontal = {
        t * len(FACES) + k: path.stem
        for t, group in enumerate(groups)
        for k, path in enumerate(group[: len(HORIZONTAL)], 1)
    }
    by_name = _horizontal_predictions(Path(poses))
    source = torch.load(depths, map_location="cpu", weights_only=True, mmap=True)
    horizontal_poses = []
    z_maps = {}
    shape = None
    for image_id, stem in horizontal.items():
        if stem not in by_name:
            raise ValueError(f"Missing LoopMap pose for {stem}")
        pose, key = by_name[stem]
        if not np.isfinite(pose).all() or not np.allclose(pose[3], [0, 0, 0, 1]):
            raise ValueError(f"Invalid LoopMap camera_to_world for {stem}")
        horizontal_poses.append(pose)
        if key not in source or "depth" not in source[key]:
            raise ValueError(f"Missing LoopMap depth for {key}")
        z = source[key]["depth"].numpy()
        if shape is None:
            shape = z.shape
        if z.shape != shape or z.ndim != 2 or not z.size:
            raise ValueError(f"Expected uniform camera-Z maps, got {z.shape} for {stem}")
        z_maps[image_id] = z
    rig_poses = fit_poses(np.stack(horizontal_poses))
    return build_rig(groups, rig_poses, side, pinhole_fov), z_maps


def write_database_identities(database, reconstruction):
    for camera in reconstruction.cameras.values():
        database.write_camera(camera, use_camera_id=True)
    for rig in reconstruction.rigs.values():
        database.write_rig(rig, use_rig_id=True)
    for frame in reconstruction.frames.values():
        database.write_frame(frame, use_frame_id=True)
    for image in reconstruction.images.values():
        database.write_image(image, use_image_id=True)
