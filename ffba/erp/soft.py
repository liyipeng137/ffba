"""Per-capture face corrections and their exact representation in COLMAP."""

from dataclasses import dataclass

import numpy as np
import pycolmap as pc
from scipy.spatial.transform import Rotation

from ffba.erp.scene import FACE_FROM_RIG


def median_range(model):
    xyz = {i: p.xyz for i, p in model.points3D.items()}
    distances = []
    for im in model.images.values():
        ids = im.get_observation_points2D()
        if ids:
            points = np.stack([xyz[kp.point3D_id] for kp in ids])
            distances.append(np.linalg.norm(points - im.projection_center(), axis=1))
    if not distances:
        raise ValueError("No triangulated points for the ERP scale")
    return float(np.median(np.concatenate(distances)))


@dataclass
class FaceOffsets:
    # Offset vectors are expressed in the uncorrected rig coordinate system.
    values: np.ndarray
    distance: float
    translation_limit: float = 0.004  # fraction of initial median range
    rotation_limit: float = 0.001  # radians

    @classmethod
    def create(cls, frames, distance):
        return cls(np.zeros((frames, 6, 6)), distance)

    def transforms(self):
        """Uncorrected rig -> each real (translated and rotated) face."""
        delta = Rotation.from_rotvec(self.values[:, :, 3:].reshape(-1, 3)).as_matrix()
        rotations = FACE_FROM_RIG[None] @ delta.reshape(-1, 6, 3, 3)
        offsets = -rotations @ self.values[:, :, :3, None]
        return np.concatenate((rotations, offsets), axis=-1)

    def parents(self, model):
        # Each COLMAP frame uses its corrected front face as the reference sensor.
        front = self.transforms()[:, 0]
        return [
            pc.Rigid3d(t).inverse() * model.frames[j].rig_from_world for j, t in enumerate(front, 1)
        ]

    def apply(self, model, parents):
        for j, (transforms, parent) in enumerate(zip(self.transforms(), parents, strict=True), 1):
            front = pc.Rigid3d(transforms[0])
            model.frames[j].rig_from_world = front * parent
            inverse = front.inverse()
            for k, face in enumerate(transforms[1:], 1):
                sensor = model.cameras[6 * (j - 1) + k + 1].sensor_id
                model.rigs[j].set_sensor_from_rig(sensor, pc.Rigid3d(face) * inverse)


def split_rigs(model):
    """Give each capture its own six sensors so that COLMAP sees every corrected pose.

    Frame and image IDs, keypoint indices and tracks remain unchanged. BA still
    uses a single focal parameter for all of the camera records.
    """
    target = pc.Reconstruction()
    for j in range(1, model.num_frames() + 1):
        rig = pc.Rig(rig_id=j)
        frame = pc.Frame(frame_id=j, rig_id=j)
        views = []
        for k, rotation in enumerate(FACE_FROM_RIG):
            idx = 6 * (j - 1) + k + 1
            old = model.images[idx]
            camera = pc.Camera(old.camera.todict())
            camera.camera_id = idx
            target.add_camera(camera)
            if k == 0:
                rig.add_ref_sensor(camera.sensor_id)
            else:
                rig.add_sensor(camera.sensor_id, pc.Rigid3d(pc.Rotation3d(rotation), np.zeros(3)))
            image = pc.Image(name=old.name, points2D=old.points2D, camera_id=idx, image_id=idx)
            image.frame_id = j
            frame.add_data_id(image.data_id)
            views.append(image)
        target.add_rig(rig)
        target.add_frame(frame)
        for image in views:
            target.add_image(image)
        target.frames[j].rig_from_world = model.frames[j].rig_from_world
        target.register_frame(j)
    for pid, point in model.points3D.items():
        target.add_point3D_with_id(pid, point)
    return target


def save_rig(path, model, correction):
    poses = correction.parents(model)
    names = np.array([model.images[i + 1].name for i in range(model.num_images())])
    np.savez(
        path,
        rig_from_world=np.stack([pose.matrix() for pose in poses]),
        names=names.reshape(-1, 6),
        offsets=correction.values,
    )
