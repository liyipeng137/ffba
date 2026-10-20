"""Native PyCOLMAP identity and rig construction for ten virtual sensors."""

import numpy as np

from .geometry import VIEW_NAMES, view_rotations


def rigid3d(matrix):
    import pycolmap

    matrix = np.asarray(matrix, dtype=np.float64)
    return pycolmap.Rigid3d(pycolmap.Rotation3d(matrix[:3, :3]), matrix[:3, 3])


def sensor_id(camera_id):
    import pycolmap

    return pycolmap.sensor_t(type=pycolmap.SensorType.CAMERA, id=int(camera_id))


def sensor_transforms(back_from_rig):
    transforms = {}
    for lens in (0, 1):
        lens_from_rig = np.eye(4) if lens == 0 else np.asarray(back_from_rig)
        for view_index, rotation in enumerate(view_rotations().values()):
            view_from_lens = np.eye(4)
            view_from_lens[:3, :3] = rotation.T
            transforms[lens * 5 + view_index + 1] = view_from_lens @ lens_from_rig
    return transforms


def active_records(manifest, capture_indices):
    captures = {int(i) for i in capture_indices}
    records = []
    for record in manifest["images"]:
        if record["capture_index"] in captures:
            records.append(
                {
                    **record,
                    "source_image_id": record["image_id"],
                    "image_id": len(records) + 1,
                }
            )
    expected = [
        (int(t), lens, view)
        for t in capture_indices
        for lens in (0, 1)
        for view in VIEW_NAMES
    ]
    actual = [(r["capture_index"], r["lens_index"], r["view_name"]) for r in records]
    if actual != expected:
        raise ValueError("Formal view order does not match synchronized capture order")
    return records


def build_rig_reconstruction(
    records, capture_indices, rig_from_world, back_from_rig, K, size, keypoints=None
):
    import pycolmap

    reconstruction = pycolmap.Reconstruction()
    K = np.asarray(K)
    if not np.isclose(K[0, 0], K[1, 1]):
        raise ValueError("Current dual-fisheye work views require square pixels")
    transforms = sensor_transforms(back_from_rig)
    rig = pycolmap.Rig(rig_id=1)
    for camera_id, transform in transforms.items():
        camera = pycolmap.Camera(
            camera_id=camera_id,
            model="SIMPLE_PINHOLE",
            width=size,
            height=size,
            params=[K[0, 0], K[0, 2], K[1, 2]],
        )
        camera.has_prior_focal_length = True
        reconstruction.add_camera(camera)
        if camera_id == 1:
            rig.add_ref_sensor(sensor_id(camera_id))
        else:
            rig.add_sensor(sensor_id(camera_id), rigid3d(transform))
    reconstruction.add_rig(rig)
    for index, capture in enumerate(capture_indices):
        frame = pycolmap.Frame(frame_id=int(capture) + 1, rig_id=1)
        capture_records = [r for r in records if r["capture_index"] == capture]
        if len(capture_records) != 10:
            raise ValueError(f"Capture {capture} must contain ten formal views")
        for record in capture_records:
            frame.add_data_id(
                pycolmap.data_t(
                    sensor_id=sensor_id(record["sensor_id"]), id=record["image_id"]
                )
            )
        reconstruction.add_frame(frame)
        for record in capture_records:
            image = pycolmap.Image(
                image_id=record["image_id"],
                camera_id=record["sensor_id"],
                frame_id=frame.frame_id,
                name=record["image_name"],
            )
            if keypoints is not None:
                for xy in keypoints[record["image_id"] - 1]:
                    image.points2D.append(
                        pycolmap.Point2D(np.asarray(xy, dtype=np.float64))
                    )
            reconstruction.add_image(image)
        reconstruction.frames[frame.frame_id].rig_from_world = rigid3d(
            rig_from_world[index]
        )
        reconstruction.register_frame(frame.frame_id)
    return reconstruction


def write_database_identities(database, reconstruction):
    for camera in reconstruction.cameras.values():
        database.write_camera(camera, use_camera_id=True)
    for rig in reconstruction.rigs.values():
        database.write_rig(rig, use_rig_id=True)
    for frame in reconstruction.frames.values():
        database.write_frame(frame, use_frame_id=True)
    for image in reconstruction.images.values():
        database.write_image(image, use_image_id=True)


def update_shared_back_extrinsic(reconstruction, back_from_rig):
    rig = reconstruction.rigs[1]
    for camera_id, transform in sensor_transforms(back_from_rig).items():
        if camera_id != 1:
            rig.set_sensor_from_rig(sensor_id(camera_id), rigid3d(transform))


def audit_rig(reconstruction):
    transforms = {
        camera_id: np.eye(4)
        if camera_id == 1
        else np.vstack(
            [
                reconstruction.rigs[1].sensor_from_rig(sensor_id(camera_id)).matrix(),
                [0, 0, 0, 1],
            ]
        )
        for camera_id in range(1, 11)
    }
    E = transforms[6]
    expected = sensor_transforms(E)
    errors = [float(np.max(np.abs(transforms[i] - expected[i]))) for i in range(1, 11)]
    frame_centres = []
    max_center_error = 0.0
    for frame in reconstruction.frames.values():
        images = [
            image
            for image in reconstruction.images.values()
            if image.frame_id == frame.frame_id
        ]
        if len(images) != 10:
            raise ValueError(f"Frame {frame.frame_id} lost its ten-view identity")
        centres = {
            image.camera_id: np.asarray(image.projection_center()) for image in images
        }
        for start in (1, 6):
            max_center_error = max(
                max_center_error,
                max(
                    float(np.linalg.norm(centres[i] - centres[start]))
                    for i in range(start, start + 5)
                ),
            )
        frame_centres.append(float(np.linalg.norm(centres[1] - centres[6])))
    return {
        "num_rigs": len(reconstruction.rigs),
        "num_frames": len(reconstruction.frames),
        "num_images": len(reconstruction.images),
        "num_cameras": len(reconstruction.cameras),
        "max_fixed_sensor_transform_error": max(errors),
        "max_same_lens_centre_error": max_center_error,
        "baseline_scene_units": float(np.linalg.norm(E[:3, 3])),
        "baseline_across_frames_min": min(frame_centres),
        "baseline_across_frames_max": max(frame_centres),
        "back_from_rig": E.tolist(),
    }
