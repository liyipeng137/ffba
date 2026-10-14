import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ffba.dualfisheye.geometry import VIEW_NAMES, expand_rig_poses, pinhole_intrinsics
from ffba.dualfisheye.scene import (
    audit_rig,
    build_rig_reconstruction,
    update_shared_back_extrinsic,
    write_database_identities,
)


def scene():
    captures = np.array([10, 20, 30])
    records = []
    for capture in captures:
        for lens in (0, 1):
            for index, view in enumerate(VIEW_NAMES):
                records.append(
                    {
                        "capture_index": int(capture),
                        "image_id": len(records) + 1,
                        "sensor_id": lens * 5 + index + 1,
                        "image_name": f"{capture}_{lens}_{view}.png",
                    }
                )
    poses = np.repeat(np.eye(4)[None], 3, axis=0)
    poses[:, :3, :3] = Rotation.from_euler(
        "xyz", [[0, 0, 0], [20, 30, 0], [-10, 40, 30]], degrees=True
    ).as_matrix()
    poses[:, :3, 3] = [[0, 0, 0], [1, 2, 3], [2, 1, 4]]
    E = np.eye(4)
    E[:3, :3] = Rotation.from_euler("y", 178, degrees=True).as_matrix()
    E[:3, 3] = [0.02, 0.01, -0.04]
    return records, captures, poses, E


def test_native_rig_frames_and_roundtrip_preserve_physical_centres(tmp_path):
    pycolmap = pytest.importorskip("pycolmap")
    records, captures, poses, E = scene()
    reconstruction = build_rig_reconstruction(
        records, captures, poses, E, pinhole_intrinsics(), 1024
    )
    assert reconstruction.num_reg_images() == 30
    assert sorted(reconstruction.frames) == [11, 21, 31]
    expected = expand_rig_poses(poses, E).reshape(-1, 4, 4)
    for index, image in enumerate(records):
        np.testing.assert_allclose(
            reconstruction.images[image["image_id"]].cam_from_world().matrix(),
            expected[index, :3],
            atol=1e-12,
        )
    reconstruction.write(str(tmp_path))
    loaded = pycolmap.Reconstruction(str(tmp_path))
    report = audit_rig(loaded)
    assert report["max_same_lens_centre_error"] < 1e-12
    assert report["max_fixed_sensor_transform_error"] < 1e-12
    assert report["num_frames"] == 3
    new_E = E.copy()
    new_E[:3, 3] += [0.01, -0.03, 0]
    update_shared_back_extrinsic(loaded, new_E)
    report = audit_rig(loaded)
    np.testing.assert_allclose(report["back_from_rig"], new_E, atol=1e-12)
    assert report["max_same_lens_centre_error"] < 1e-12


def test_database_keeps_nontrivial_frame_sensor_identities(tmp_path):
    pycolmap = pytest.importorskip("pycolmap")
    records, captures, poses, E = scene()
    reconstruction = build_rig_reconstruction(
        records, captures, poses, E, pinhole_intrinsics(), 1024
    )
    database = pycolmap.Database.open(str(tmp_path / "test.db"))
    try:
        write_database_identities(database, reconstruction)
        images = database.read_all_images()
        assert len(images) == 30
        assert {image.camera_id for image in images} == set(range(1, 11))
        assert {image.frame_id for image in images} == {11, 21, 31}
        assert len(database.read_all_frames()) == 3
        assert len(database.read_all_rigs()) == 1
    finally:
        database.close()


def test_pruning_preserves_ranking_ties_and_distinct_capture_support():
    pycolmap = pytest.importorskip("pycolmap")
    from ffba.dualfisheye.reconstruction import prune_duplicate_observations

    records, captures, poses, E = scene()
    reconstruction = build_rig_reconstruction(
        records, captures, poses, E, pinhole_intrinsics(), 1024
    )

    def add_point(xyz, image_ids, offsets=None):
        xyz = np.asarray(xyz, dtype=float)
        offsets = offsets or {}
        track = pycolmap.Track()
        for image_id in image_ids:
            image = reconstruction.images[image_id]
            f, cx, cy = reconstruction.cameras[image.camera_id].params
            local = image.cam_from_world().matrix() @ np.r_[xyz, 1]
            xy = local[:2] / local[2] * f + [cx, cy]
            index = len(image.points2D)
            image.points2D.append(pycolmap.Point2D(xy + offsets.get(image_id, 0)))
            track.add_element(image_id, index)
        return reconstruction.add_point3D(xyz, track)

    ranked = add_point([0, 0, 10], [1, 2, 3, 11], {1: 2})
    one_capture = add_point([0.1, 0, 10], [4, 5])
    unique = add_point([0.2, 0, 10], [1, 11, 21])
    behind = add_point([0, 0, 10], [6, 7, 16])
    xyz_before = {i: p.xyz.copy() for i, p in reconstruction.points3D.items()}

    report = prune_duplicate_observations(reconstruction)

    assert report["duplicate_same_lens_capture_observations_removed"] == 3
    assert report["insufficient_capture_times_points_removed"] == 1
    assert one_capture not in reconstruction.points3D
    assert {e.image_id for e in reconstruction.points3D[ranked].track.elements} == {2, 11}
    assert {e.image_id for e in reconstruction.points3D[unique].track.elements} == {1, 11, 21}
    assert {e.image_id for e in reconstruction.points3D[behind].track.elements} == {6, 16}
    for point_id, point in reconstruction.points3D.items():
        np.testing.assert_array_equal(point.xyz, xyz_before[point_id])

    assert prune_duplicate_observations(reconstruction) == {
        "duplicate_same_lens_capture_observations_removed": 0,
        "insufficient_capture_times_points_removed": 0,
        "min_capture_times": 2,
    }
