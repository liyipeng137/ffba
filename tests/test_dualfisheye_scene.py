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
