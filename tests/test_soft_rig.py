"""Check that Soft Rig pose corrections survive COLMAP serialization."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation


def test_per_capture_sensor_poses_survive_roundtrip(tmp_path):
    pc = pytest.importorskip("pycolmap")
    from ffba.erp.export import _training_model
    from ffba.erp.scene import FACES, FACE_FROM_RIG, build_rig
    from ffba.erp.soft import FaceOffsets, split_rigs

    groups = [[tmp_path / f"{i}_{face}.jpg" for face in FACES] for i in range(3)]
    rig = np.tile(np.eye(4), (3, 1, 1))
    rig[:, :3, :3] = Rotation.from_euler("y", [[0], [15], [42]], degrees=True).as_matrix()
    rig[:, 0, 3] = [0, -0.1, -0.3]
    model = split_rigs(build_rig(groups, rig, (1536, 1282), 110))
    shifts = FaceOffsets.create(3, 1.0)
    parents = shifts.parents(model)
    shifts.values[1, 0, :3] = [0.0003, -0.0007, -0.001]
    shifts.values[1, 0, 4] = 0.0003
    shifts.values[1, 3, 0] = 0.001
    shifts.values[2, 5, 3] = -0.0008
    shifts.apply(model, parents)
    model.write_binary(tmp_path)
    loaded = pc.Reconstruction(tmp_path)
    assert loaded.is_valid()
    for j, parent in enumerate(shifts.parents(loaded)):
        np.testing.assert_allclose(parent.matrix(), rig[j, :3], atol=1e-12)
        for k, rotation in enumerate(FACE_FROM_RIG):
            values = shifts.values[j, k]
            expected = rig[j, :3].copy()
            expected[:, 3] -= values[:3]
            expected = rotation @ Rotation.from_rotvec(values[3:]).as_matrix() @ expected
            im = loaded.images[j * 6 + k + 1]
            assert im.frame_id == j + 1
            np.testing.assert_allclose(im.cam_from_world().matrix(), expected, atol=1e-12)

    training = _training_model(loaded)
    assert training.is_valid() and training.num_cameras() == 6
    for idx, im in training.images.items():
        assert im.camera_id == (idx - 1) % 6 + 1
        np.testing.assert_allclose(
            im.cam_from_world().matrix(), loaded.images[idx].cam_from_world().matrix(), atol=1e-12
        )
