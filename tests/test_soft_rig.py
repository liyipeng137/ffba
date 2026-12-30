"""Check that Soft Rig pose corrections survive COLMAP serialization."""

import numpy as np
import pytest
from PIL import Image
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


def test_backproject_export_normalizes_training_views_depths_and_tracks_together(tmp_path):
    pc = pytest.importorskip("pycolmap")
    pytest.importorskip("sfm_tools.pointcloud.backproject")
    from ffba.erp.export import export_scene
    from ffba.erp.scene import FACES, build_rig
    from ffba.erp.soft import split_rigs

    groups = [[tmp_path / f"{i}_{face}.png" for face in FACES] for i in range(3)]
    rig = np.tile(np.eye(4), (3, 1, 1))
    rig[:, 0, 3] = [0, -0.5, -1]
    model = build_rig(groups, rig, (64, 54), 110)
    depths = {}
    for i, image in model.images.items():
        Image.new("RGB", (64, 54), (12, 24, 36)).save(tmp_path / image.name)
        if (i - 1) % 6 < 4:
            depths[i] = np.full((13, 16), 2.0, dtype=np.float32)

    # Three independent captures of a plane at Z=4 give a depth scale of two.
    points = np.array([[x, y, 4.0] for x in (-1, 0, 1) for y in (-1, 0, 1)])
    for i in (1, 7, 13):
        im = model.images[i]
        im.points2D = pc.Image(keypoints=np.stack([im.project_point(p) for p in points])).points2D
    for j, point in enumerate(points):
        track = pc.Track()
        for i in (1, 7, 13):
            track.add_element(i, j)
        model.add_point3D(point, track)
    refined = split_rigs(model)
    out = tmp_path / "scene"
    report = export_scene(refined, tmp_path, depths, out, backproject=True)
    assert refined.num_points3D() == len(points)
    assert report["depth_alignment"]["global_scale"] == pytest.approx(2.0)
    assert report["backproject_points"] > 0 and "tsdf_points" not in report
    scale = report["normalization"]["scale"]
    assert scale == pytest.approx(10)

    trained = pc.Reconstruction(out / "sparse/0")
    assert trained.is_valid() and trained.num_cameras() == 6
    assert trained.num_points3D() == len(points) + report["backproject_points"]
    assert trained.compute_num_observations() == 3 * len(points)
    for i, image in trained.images.items():
        assert (out / "images" / image.name).is_file()
        original = refined.images[i].projection_center()
        expected = original * scale + report["normalization"]["translation"]
        np.testing.assert_allclose(image.projection_center(), expected, atol=1e-10)
        path = out / "depth" / image.name.replace(".png", ".npy")
        if i in depths:
            np.testing.assert_allclose(np.load(path), np.full((54, 64), 4 * scale))
        else:
            assert not path.exists()

    cloud = pc.Reconstruction()
    cloud.import_PLY(str(out / "sparse/0/points3D.ply"))
    assert cloud.num_points3D() == trained.num_points3D()
    np.testing.assert_allclose(
        sorted(tuple(p.xyz) for p in cloud.points3D.values()),
        sorted(tuple(p.xyz) for p in trained.points3D.values()),
        atol=1e-5,
    )
