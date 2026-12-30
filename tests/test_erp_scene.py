"""Six-face ERP names, camera orientation and four-view depth association."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from scipy.spatial.transform import Rotation


@pytest.mark.parametrize("size,depth_hw,hfov", [((64, 64), (8, 8), 104), ((96, 80), (27, 32), 110)])
def test_named_horizontal_predictions_build_six_face_rig(tmp_path, size, depth_hw, hfov):
    """Unsorted input must not move the next capture's first Z map into a polar slot."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("pycolmap")
    from ffba.erp.scene import load_scene

    faces = ("front", "left", "right", "back", "up", "down")
    axes = np.array([[0, 0, 1], [-1, 0, 0], [1, 0, 0], [0, 0, -1], [0, -1, 0], [0, 1, 0]])
    world = Rotation.from_euler("xyz", [12, -27, 8], degrees=True).as_matrix()
    poses, depths = {}, {}
    for t in (2, 0, 1):
        for k, name in enumerate(faces):
            stem = f"floor.1_room_{t:03d}_{name}"
            Image.new("RGB", size).save(tmp_path / (stem + ".png"))
            if k < 4:
                pose = np.eye(4)
                pose[:3, :3] = (
                    world @ Rotation.from_euler("y", (0, -90, 90, 180)[k], degrees=True).as_matrix()
                )
                pose[:3, 3] = [t, 1, 2]
                poses[stem] = pose
                depths[stem] = {"depth": torch.full(depth_hw, float(10 * t + k + 1))}
    names = sorted(poses, reverse=True)
    np.savez(tmp_path / "poses.npz", names=names, camera_to_world=[poses[n] for n in names])
    torch.save(depths, tmp_path / "depths.pth")
    model, z = load_scene(tmp_path, tmp_path / "poses.npz", tmp_path / "depths.pth", hfov)
    assert model.num_reg_images() == 18 and len(z) == 12
    for i, im in model.images.items():
        t, k = divmod(i - 1, 6)
        assert im.name == f"floor.1_room_{t:03d}_{faces[k]}.png"
        assert im.frame_id == t + 1 and im.camera_id == k + 1
        assert (im.camera.width, im.camera.height) == size
        assert im.camera.focal_length == pytest.approx(size[0] / (2 * np.tan(np.deg2rad(hfov / 2))))
        np.testing.assert_allclose(im.camera.params[1:], np.array(size) / 2)
        np.testing.assert_allclose(im.projection_center(), [t, 1, 2], atol=1e-10)
        np.testing.assert_allclose(im.cam_from_world().matrix()[2, :3], world @ axes[k], atol=1e-10)
        if k < 4:
            assert z[i].shape == depth_hw
            assert np.all(z[i] == 10 * t + k + 1)
        else:
            assert i not in z


def test_colmap_input_preserves_nested_depth_keys_and_opencv_pose(tmp_path, monkeypatch):
    pc = pytest.importorskip("pycolmap")
    from ffba.erp.scene import FACES, build_rig, load_scene

    images = tmp_path / "faces"
    images.mkdir()
    groups = [[images / f"room.1_{i}_{face}.jpg" for face in FACES] for i in range(3)]
    poses = np.tile(np.eye(4), (3, 1, 1))
    poses[:, :3, :3] = Rotation.from_euler("y", [[8], [25], [31]], degrees=True).as_matrix()
    poses[:, 0, 3] = [0, -1, -2]
    expected = build_rig(groups, poses, (64, 54), 110)
    four = pc.Reconstruction()
    four.add_camera_with_trivial_rig(pc.Camera(expected.cameras[1].todict()))
    entries = {}
    for i, image in expected.images.items():
        Image.new("RGB", (64, 54)).save(images / image.name)
        frame, face = divmod(i - 1, 6)
        if face >= 4:
            continue
        name = f"{frame:06d}_{face}/{image.name}"
        four.add_image_with_trivial_frame(
            pc.Image(image_id=100 - i, camera_id=1, name=name), image.cam_from_world()
        )
        z = np.full((13, 16), i, dtype=np.float32)
        entries[name.removesuffix(".jpg")] = {"depth": SimpleNamespace(numpy=z.copy)}
    sparse = tmp_path / "sparse"
    sparse.mkdir()
    four.write_binary(sparse)
    # Only the archive loader needs torch. Keep the actual COLMAP read and rig fit.
    torch = SimpleNamespace(Tensor=SimpleNamespace, load=lambda *args, **kwargs: entries)
    monkeypatch.setitem(sys.modules, "torch", torch)
    model, depths = load_scene(images, sparse, tmp_path / "depths.pth", 110)
    assert len(depths) == 12
    for i, image in model.images.items():
        np.testing.assert_allclose(
            image.cam_from_world().matrix(), expected.images[i].cam_from_world().matrix(), atol=1e-12
        )
        if (i - 1) % 6 < 4:
            np.testing.assert_array_equal(depths[i], i)


def test_rectangular_coverage_uses_face_height_for_bottom_row():
    """A co-visible cell in the last row must not be counted against the width."""
    from ffba.erp.pairs import _coverage, select_sift_pairs
    from ffba.erp.scene import FACE_FROM_RIG

    poses = np.tile(np.eye(4), (2, 1, 1))
    K = np.array([[34.0, 0, 48], [0, 34.0, 40], [0, 0, 1]])
    depths = np.ones((8, 27, 32), dtype=np.float32)
    masks = np.zeros((12, 27, 32), dtype=bool)
    masks[[0, 6], -2:, -3:] = True
    _, ctx = select_sift_pairs(poses, FACE_FROM_RIG, K, depths, masks)
    left, _ = ctx["grids"][0, 6]
    assert np.flatnonzero(left).tolist() == [63]
    pts = np.array([[93.5, 78.5], [94.5, 77.5]])
    assert _coverage(pts, [0, 1], left, ctx["size"]) == 1


def test_hybrid_completes_tracks_without_seeding_isolated_pairs(tmp_path):
    pc = pytest.importorskip("pycolmap")
    from ffba.erp.scene import FACES, build_rig
    from ffba.erp.track_update import prepare_tracks

    groups = [[tmp_path / f"{i}_{face}.png" for face in FACES] for i in range(3)]
    poses = np.tile(np.eye(4), (3, 1, 1))
    poses[:, 0, 3] = [0, -1, -2]
    model = build_rig(groups, poses, 128, 110)
    graph = pc.CorrespondenceGraph()
    xyz = np.array([[0.0, 0.0, 5.0], [1.0, 1.0, 6.0]])
    for i, image in model.images.items():
        if i in (1, 7, 13):
            uv = np.stack([image.project_point(pt) for pt in xyz])
            image.points2D = pc.Image(keypoints=uv).points2D
        graph.add_image(i, image.num_points2D())

    # Point 0 continues into image 13. Point 1 is only matched between 1 and 13.
    for a, b, index in [(1, 7, 0), (7, 13, 0), (1, 13, 1)]:
        matches = np.array([[index, index]], dtype=np.uint32)
        graph.add_two_view_geometry(a, b, pc.TwoViewGeometry(inlier_matches=matches))
    graph.finalize()
    track = pc.Track()
    for i in (1, 7):
        track.add_element(i, 0)
    original = model.add_point3D(xyz[0], track)
    prepare_tracks(model, graph)
    assert model.images[13].point2D(0).point3D_id == original
    assert model.num_points3D() == 1
    assert model.compute_num_observations() == 3
