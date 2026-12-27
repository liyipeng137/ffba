"""Six-face ERP names, camera orientation and four-view depth association."""

import numpy as np
import pytest
from PIL import Image
from scipy.spatial.transform import Rotation


def test_named_horizontal_predictions_build_six_face_rig(tmp_path):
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
            Image.new("RGB", (64, 64)).save(tmp_path / (stem + ".png"))
            if k < 4:
                pose = np.eye(4)
                pose[:3, :3] = (
                    world @ Rotation.from_euler("y", (0, -90, 90, 180)[k], degrees=True).as_matrix()
                )
                pose[:3, 3] = [t, 1, 2]
                poses[stem] = pose
                depths[stem] = {"depth": torch.full((8, 8), float(10 * t + k + 1))}
    names = sorted(poses, reverse=True)
    np.savez(tmp_path / "poses.npz", names=names, camera_to_world=[poses[n] for n in names])
    torch.save(depths, tmp_path / "depths.pth")
    model, z = load_scene(tmp_path, tmp_path / "poses.npz", tmp_path / "depths.pth", 104)
    assert model.num_reg_images() == 18 and len(z) == 12
    for i, im in model.images.items():
        t, k = divmod(i - 1, 6)
        assert im.name == f"floor.1_room_{t:03d}_{faces[k]}.png"
        assert im.frame_id == t + 1 and im.camera_id == k + 1
        assert im.camera.focal_length == pytest.approx(32 / np.tan(np.deg2rad(52)))
        np.testing.assert_allclose(im.projection_center(), [t, 1, 2], atol=1e-10)
        np.testing.assert_allclose(im.cam_from_world().matrix()[2, :3], world @ axes[k], atol=1e-10)
        if k < 4:
            assert np.all(z[i] == 10 * t + k + 1)
        else:
            assert i not in z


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
