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
