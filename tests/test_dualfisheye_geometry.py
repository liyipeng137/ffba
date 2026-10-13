import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ffba.dualfisheye.geometry import (
    VIEW_NAMES,
    FisheyeCalibration,
    build_projection_maps,
    expand_rig_poses,
    project_lens_rays,
    source_pixels_to_rays,
    view_rotations,
)
from ffba.dualfisheye.preparation import collect_pairs, prepare_dataset


def test_anisotropic_opencv_fisheye_calibration_matches_native_projection():
    import pycolmap

    calibration = FisheyeCalibration(
        1920,
        1920,
        959.5,
        959.5,
        1000,
        distortion=(0.02, -0.01, 0.003, -0.0005),
        focal_pixels=604.0,
        focal_y_pixels=616.0,
    )
    rays = np.array([[0.2, -0.1, 1.0], [1.0, 0.2, 0.1], [-1.0, -0.2, 0.2]])
    xy, valid = project_lens_rays(rays, calibration)
    assert valid.all()
    recovered = source_pixels_to_rays(xy, calibration)
    np.testing.assert_allclose(
        recovered, rays / np.linalg.norm(rays, axis=-1, keepdims=True), atol=1e-9
    )
    camera = pycolmap.Camera(
        model="OPENCV_FISHEYE",
        width=1920,
        height=1920,
        params=[604.0, 616.0, 960.0, 960.0, *calibration.distortion],
    )
    np.testing.assert_allclose(camera.img_from_cam(rays), xy + 0.5, atol=1e-8)


def test_fisheye_ray_roundtrip_including_behind_lens_plane():
    calibration = FisheyeCalibration(
        240, 240, 119.5, 119.5, 110, distortion=(0.01, -0.002, 0, 0)
    )
    angles = np.deg2rad([0, 30, 70, 95, 99])
    rays = np.stack([np.sin(angles), np.zeros_like(angles), np.cos(angles)], axis=-1)
    uv, valid = project_lens_rays(rays, calibration)
    assert valid.all()
    recovered = source_pixels_to_rays(uv, calibration)
    np.testing.assert_allclose(recovered, rays, atol=1e-9)


def test_projection_layout_has_expected_axes_and_pixel_centres():
    rotations = view_rotations()
    expected = {
        "center": [0, 0, 1],
        "left": [-1, 0, 1],
        "right": [1, 0, 1],
        "up": [0, -1, 1],
        "down": [0, 1, 1],
    }
    calibration = FisheyeCalibration(240, 240, 119.5, 119.5, 110)
    maps = build_projection_maps(calibration, 101)
    for name, axis in expected.items():
        axis = np.asarray(axis) / np.linalg.norm(axis)
        np.testing.assert_allclose(rotations[name][:, 2], axis, atol=1e-12)
        u, v, valid = maps[name]
        recovered = source_pixels_to_rays(np.array([u[50, 50], v[50, 50]]), calibration)
        np.testing.assert_allclose(recovered, axis, atol=1e-7)
        assert valid[50, 50]


def test_rig_expansion_preserves_each_lens_centre_and_shared_baseline():
    rig_poses = np.repeat(np.eye(4)[None], 3, axis=0)
    rig_poses[:, :3, :3] = Rotation.from_euler(
        "xyz", [[0, 0, 0], [20, 40, 10], [-30, 90, 40]], degrees=True
    ).as_matrix()
    rig_poses[:, :3, 3] = [[0, 0, 0], [1, -2, 3], [-1, 0.2, 4]]
    back = np.eye(4)
    back[:3, :3] = Rotation.from_euler("y", 175, degrees=True).as_matrix()
    back[:3, 3] = [0.02, 0.01, -0.05]
    expanded = expand_rig_poses(rig_poses, back)
    centres = np.linalg.inv(expanded)[..., :3, 3]
    np.testing.assert_allclose(
        centres, np.repeat(centres[:, :, :1], 5, axis=2), atol=1e-12
    )
    relative = expanded[:, 1, 0] @ np.linalg.inv(expanded[:, 0, 0])
    np.testing.assert_allclose(relative, np.repeat(back[None], 3, axis=0), atol=1e-12)
    assert np.linalg.norm(centres[0, 0, 0] - centres[0, 1, 0]) > 0.01


def test_pair_collection_rejects_missing_and_duplicate_capture(tmp_path):
    for lens in ("camera1", "camera2"):
        (tmp_path / lens).mkdir()
    (tmp_path / "camera1/001.jpg").touch()
    with pytest.raises(ValueError, match="Unpaired"):
        collect_pairs(tmp_path)
    (tmp_path / "camera2/001.jpg").touch()
    assert len(collect_pairs(tmp_path)) == 1
    (tmp_path / "camera1/001.png").touch()
    with pytest.raises(ValueError, match="Duplicate"):
        collect_pairs(tmp_path)


def test_preparation_identity_masks_and_config_cache(tmp_path):
    source, output = tmp_path / "source", tmp_path / "output"
    for lens in ("camera1", "camera2"):
        (source / lens).mkdir(parents=True)
        image = np.full((240, 240, 3), 180, np.uint8)
        cv2.imwrite(str(source / lens / "001.png"), image)

    class Masker:
        def mask_views(self, images):
            masks = [np.zeros(image.shape[:2], np.uint8) for image in images]
            masks[0][30:50, 30:50] = 255
            return masks

    manifest = prepare_dataset(
        source, output, size=80, masker=Masker(), mask_config={"mock": True}
    )
    assert len(manifest["captures"]) == 1
    assert len(manifest["images"]) == 10
    assert [r["image_id"] for r in manifest["images"]] == list(range(1, 11))
    assert [r["sensor_id"] for r in manifest["images"]] == list(range(1, 11))
    assert {r["view_name"] for r in manifest["images"]} == set(VIEW_NAMES)
    first = manifest["images"][0]
    mask = cv2.imread(str(output / first["mask_path"]), cv2.IMREAD_GRAYSCALE)
    assert mask[40, 40] == 0
    assert mask[20, 20] == 255
    assert (
        prepare_dataset(
            source, output, size=80, masker=Masker(), mask_config={"mock": True}
        )
        == manifest
    )
    with pytest.raises(ValueError, match="differs"):
        prepare_dataset(
            source, output, size=90, masker=Masker(), mask_config={"mock": True}
        )
