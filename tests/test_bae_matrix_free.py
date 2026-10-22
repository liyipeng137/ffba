"""Ordinary BAE uses the same corrected normal operator as rig BAE."""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _ordinary_scene(camera_model, optimize_intrinsics):
    import pycolmap

    rng = np.random.default_rng(123)
    points = rng.uniform([-1.0, -0.8, 4.0], [1.0, 0.8, 7.0], (80, 3))
    centers = np.array([[0.0, 0.0, 0.0], [0.3, 0.08, 0.02],
                        [0.6, -0.03, 0.05], [0.9, 0.04, 0.03]])
    truth_rotations = Rotation.from_euler(
        "xyz", [[0, 0, 0], [0, 2, 1], [1, 4, 0], [-1, 6, 1]], degrees=True
    ).as_matrix()
    focal = np.array([400.0, 400.0 if camera_model == "SIMPLE_PINHOLE" else 420.0])
    principal = np.array([320.0, 240.0])
    initial_focal = 390.0 if optimize_intrinsics else focal[0]
    params = ([initial_focal, *principal] if camera_model == "SIMPLE_PINHOLE"
              else [*focal, *principal])
    scene = pycolmap.Reconstruction()
    scene.add_camera_with_trivial_rig(pycolmap.Camera(
        camera_id=1, model=camera_model, width=640, height=480, params=params
    ))
    for index, (center, rotation) in enumerate(zip(centers, truth_rotations, strict=True)):
        camera_points = (points - center) @ rotation.T
        xy = camera_points[:, :2] / camera_points[:, 2:] * focal + principal
        initial_center = center.copy()
        initial_rotation = rotation.copy()
        if index:
            initial_center[1:] += rng.normal(scale=0.01, size=2)
            initial_rotation = Rotation.from_rotvec(
                rng.normal(scale=0.002, size=3)
            ).as_matrix() @ rotation
        image = pycolmap.Image(
            image_id=index + 1, camera_id=1, name=f"frame_{index:06d}.png",
            points2D=pycolmap.Point2DList([pycolmap.Point2D(p) for p in xy]),
        )
        scene.add_image_with_trivial_frame(image, pycolmap.Rigid3d(
            pycolmap.Rotation3d(initial_rotation), -initial_rotation @ initial_center
        ))
    for point_index, point in enumerate(points):
        track = pycolmap.Track()
        for image_id in range(1, len(centers) + 1):
            track.add_element(image_id, point_index)
        scene.add_point3D(point + rng.normal(scale=0.01, size=3), track,
                          np.array([point_index, 100, 180], dtype=np.uint8))
    return scene


@pytest.mark.parametrize("camera_model,optimize_intrinsics,robust_loss", [
    ("SIMPLE_PINHOLE", False, "none"),
    ("SIMPLE_PINHOLE", True, "huber"),
    ("PINHOLE", False, "huber"),
])
def test_ordinary_matrix_free_bae_matches_explicit_solution(
    monkeypatch, camera_model, optimize_intrinsics, robust_loss
):
    torch = pytest.importorskip("torch")
    pytest.importorskip("pycolmap")
    if not torch.cuda.is_available():
        pytest.skip("Ordinary BAE convergence comparison requires the test GPU")
    from ffba.runtime import _ensure_gluemap_imports

    _ensure_gluemap_imports()
    from gluemap.estimators.bae_solver import _ensure_bae_runtime, bundle_adjustment_bae

    _ensure_bae_runtime()
    from bae.sparse.spgemm import CuSparse

    results = []
    for matrix_free in (False, True):
        scene = _ordinary_scene(camera_model, optimize_intrinsics)
        colors_before = {key: point.color.copy() for key, point in scene.points3D.items()}
        with monkeypatch.context() as patch:
            if matrix_free:
                def reject_explicit_normal(*args, **kwargs):
                    raise AssertionError("Matrix-free BAE must not materialize J.T @ J")

                patch.setattr(CuSparse, "__call__", reject_explicit_normal)
            kwargs = {"matrix_free_normal": True} if matrix_free else {}
            scene, virtual, report = bundle_adjustment_bae(
                scene, None, {}, max_num_iterations=10, device="cuda",
                optimize_intrinsics=optimize_intrinsics, real_only=True,
                fix_gauge="two_cams", robust_loss=robust_loss, huber_delta=2.0,
                **kwargs,
            )
        assert virtual is None
        assert set(scene.points3D) == set(colors_before)
        for key, point in scene.points3D.items():
            np.testing.assert_array_equal(point.color, colors_before[key])
        assert report["ending_loss"] < report["initial_loss"] * 0.01
        assert report["num_observations_real"] == 320
        assert report["num_observations_virtual"] == 0
        assert report["normal_equations"]["dtype"] == "float64"
        assert report["normal_equations"]["observation_subsampling"] is False
        results.append((scene, report))

    explicit_scene, explicit = results[0]
    implicit_scene, implicit = results[1]
    assert explicit["normal_equations"]["mode"] == "explicit"
    assert implicit["normal_equations"]["mode"] == "matrix_free"
    assert explicit["normal_equations"]["linearizations"] == []
    assert len(implicit["normal_equations"]["linearizations"]) == 10
    assert implicit["gauge_fix"] == explicit["gauge_fix"]
    assert implicit["ending_loss"] == pytest.approx(explicit["ending_loss"], rel=1e-3, abs=1e-8)
    np.testing.assert_allclose(implicit["intrinsics_final"], explicit["intrinsics_final"], atol=1e-4)
    for image_id in explicit_scene.images:
        np.testing.assert_allclose(
            implicit_scene.frames[image_id].rig_from_world.matrix(),
            explicit_scene.frames[image_id].rig_from_world.matrix(), atol=1e-5,
        )
    for point_id in explicit_scene.points3D:
        np.testing.assert_allclose(implicit_scene.points3D[point_id].xyz,
                                   explicit_scene.points3D[point_id].xyz, atol=1e-5)
