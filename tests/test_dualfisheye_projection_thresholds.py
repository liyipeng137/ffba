"""Keep the same ray tolerances when output size or projection FOV changes."""

import json
from copy import deepcopy

import cv2
import numpy as np
import pytest

from ffba.dualfisheye.geometry import VIEW_NAMES, pinhole_intrinsics
from ffba.dualfisheye.matching import build_candidate_pairs, extract_and_match_sift
from ffba.dualfisheye.resolution import projection_pixel_scale
from ffba.dualfisheye.scene import build_rig_reconstruction, write_database_identities


def test_candidates_use_actual_projection_fov():
    from scipy.spatial.transform import Rotation

    poses = np.repeat(np.eye(4)[None], 2, axis=0)
    poses[1, :3, :3] = Rotation.from_euler("y", 120, degrees=True).as_matrix()
    records = [{"capture_index": capture, "lens_index": 0} for capture in (0, 1)]
    narrow, _ = build_candidate_pairs(records, poses, projection_fov=90)
    wide, _ = build_candidate_pairs(records, poses, projection_fov=110)
    assert narrow.shape == (0, 2)
    assert wide.tolist() == [[0, 1]]
    with pytest.raises(ValueError, match="Projection FOV"):
        build_candidate_pairs(records, poses, projection_fov=180)


def _rig_fixture(tmp_path, *, scale=2.0, with_tracks=True):
    pycolmap = pytest.importorskip("pycolmap")
    prepared, matching = tmp_path / "prepared", tmp_path / "matching"
    matching.mkdir()
    size, records = 128, []
    pixels = np.random.default_rng(9).integers(0, 256, (size, size, 3), dtype=np.uint8)
    for capture in (0, 1):
        for lens in (0, 1):
            for index, view in enumerate(VIEW_NAMES):
                name = f"camera{lens + 1}/{view}/{capture}.png"
                record = {"image_id": len(records) + 1, "source_image_id": len(records) + 1,
                          "capture_index": capture, "lens_index": lens, "view_name": view,
                          "sensor_id": lens * 5 + index + 1, "image_name": name,
                          "path": f"images/{name}", "mask_path": f"masks/{name}.png"}
                records.append(record)
                for relative, value in ((record["path"], pixels),
                                        (record["mask_path"], np.full((size, size), 255, np.uint8))):
                    target = prepared / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    assert cv2.imwrite(str(target), value)
    focal = float(pinhole_intrinsics(1024, 110)[0, 0]) * scale
    K = np.array([[focal, 0, size / 2], [0, focal, size / 2], [0, 0, 1]])
    poses = np.repeat(np.eye(4)[None], 2, axis=0)
    poses[1, 0, 3] = 0.01
    back = np.diag([-1.0, 1.0, -1.0, 1.0])
    keypoints = [np.empty((0, 2), np.float32) for _ in records]
    xyz = np.column_stack((np.linspace(-0.005, 0.005, 60), np.zeros(60), np.full(60, 5.0)))
    for index in (0, 10):
        local = xyz + poses[index // 10, :3, 3]
        keypoints[index] = (local[:, :2] / local[:, 2:3] * focal + size / 2).astype(np.float32)
    scene = build_rig_reconstruction(records, [0, 1], poses, back, K, size, keypoints)
    if with_tracks:
        for index, point in enumerate(xyz):
            track = pycolmap.Track()
            track.add_element(1, index)
            track.add_element(11, index)
            scene.add_point3D(point, track)
    manifest = {"images": records, "fingerprint": "pixel-scaling", "work_size": size,
                "work_intrinsics": K.tolist()}
    (prepared / "prepared_manifest.json").write_text(json.dumps(manifest))
    (matching / "active_images.json").write_text(json.dumps(records))
    np.savez(matching / "active_initialization.npz", capture_indices=[0, 1],
             rig_from_world=poses, back_from_rig=back, intrinsics=K)
    database = pycolmap.Database.open(str(matching / "database_sift.db"))
    try:
        write_database_identities(database, scene)
        for record, points in zip(records, keypoints, strict=True):
            database.write_keypoints(record["image_id"], points)
    finally:
        database.close()
    return prepared, matching, records, scene, manifest


def test_sift_verification_uses_work_pixel_sampling(tmp_path, monkeypatch):
    import pycolmap

    prepared, _matching, records, scene, manifest = _rig_fixture(tmp_path, with_tracks=False)
    calls = []
    monkeypatch.setattr(pycolmap, "match_image_pairs", lambda **kwargs: calls.append(kwargs))
    output = tmp_path / "sift"
    _, report = extract_and_match_sift(prepared, output, records, scene,
                                       np.array([[0, 10]]), device="cpu")
    assert len(calls) == 1
    options = calls[0]["verification_options"]
    assert options.ransac.max_error == pytest.approx(8.0)
    assert options.watermark_detection_max_error == pytest.approx(8.0)
    assert options.stationary_matches_max_error == pytest.approx(8.0)
    assert options.detect_watermark is True
    assert options.filter_stationary_matches is False
    assert options.watermark_border_size == pytest.approx(0.1)
    assert report["verification_max_error_pixels"] == pytest.approx(8.0)
    assert json.loads((output / "sift_configuration.json").read_text())["projection_pixel_scale"] == pytest.approx(
        projection_pixel_scale(manifest))


@pytest.mark.parametrize("filter_type,threshold", [("angular", 1.0), ("normalized", 0.01), ("pixel", 4.0)])
def test_refinement_scales_only_work_pixel_units(tmp_path, monkeypatch, filter_type, threshold):
    import pycolmap
    from ffba.dualfisheye import reconstruction as refine
    from ffba.reconstruction import tracks

    prepared, matching, _records, scene, _manifest = _rig_fixture(tmp_path)
    triangulation, recovery, huber, filters = [], [], [], []

    def triangulate(*args, **kwargs):
        triangulation.append(kwargs["options"].triangulation)
        return deepcopy(scene)

    def bae(model, **kwargs):
        huber.append((kwargs["huber_delta"], kwargs["residual_pixel_scale"]))
        return model, {}

    monkeypatch.setattr(pycolmap, "triangulate_points", triangulate)
    monkeypatch.setattr(refine, "repair_outlying_capture_poses",
                        lambda *args: recovery.append(args[2]) or {})
    monkeypatch.setattr(refine, "prune_duplicate_observations", lambda *args: {})
    monkeypatch.setattr(refine, "bundle_adjust_rig", bae)
    monkeypatch.setattr(tracks, "run_select_tracks", lambda *args, **kwargs: {})
    monkeypatch.setattr(tracks, "run_reprojection_filter_with_stats",
                        lambda model, kind, value: filters.append((kind, value)) or {})
    _, report = refine.refine_rig_database(matching, prepared, tmp_path / "reconstruction",
        outer_iterations=3, huber_delta=2.0, final_huber_delta=3.0,
        filter_error_type=filter_type, filter_error_threshold=threshold,
        device="cpu", export_downstream=False, debug_print=False)
    assert recovery == pytest.approx([2.0])
    assert huber == [(8.0, 2.0), (4.0, 2.0), (6.0, 2.0)]
    assert [options.merge_max_reproj_error for options in triangulation] == [30.0] * 3
    assert [options.complete_max_reproj_error for options in triangulation] == [30.0] * 3
    assert [options.create_max_angle_error for options in triangulation] == [4.0, 2.0, 2.0]
    effective = threshold * (2 if filter_type == "pixel" else 1)
    assert filters == [(filter_type, effective * 2), (filter_type, effective * 2),
                       (filter_type, effective), ("pixel", 8.0)]
    assert report["pixel_thresholds"]["capture_pose_recovery_virtual_ransac"] == 6.0
    assert report["pixel_thresholds"]["first_huber_delta"] == 8.0


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("max_error", [4.0, 8.0])
def test_loma_serial_and_parallel_geometry_use_supplied_work_pixel_threshold(monkeypatch, workers, max_error):
    import pycolmap
    from ffba.matching import loma

    seen = []

    def estimate(*args):
        options = args[-1]
        seen.append((options.ransac.max_error, options.watermark_detection_max_error,
                     options.stationary_matches_max_error))
        assert options.detect_watermark is True
        assert options.filter_stationary_matches is False
        assert options.watermark_border_size == pytest.approx(0.1)
        return pycolmap.TwoViewGeometry()

    class Backend:
        metadata = {}

        def synchronize(self):
            pass

        def extract(self, path):
            return {"keypoints": np.array([[10, 20], [20, 30]], np.float32),
                    "image_size_hw": (64, 64)}

        def match(self, *args):
            return np.array([[0, 0], [1, 1]], np.uint32), np.ones(2)

    monkeypatch.setattr(pycolmap, "estimate_two_view_geometry", estimate)
    K = pinhole_intrinsics(64, 110)
    result = loma.run_loma_prior(["0.png", "1.png", "2.png"], (64, 64), [K] * 3,
        [{"pair": [0, 1], "sift_support": "untried"},
         {"pair": [0, 2], "sift_support": "untried"}], backend=Backend(), device="cpu",
        geometry_workers=workers, geometry_max_error=max_error)
    assert seen == [(max_error, max_error, max_error)] * 2
    options = result.stats["geometry_options"]
    assert options["ransac"]["max_error"] == max_error
    assert options["watermark_detection_max_error"] == max_error
    assert options["stationary_matches_max_error"] == max_error


@pytest.mark.parametrize("max_error", [0, -1, float("nan"), True])
def test_loma_rejects_invalid_pixel_verification_threshold(max_error):
    from ffba.matching.loma import run_loma_prior

    with pytest.raises(ValueError, match="geometry_max_error"):
        run_loma_prior([], (64, 64), [], [], geometry_max_error=max_error)


def test_rig_residual_and_robust_loss_keep_same_units_for_visible_and_behind_camera_points():
    torch = pytest.importorskip("torch")
    from ffba.dualfisheye.bae import make_rig_model
    from ffba.runtime import _ensure_gluemap_imports

    _ensure_gluemap_imports()
    from gluemap.estimators.bae_solver import _ensure_bae_runtime

    runtime = _ensure_bae_runtime()
    identity = torch.tensor([[0, 0, 0, 0, 0, 0, 1]], dtype=torch.float64)
    points = torch.tensor([[0.2, 0.1, 4.0], [0.1, 0.1, -4.0]], dtype=torch.float64)
    outputs = []
    for scale in (1.0, 2.0):
        model = make_rig_model(runtime, huber_delta=2 * scale, residual_pixel_scale=scale)(
            identity, points, identity)
        data = {
            "camera_indices": torch.zeros(2, dtype=torch.int64),
            "point_indices": torch.arange(2),
            "back_indices": torch.zeros(2, dtype=torch.int64),
            "rear_mask": torch.zeros((2, 1), dtype=torch.bool),
            "view_rotations": torch.eye(3, dtype=torch.float64)[None].repeat(2, 1, 1),
            "intrinsics": torch.tensor([[100, 100, 64, 64]] * 2, dtype=torch.float64) * scale,
            "points_2d": torch.tensor([[65, 65]] * 2, dtype=torch.float64) * scale,
        }
        values = []
        for residual in (model.raw(data), model(data)):
            value = residual.tensor() if hasattr(residual, "tensor") else residual
            values.append(value.detach().numpy())
        outputs.append(values)
    for original, resized in zip(*outputs, strict=True):
        np.testing.assert_allclose(resized, original * 2, rtol=1e-12, atol=1e-12)
    assert outputs[0][0][1].tolist() == [5000.0, 5000.0]


def test_real_watermark_detection_requires_translation_tolerance_to_scale():
    """Keep classification at doubled sampling, where fixed 4 px changes it."""
    pycolmap = pytest.importorskip("pycolmap")
    rng = np.random.default_rng(0)
    count = 300
    first = np.column_stack((rng.uniform(5, 80, count), rng.uniform(20, 1004, count)))
    second = first + np.column_stack((np.full(count, 30.), rng.uniform(-7.5, 7.5, count)))
    matches = np.column_stack((np.arange(count), np.arange(count))).astype(np.uint32)
    outputs = []
    for scale, watermark_error in ((.5, 4.), (1., 4.), (1., 8.)):
        camera = pycolmap.Camera(model="SIMPLE_PINHOLE", width=int(1024 * scale),
            height=int(1024 * scale), params=[400 * scale, 512 * scale, 512 * scale])
        options = pycolmap.TwoViewGeometryOptions()
        options.ransac.max_error = 8 * scale
        options.ransac.random_seed = 42
        options.force_H_use = True
        options.watermark_detection_max_error = watermark_error
        geometry = pycolmap.estimate_two_view_geometry(
            camera, first * scale, camera, second * scale, matches, options)
        outputs.append(geometry)
    assert int(outputs[0].config) == int(outputs[2].config) == int(pycolmap.TwoViewGeometryConfiguration.WATERMARK)
    assert int(outputs[1].config) != int(pycolmap.TwoViewGeometryConfiguration.WATERMARK)
    np.testing.assert_array_equal(outputs[0].inlier_matches, outputs[2].inlier_matches)
