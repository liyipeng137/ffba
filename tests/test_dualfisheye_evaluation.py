"""Tests for source-coordinate fairness and independent capture partitioning."""

import sqlite3
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ffba.dualfisheye.evaluation import (
    angular_errors_degrees,
    build_fixed_graph_scene,
    evaluate_source_cross_view,
    evaluate_source_observations,
    partition_tracks,
    reference_source_tracks,
    remap_feature_pixels,
    remap_verified_databases,
    restrict_common_source_domain,
    summarize_errors,
)
from ffba.dualfisheye.geometry import (
    VIEW_NAMES,
    FisheyeCalibration,
    MeiCalibration,
    pinhole_intrinsics,
)
from ffba.dualfisheye.scene import build_rig_reconstruction, write_database_identities


def calibration():
    return FisheyeCalibration(1920, 1920, 959.5, 959.5, 1000.)


def test_feature_reprojection_retains_source_identity_across_models():
    rough = calibration()
    mei = MeiCalibration(width=1920, height=1920, cx=960., cy=962., radius=950.,
                         xi=1.1, focal_pixels=1000., fov_degrees=200.)
    xy = np.array([[512., 512.], [600., 400.], [400., 550.]])
    new_xy, source_uv, valid = remap_feature_pixels(
        xy, rough, mei, pinhole_intrinsics(), "center", 1024
    )
    restored, restored_uv, reverse_valid = remap_feature_pixels(
        new_xy, mei, rough, pinhole_intrinsics(), "center", 1024
    )
    assert valid.all() and reverse_valid.all()
    assert np.max(np.abs(new_xy - xy)) > 1.
    np.testing.assert_allclose(restored, xy, atol=1e-5)
    np.testing.assert_allclose(restored_uv, source_uv, atol=1e-6)


def test_failed_observations_are_in_the_denominator_and_quantiles_are_json_safe():
    result = summarize_errors([1., 2., 3., np.inf], thresholds=(2.,))
    assert result["num_nonfinite"] == 1
    assert result["fraction_within_threshold_all"]["2.0"] == .5
    assert result["p90_all"] is None
    assert result["mean_finite"] == 2.
    np.testing.assert_allclose(angular_errors_degrees(
        [[1., 0., 0.], [0., 0., 0.]], [[0., 1., 0.], [1., 0., 0.]]
    ), [90., np.inf])


def small_scene():
    pycolmap = pytest.importorskip("pycolmap")
    captures = np.arange(3)
    records = [
        {"capture_index": int(capture), "image_id": 10 * capture + 5 * lens + view + 1,
         "sensor_id": 5 * lens + view + 1,
         "image_name": f"{capture}_{lens}_{name}.png"}
        for capture in captures for lens in (0, 1) for view, name in enumerate(VIEW_NAMES)
    ]
    poses = np.repeat(np.eye(4)[None], 3, axis=0)
    poses[:, 0, 3] = [0., -.3, -.6]
    back = np.diag([-1., 1., -1., 1.])
    reconstruction = build_rig_reconstruction(
        records, captures, poses, back, pinhole_intrinsics(), 1024
    )
    xyz = np.array([.2, .1, 5.])
    track = pycolmap.Track()
    for capture in captures:
        for view in (0, 1):
            image_id = 10 * capture + view + 1
            image = reconstruction.images[int(image_id)]
            local = image.cam_from_world().matrix() @ np.r_[xyz, 1.]
            f, cx, cy = reconstruction.cameras[image.camera_id].params
            image.points2D.append(pycolmap.Point2D(local[:2] / local[2] * f + [cx, cy]))
            track.add_element(int(image_id), 0)
    reconstruction.add_point3D(xyz, track)
    return reconstruction


def test_source_evaluation_and_cross_view_use_disjoint_capture_times():
    reconstruction = small_scene()
    cals = [calibration(), calibration()]
    tracks = reference_source_tracks(reconstruction, cals)
    fitting = evaluate_source_observations(reconstruction, tracks, cals, cals)
    assert fitting["source_pixels"]["num_observations"] == 6
    assert fitting["source_pixels"]["p90_all"] < 1e-7
    result = evaluate_source_cross_view(reconstruction, tracks, cals, cals)
    assert not result["independent_of_bae"]
    assert result["source_pixels"]["num_observations"] == 2
    assert result["test_observations_per_frame"] == {2: 2}
    assert result["source_pixels"]["p90_all"] < 1e-5
    # Missing a feature after filtering is a failure, not silently omitted.
    reconstruction.delete_point3D(next(iter(reconstruction.points3D)))
    missing = evaluate_source_observations(reconstruction, tracks, cals)
    assert missing["source_pixels"]["num_nonfinite"] == 6


def test_partition_is_by_entire_track_and_reproducible():
    tracks = [{"reference_point_id": i, "observations": [i]} for i in range(50)]
    train, test = partition_tracks(tracks, .2, 42)
    assert len(train) == 40 and len(test) == 10
    assert not {r["reference_point_id"] for r in train} & {r["reference_point_id"] for r in test}
    assert partition_tracks(tracks, .2, 42) == (train, test)


def test_frozen_scene_contains_only_training_tracks_and_preserves_source_coordinates():
    reconstruction = small_scene()
    cals = [calibration()] * 2
    tracks = reference_source_tracks(reconstruction, cals)
    training = build_fixed_graph_scene(reconstruction, tracks, cals)
    assert len(training.points3D) == 1
    assert evaluate_source_observations(training, tracks, cals)["source_pixels"]["p90_all"] < 1e-5
    excluded = build_fixed_graph_scene(reconstruction, [], cals)
    assert not len(excluded.points3D)
    # Exclusion clears every Point2D->Point3D link, while reference identities
    # remain available to support/test triangulation using poses only.
    assert all(not p.has_point3D() for image in excluded.images.values() for p in image.points2D)
    assert evaluate_source_cross_view(excluded, tracks, cals,
                                      independent_of_bae=True)["source_pixels"]["p90_all"] < 1e-5


def test_common_domain_restriction_keeps_split_ids_and_uses_masks_not_residuals(tmp_path):
    import json

    cv2 = pytest.importorskip("cv2")
    reconstruction = small_scene()
    cals = [calibration()] * 2
    tracks = reference_source_tracks(reconstruction, cals)
    branches = []
    for branch_index in (0, 1):
        prepared = tmp_path / str(branch_index)
        prepared.mkdir()
        records = []
        for image in reconstruction.images.values():
            mask = np.full((1024, 1024), 255, np.uint8)
            if branch_index == 1 and image.image_id == 11:
                x, y = np.floor(image.points2D[0].xy).astype(int)
                mask[y - 1:y + 2, x - 1:x + 2] = 0
            mask_path = f"mask_{image.image_id}.png"
            cv2.imwrite(str(prepared / mask_path), mask)
            records.append({"image_name": image.name, "mask_path": mask_path})
        (prepared / "prepared_manifest.json").write_text(json.dumps({"images": records}))
        branches.append({"reconstruction": reconstruction, "calibrations": cals,
                         "prepared_dir": prepared})
    common, report = restrict_common_source_domain(tracks, branches)
    assert common[0]["reference_point_id"] == tracks[0]["reference_point_id"]
    assert len(common[0]["observations"]) == 5
    assert report["num_observations_removed_by_domain_or_mask"] == 1
    assert not report["residual_filter_used"]
    assert report["split_identities_preserved"]


def test_calibration_continuation_reuses_optimized_xyz_and_excludes_heldout():
    reconstruction = small_scene()
    calibrations = [calibration()] * 2
    tracks = reference_source_tracks(reconstruction, calibrations)
    point_id = next(iter(reconstruction.points3D))
    optimized_xyz = np.array([.5, .2, 6.])
    reconstruction.points3D[point_id].xyz = optimized_xyz
    reused = build_fixed_graph_scene(
        reconstruction, tracks, calibrations, reuse_seed_points=True
    )
    restarted = build_fixed_graph_scene(reconstruction, tracks, calibrations)
    np.testing.assert_array_equal(next(iter(reused.points3D.values())).xyz, optimized_xyz)
    assert np.linalg.norm(next(iter(restarted.points3D.values())).xyz - optimized_xyz) > .5
    for frame_id in reconstruction.frames:
        np.testing.assert_array_equal(reused.frames[frame_id].rig_from_world.matrix(),
                                      reconstruction.frames[frame_id].rig_from_world.matrix())
    excluded = build_fixed_graph_scene(
        reconstruction, [], calibrations, reuse_seed_points=True
    )
    assert not len(excluded.points3D)
    reconstruction.delete_point3D(point_id)
    with pytest.raises(ValueError, match="unreconstructed seed feature"):
        build_fixed_graph_scene(reconstruction, tracks, calibrations, reuse_seed_points=True)


def test_remapped_databases_have_identical_common_graph_and_clear_old_epipolar(tmp_path):
    cv2 = pytest.importorskip("cv2")
    db = tmp_path / "input.db"
    source = sqlite3.connect(db)
    source.execute("CREATE TABLE keypoints(image_id INTEGER PRIMARY KEY,rows INTEGER,cols INTEGER,data BLOB)")
    source.execute("CREATE TABLE matches(pair_id INTEGER PRIMARY KEY,rows INTEGER,cols INTEGER,data BLOB)")
    source.execute("CREATE TABLE two_view_geometries(pair_id INTEGER PRIMARY KEY,rows INTEGER,cols INTEGER,data BLOB,F BLOB,E BLOB,H BLOB,qvec BLOB,tvec BLOB)")
    xy = np.array([[512., 512.], [550., 512.]], dtype=np.float32)
    for image_id in (1, 2):
        source.execute("INSERT INTO keypoints VALUES(?,?,?,?)", (image_id, 2, 2, xy.tobytes()))
    matches = np.array([[0, 0], [1, 1]], dtype=np.uint32)
    pair_id = 2147483647 + 2
    source.execute("INSERT INTO matches VALUES(?,?,?,?)", (pair_id, 2, 2, matches.tobytes()))
    source.execute("INSERT INTO two_view_geometries VALUES(?,?,?,?,?,?,?,?,?)", (pair_id, 2, 2, matches.tobytes(), b"old", b"old", b"old", b"old", b"old"))
    source.commit(); source.close()
    old_dir, new_dir = tmp_path / "old", tmp_path / "new"
    old_dir.mkdir(); new_dir.mkdir()
    mask = np.full((1024, 1024), 255, np.uint8)
    cv2.imwrite(str(old_dir / "mask.png"), mask)
    mask[510:515, 548:553] = 0
    cv2.imwrite(str(new_dir / "mask.png"), mask)
    records = [{"image_id": i, "lens_index": 0, "view_name": "center", "mask_path": "mask.png"} for i in (1, 2)]
    rough_db, exact_db = tmp_path / "rough.db", tmp_path / "exact.db"
    result = remap_verified_databases(
        db, rough_db, exact_db, records, [calibration()] * 2, [calibration()] * 2,
        pinhole_intrinsics(), 1024, old_dir, new_dir,
    )
    assert result["counts"]["features_common_valid"] == 2
    for path in (rough_db, exact_db):
        connection = sqlite3.connect(path)
        rows, data, old_E = connection.execute("SELECT rows,data,E FROM two_view_geometries").fetchone()
        assert rows == 1 and old_E is None
        np.testing.assert_array_equal(np.frombuffer(data, np.uint32).reshape(-1, 2), [[0, 0]])
        connection.close()


def test_registered_pose_triangulation_uses_cleared_geometry_inlier_graph(tmp_path):
    """Old F/E/H can be cleared without losing registered-pose triangulation."""
    pycolmap = pytest.importorskip("pycolmap")
    cv2 = pytest.importorskip("cv2")
    seed = small_scene()
    for point_id in list(seed.points3D):
        seed.delete_point3D(point_id)
    rng = np.random.default_rng(3)
    xyz = rng.uniform([-.5, -.5, 4.], [.5, .5, 6.], (25, 3))
    for image_id in (1, 11, 21):
        image = seed.images[image_id]
        local = np.c_[xyz, np.ones(len(xyz))] @ image.cam_from_world().matrix().T
        f, cx, cy = seed.cameras[image.camera_id].params
        xy = local[:, :2] / local[:, 2:] * f + [cx, cy]
        image.points2D.clear()
        for coordinate in xy:
            image.points2D.append(pycolmap.Point2D(coordinate))
    database_path = tmp_path / "original.db"
    database = pycolmap.Database.open(str(database_path))
    write_database_identities(database, seed)
    for image in seed.images.values():
        xy = np.asarray([point.xy for point in image.points2D], np.float32).reshape(-1, 2)
        database.write_keypoints(image.image_id, xy)
    matches = np.c_[np.arange(25), np.arange(25)].astype(np.uint32)
    for left, right in ((1, 11), (11, 21), (1, 21)):
        geometry = pycolmap.TwoViewGeometry()
        geometry.config = pycolmap.TwoViewGeometryConfiguration.CALIBRATED
        geometry.inlier_matches = matches
        database.write_matches(left, right, matches)
        database.write_two_view_geometry(left, right, geometry)
    database.close()
    mask = np.full((1024, 1024), 255, np.uint8)
    cv2.imwrite(str(tmp_path / "mask.png"), mask)
    records = [{"image_id": image.image_id, "lens_index": (image.camera_id - 1) // 5,
                "view_name": VIEW_NAMES[(image.camera_id - 1) % 5], "mask_path": "mask.png"}
               for image in seed.images.values()]
    remap_verified_databases(
        database_path, tmp_path / "rough.db", tmp_path / "exact.db", records,
        [calibration()] * 2, [calibration()] * 2, pinhole_intrinsics(), 1024,
        tmp_path, tmp_path,
    )
    reader = pycolmap.Database.open(str(tmp_path / "exact.db"))
    assert len(reader.read_two_view_geometry(1, 11).inlier_matches) == 25
    reader.close()
    options = pycolmap.IncrementalPipelineOptions()
    options.min_num_matches = 3
    options.num_threads = 1
    options.extract_colors = False
    options.ba_global_max_refinements = 0
    options.ba_refine_sensor_from_rig = False
    output = tmp_path / "triangulated"
    output.mkdir()
    reconstruction = pycolmap.triangulate_points(
        seed, tmp_path / "exact.db", tmp_path, output,
        clear_points=True, refine_intrinsics=False, options=options,
    )
    assert len(reconstruction.points3D) == 25
    assert reconstruction.compute_num_observations() == 75
