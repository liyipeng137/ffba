"""Final point cleanup uses the surviving tracks and the physical rig trajectory."""

import json
from copy import deepcopy

import numpy as np
import pytest

from ffba.dualfisheye.geometry import VIEW_NAMES, pinhole_intrinsics
from ffba.dualfisheye.scene import build_rig_reconstruction, sensor_id


def _scene(centres, *, back_baseline=0.0):
    pytest.importorskip("pycolmap")
    centres = np.asarray(centres, dtype=float).reshape(-1, 3)
    records = [
        {
            "capture_index": capture,
            "image_id": 10 * capture + 5 * lens + view + 1,
            "sensor_id": 5 * lens + view + 1,
            "image_name": f"camera{lens + 1}/{name}/{capture}.png",
        }
        for capture in range(len(centres))
        for lens in (0, 1)
        for view, name in enumerate(VIEW_NAMES)
    ]
    poses = np.repeat(np.eye(4)[None], len(centres), axis=0)
    poses[:, :3, 3] = -centres
    back = np.diag([-1.0, 1.0, -1.0, 1.0])
    back[0, 3] = back_baseline
    model = build_rig_reconstruction(
        records, np.arange(len(centres)), poses, back, pinhole_intrinsics(1024), 1024
    )
    return model


def _point(model, xyz, image_ids):
    import pycolmap

    xyz = np.asarray(xyz, dtype=float)
    track = pycolmap.Track()
    for image_id in image_ids:
        image = model.images[image_id]
        local = image.cam_from_world().matrix() @ np.r_[xyz, 1.0]
        focal, cx, cy = model.cameras[image.camera_id].params
        xy = local[:2] / local[2] * focal + [cx, cy]
        index = len(image.points2D)
        image.points2D.append(pycolmap.Point2D(xy))
        track.add_element(image_id, index)
    return model.add_point3D(xyz, track)


def _snapshot(model):
    return {
        "cameras": {
            camera_id: (camera.model, camera.width, camera.height, camera.params.copy())
            for camera_id, camera in model.cameras.items()
        },
        "frames": {
            frame_id: frame.rig_from_world.matrix().copy()
            for frame_id, frame in model.frames.items()
        },
        "sensors": {
            camera_id: model.rigs[1].sensor_from_rig(sensor_id(camera_id)).matrix().copy()
            for camera_id in range(2, 11)
        } if model.rigs else {},
        "images": {
            image_id: (
                image.camera_id,
                image.frame_id,
                image.name,
                image.cam_from_world().matrix().copy(),
                np.array([point.xy for point in image.points2D]),
            )
            for image_id, image in model.images.items()
        },
        "points": {
            point_id: (
                point.xyz.copy(),
                [(element.image_id, element.point2D_idx) for element in point.track.elements],
            )
            for point_id, point in model.points3D.items()
        },
    }


def _assert_unchanged_geometry(model, before):
    after = _snapshot(model)
    for category in ("cameras", "frames", "sensors", "images"):
        assert after[category].keys() == before[category].keys()
        for key, expected in before[category].items():
            actual = after[category][key]
            if category in ("frames", "sensors"):
                np.testing.assert_array_equal(actual, expected)
            else:
                for got, wanted in zip(actual, expected, strict=True):
                    np.testing.assert_array_equal(got, wanted)
    for point_id, (xyz, track) in after["points"].items():
        np.testing.assert_array_equal(xyz, before["points"][point_id][0])
        assert track == before["points"][point_id][1]


def _assert_observation_links(model):
    linked = set()
    for point_id, point in model.points3D.items():
        for element in point.track.elements:
            image = model.images[element.image_id]
            assert image.points2D[element.point2D_idx].point3D_id == point_id
            linked.add((element.image_id, element.point2D_idx))
    for image_id, image in model.images.items():
        for index, point2D in enumerate(image.points2D):
            assert point2D.has_point3D() == ((image_id, index) in linked)
    assert model.compute_num_observations() == len(linked)


def test_rechecks_current_track_after_large_baseline_observation_was_removed():
    from ffba.dualfisheye.point_filter import filter_final_points

    model = _scene([[0, 0, 0], [0.0001, 0, 0], [2, 0, 0]])
    degraded = _point(model, [0, 0, 10], [1, 11, 21])
    strong = _point(model, [0.1, 0, 10], [1, 21])
    before_removal = deepcopy(model)
    filter_final_points(before_removal, max_distance_ratio=0)
    assert degraded in before_removal.points3D

    lost = model.points3D[degraded].track.elements[-1]
    model.delete_observation(lost.image_id, lost.point2D_idx)
    report = filter_final_points(model, max_distance_ratio=0)

    assert set(model.points3D) == {strong}
    assert report["stage"] == "after_ba_and_observation_filters"
    assert report["before"] == {"points3D": 2, "observations": 4}
    assert report["after"] == {"points3D": 1, "observations": 2}
    assert report["triangulation_angle"]["removed_points"] == 1
    assert report["triangulation_angle"]["removed_observations"] == 2
    assert report["distance"]["enabled"] is False
    _assert_observation_links(model)


def test_same_physical_lens_views_do_not_supply_triangulation_baseline():
    from ffba.dualfisheye.point_filter import filter_final_points

    model = _scene([[0, 0, 0], [1, 0, 0]])
    same_lens = _point(model, [0.2, 0.3, 5], [1, 2, 3, 4, 5])
    temporal = _point(model, [0.2, 0.3, 5], [1, 11])

    filter_final_points(model, max_distance_ratio=0)

    assert same_lens not in model.points3D
    assert temporal in model.points3D
    _assert_observation_links(model)


def test_native_angle_semantics_reject_nearly_opposing_collinear_rays():
    from ffba.dualfisheye.point_filter import filter_final_points

    model = _scene([[-1, 0, 0], [1, 0, 0]])
    opposing = _point(model, [0, 0, 0.0001], [1, 11])
    well_conditioned = _point(model, [0, 0, 1], [1, 11])

    filter_final_points(model, max_distance_ratio=0)

    assert opposing not in model.points3D
    assert well_conditioned in model.points3D


def test_angle_and_distance_clean_different_points_and_preserve_survivor_geometry(tmp_path):
    import pycolmap
    from ffba.dualfisheye.point_filter import filter_final_points

    model = _scene([[0, 0, 0], [0.0001, 0, 0], [2, 0, 0]])
    near_weak = _point(model, [0, 0, 1], [1, 11])
    far_strong = _point(model, [0, 0, 110], [1, 21])
    survivor = _point(model, [0, 0, 5], [1, 21])
    before = _snapshot(model)

    report = filter_final_points(model)

    assert set(model.points3D) == {survivor}
    assert near_weak not in model.points3D
    assert far_strong not in model.points3D
    assert report["triangulation_angle"]["removed_points"] == 1
    assert report["distance"]["removed_points"] == 1
    assert report["removed_points"] == 2
    assert report["removed_observations"] == 4
    assert report["triangulation_angle"]["after"] == report["distance"]["before"]
    assert report["distance"]["after"] == report["after"]
    json.dumps(report, allow_nan=False)
    _assert_unchanged_geometry(model, before)
    _assert_observation_links(model)
    model.write(str(tmp_path))
    loaded = pycolmap.Reconstruction(str(tmp_path))
    _assert_unchanged_geometry(loaded, before)
    _assert_observation_links(loaded)


def test_distance_can_be_disabled_independently_of_angle():
    from ffba.dualfisheye.point_filter import filter_final_points

    model = _scene([[0, 0, 0], [2, 0, 0]])
    far = _point(model, [0, 0, 110], [1, 11])
    report = filter_final_points(model, max_distance_ratio=0)
    assert far in model.points3D
    assert report["distance"]["enabled"] is False
    assert report["distance"]["applied"] is False


def test_distance_uses_physical_centres_without_virtual_view_percentile_weighting():
    from ffba.dualfisheye.point_filter import filter_final_points

    model = _scene([[-2, 0, 0], [0, 0, 0], [3, 0, 0]], back_baseline=0.7)
    inside = _point(model, [0.35, 0, 59.9], [1, 21])
    outside = _point(model, [0.35, 0, 60.1], [1, 21])

    report = filter_final_points(model, min_tri_angle=0)

    # Six physical centres give D=6; repeating the ten virtual views gives 6.7.
    assert report["distance"]["num_physical_camera_centres"] == 6
    assert report["distance"]["trajectory_diameter90"] == pytest.approx(6.0)
    assert set(model.points3D) == {inside}
    assert outside not in model.points3D


def test_distance_includes_registered_frames_without_point_observations():
    from ffba.dualfisheye.point_filter import filter_final_points

    model = _scene([[0, 0, 0], [1, 0, 0], [2, 0, 0], [100, 0, 0]])
    near_unobserved_camera = _point(model, [100, 0, 1], [1, 11])
    far_from_every_camera = _point(model, [100, 0, 2], [1, 11])

    report = filter_final_points(model, min_tri_angle=0, max_distance_ratio=0.01)

    assert report["distance"]["num_physical_camera_centres"] == 8
    assert report["distance"]["trajectory_diameter90"] == pytest.approx(197.0)
    assert set(model.points3D) == {near_unobserved_camera}
    assert far_from_every_camera not in model.points3D


def test_unregistered_frames_do_not_set_the_distance_scale():
    from ffba.dualfisheye.point_filter import filter_final_points

    model = _scene([[0, 0, 0], [1, 0, 0], [100, 0, 0]])
    far = _point(model, [0, 0, 20], [1, 11])
    model.deregister_frame(3)

    report = filter_final_points(model, min_tri_angle=0)

    assert report["distance"]["num_physical_camera_centres"] == 4
    assert report["distance"]["trajectory_diameter90"] == pytest.approx(1)
    assert far not in model.points3D


def test_distance_cutoff_is_strict_and_both_switches_off_are_noop():
    from ffba.dualfisheye.point_filter import filter_final_points

    model = _scene([[-1, 0, 0], [1, 0, 0]])
    boundary = _point(model, [-1, 0, 20], [1, 11])
    outside = _point(model, [-1, 0, 20.001], [1, 11])
    before = _snapshot(model)
    report = filter_final_points(model, min_tri_angle=0, max_distance_ratio=0)
    assert report["removed_points"] == report["removed_observations"] == 0
    assert set(model.points3D) == {boundary, outside}
    _assert_unchanged_geometry(model, before)

    report = filter_final_points(model, min_tri_angle=0, max_distance_ratio=10)
    assert report["distance"]["trajectory_diameter90"] == pytest.approx(2)
    assert set(model.points3D) == {boundary}


@pytest.mark.parametrize("scale,translation", [(0.001, [2, -3, 8]), (1000, [-2e5, 4e4, 1e5])])
def test_point_selection_is_equivariant_to_world_scale_and_translation(scale, translation):
    import pycolmap
    from ffba.dualfisheye.point_filter import filter_final_points

    model = _scene([[-2, 0, 0], [0, 0, 0], [3, 0, 0]], back_baseline=0.7)
    _point(model, [0.35, 0, 59.9], [1, 21])
    _point(model, [0.35, 0, 60.1], [1, 21])
    transformed = deepcopy(model)
    transformed.transform(pycolmap.Sim3d(scale, pycolmap.Rotation3d(), translation))

    original_report = filter_final_points(model, min_tri_angle=0)
    moved_report = filter_final_points(transformed, min_tri_angle=0)

    assert set(transformed.points3D) == set(model.points3D)
    assert moved_report["distance"]["trajectory_diameter90"] == pytest.approx(
        original_report["distance"]["trajectory_diameter90"] * scale
    )
    assert moved_report["removed_points"] == original_report["removed_points"]


@pytest.mark.parametrize("min_angle", [-1, 90.01, float("nan"), float("inf"), True, "1"])
def test_invalid_angle_rejected_before_model_mutation(min_angle):
    from ffba.dualfisheye.point_filter import filter_final_points

    model = _scene([[0, 0, 0], [1, 0, 0]])
    _point(model, [0, 0, 5], [1, 11])
    before = _snapshot(model)
    with pytest.raises(ValueError, match="min_tri_angle"):
        filter_final_points(model, min_tri_angle=min_angle)
    _assert_unchanged_geometry(model, before)
    _assert_observation_links(model)


@pytest.mark.parametrize("ratio", [-1, float("nan"), float("inf"), True, "10"])
def test_invalid_distance_ratio_rejected_before_model_mutation(ratio):
    from ffba.dualfisheye.point_filter import filter_final_points

    model = _scene([[0, 0, 0], [1, 0, 0]])
    _point(model, [0, 0, 5], [1, 11])
    before = _snapshot(model)
    with pytest.raises(ValueError, match="max_distance_ratio"):
        filter_final_points(model, max_distance_ratio=ratio)
    _assert_unchanged_geometry(model, before)
    _assert_observation_links(model)


def test_empty_model_and_zero_diameter_skip_distance_without_nonfinite_report():
    import pycolmap
    from ffba.dualfisheye.point_filter import filter_final_points

    empty_report = filter_final_points(pycolmap.Reconstruction())
    assert empty_report["before"] == empty_report["after"] == {
        "points3D": 0, "observations": 0
    }
    assert empty_report["distance"]["applied"] is False
    assert empty_report["distance"]["reason"]
    json.dumps(empty_report, allow_nan=False)

    model = _scene([[2, 3, 4], [2, 3, 4]])
    point = _point(model, [2, 3, 1e12], [1, 11])
    report = filter_final_points(model, min_tri_angle=0)
    assert point in model.points3D
    assert report["distance"]["applied"] is False
    assert report["distance"]["reason"]
    assert report["distance"]["trajectory_diameter90"] == 0
    json.dumps(report, allow_nan=False)
    _assert_observation_links(model)


def test_numeric_scalar_parameters_and_inclusive_angle_upper_bound():
    from ffba.dualfisheye.point_filter import filter_final_points

    model = _scene([[0, 0, 0], [1, 0, 0]])
    point = _point(model, [0, 0, 5], [1, 11])
    report = filter_final_points(
        model, min_tri_angle=np.float64(90), max_distance_ratio=np.int64(0)
    )
    assert point not in model.points3D
    assert report["triangulation_angle"]["min_degrees"] == 90


def test_refinement_filters_once_after_last_ba_and_observation_cleanup(tmp_path, monkeypatch):
    import cv2
    import pycolmap
    from ffba.dualfisheye import reconstruction as refine
    from ffba.dualfisheye.scene import write_database_identities
    from ffba.reconstruction import tracks

    prepared, matching, output = [tmp_path / name for name in ("prepared", "matching", "refined")]
    matching.mkdir()
    scene = _scene([[0, 0, 0], [1, 0, 0]])
    for x in np.linspace(-0.1, 0.1, 60):
        _point(scene, [x, 0, 5], [1, 11])
    records = []
    for image_id, image in sorted(scene.images.items()):
        record = {
            "image_id": image_id, "source_image_id": image_id,
            "capture_index": image.frame_id - 1, "sensor_id": image.camera_id,
            "image_name": image.name, "path": f"images/{image.name}",
            "mask_path": f"masks/{image.name}.png",
        }
        records.append(record)
        for key, pixels in (
            ("path", np.zeros((1024, 1024, 3), np.uint8)),
            ("mask_path", np.full((1024, 1024), 255, np.uint8)),
        ):
            path = prepared / record[key]
            path.parent.mkdir(parents=True, exist_ok=True)
            assert cv2.imwrite(str(path), pixels)
    manifest = {
        "images": records, "fingerprint": "final-point-filter-order",
        "work_size": 1024, "work_intrinsics": pinhole_intrinsics(1024).tolist(),
    }
    (prepared / "prepared_manifest.json").write_text(json.dumps(manifest))
    (matching / "active_images.json").write_text(json.dumps(records))
    poses = np.repeat(np.eye(4)[None], 2, axis=0)
    poses[1, 0, 3] = -1
    np.savez(
        matching / "active_initialization.npz", capture_indices=[0, 1],
        rig_from_world=poses, back_from_rig=np.diag([-1.0, 1.0, -1.0, 1.0]),
        intrinsics=pinhole_intrinsics(1024),
    )
    database = pycolmap.Database.open(str(matching / "database_sift.db"))
    try:
        write_database_identities(database, scene)
        for image_id, image in scene.images.items():
            points = np.array([point.xy for point in image.points2D], dtype=np.float32).reshape(-1, 2)
            database.write_keypoints(image_id, points)
    finally:
        database.close()

    events = []

    def triangulate(*args, **kwargs):
        events.append("triangulate")
        return deepcopy(scene)

    def bae(model, **kwargs):
        events.append("ba")
        return model, {}

    def point_filter(model, **kwargs):
        events.append("final_point_filter")
        assert kwargs == {"min_tri_angle": 1.25, "max_distance_ratio": 12.0}
        before = {"points3D": 60, "observations": 120}
        model.delete_point3D(min(model.points3D))
        return {
            "stage": "after_ba_and_observation_filters", "before": before,
            "after": {"points3D": 59, "observations": 118},
            "removed_points": 1, "removed_observations": 2,
        }

    monkeypatch.setattr(pycolmap, "triangulate_points", triangulate)
    monkeypatch.setattr(refine, "repair_outlying_capture_poses", lambda *args: {})
    monkeypatch.setattr(refine, "prune_duplicate_observations", lambda *args: events.append("dedup") or {})
    monkeypatch.setattr(refine, "bundle_adjust_rig", bae)
    monkeypatch.setattr(refine, "filter_final_points", point_filter)
    monkeypatch.setattr(tracks, "run_select_tracks", lambda *args, **kwargs: {})
    monkeypatch.setattr(
        tracks, "run_reprojection_filter_with_stats",
        lambda model, kind, value: events.append(f"filter_{kind}") or {},
    )

    model, report = refine.refine_rig_database(
        matching, prepared, output, outer_iterations=3,
        final_min_tri_angle=1.25, max_point_distance_ratio=12.0,
        device="cpu", export_downstream=False, debug_print=False,
    )

    assert events == [
        "triangulate", "dedup", "ba", "filter_angular", "dedup",
        "triangulate", "dedup", "ba", "filter_angular", "dedup",
        "triangulate", "dedup", "ba", "filter_angular", "filter_pixel", "dedup",
        "final_point_filter",
    ]
    assert len(model.points3D) == 59
    assert report["iterations"][0]["observations"]["num_points"] == 60
    assert report["iterations"][1]["observations"]["num_points"] == 60
    assert report["iterations"][-1]["observations"]["num_points"] == 59
    assert report["final_observations"]["num_observations"] == 118
    assert report["final_point_filter"] == report["iterations"][-1]["final_point_filter"]
    assert json.loads((output / "final_point_filter.json").read_text()) == report["final_point_filter"]
    assert json.loads((output / "refinement_report.json").read_text())["final_observations"] == report["final_observations"]
    for dirname in ("refined_3", "sparse"):
        saved = pycolmap.Reconstruction(str(output / dirname))
        assert len(saved.points3D) == 59
        assert saved.compute_num_observations() == 118
        _assert_observation_links(saved)
