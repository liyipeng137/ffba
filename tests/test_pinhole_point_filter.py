"""Final ordinary-camera cleanup uses surviving rays and true camera centres."""

import json
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest


pycolmap = pytest.importorskip("pycolmap")


def _scene(centres):
    model = pycolmap.Reconstruction()
    model.add_camera_with_trivial_rig(pycolmap.Camera(
        camera_id=1, model="SIMPLE_PINHOLE", width=1024, height=1024,
        params=[512, 512, 512],
    ))
    for image_id, centre in enumerate(centres, 1):
        model.add_image_with_trivial_frame(
            pycolmap.Image(image_id=image_id, camera_id=1, name=f"images/{image_id}.png"),
            pycolmap.Rigid3d(pycolmap.Rotation3d(), -np.asarray(centre, dtype=float)),
        )
    return model


def _point(model, xyz, image_ids):
    xyz = np.asarray(xyz, dtype=float)
    track = pycolmap.Track()
    for image_id in image_ids:
        image = model.images[image_id]
        local = image.cam_from_world().matrix() @ np.r_[xyz, 1]
        focal, cx, cy = model.cameras[image.camera_id].params
        xy = local[:2] / local[2] * focal + [cx, cy]
        index = len(image.points2D)
        image.points2D.append(pycolmap.Point2D(xy))
        track.add_element(image_id, index)
    return model.add_point3D(xyz, track)


def _snapshot(model):
    return {
        "cameras": {i: (c.model, c.width, c.height, c.params.copy())
                    for i, c in model.cameras.items()},
        "images": {i: (im.name, im.camera_id, im.frame_id,
                       im.cam_from_world().matrix().copy(),
                       np.asarray([p.xy for p in im.points2D]))
                   for i, im in model.images.items()},
        "points": {i: (p.xyz.copy(), [(e.image_id, e.point2D_idx)
                                      for e in p.track.elements])
                   for i, p in model.points3D.items()},
    }


def _assert_retained_geometry(model, before):
    after = _snapshot(model)
    for group in ("cameras", "images"):
        assert after[group].keys() == before[group].keys()
        for key, values in after[group].items():
            for value, expected in zip(values, before[group][key], strict=True):
                np.testing.assert_array_equal(value, expected)
    links = set()
    for point_id, (xyz, track) in after["points"].items():
        np.testing.assert_array_equal(xyz, before["points"][point_id][0])
        assert track == before["points"][point_id][1]
        for image_id, index in track:
            assert model.images[image_id].points2D[index].point3D_id == point_id
            links.add((image_id, index))
    for image_id, image in model.images.items():
        for index, point in enumerate(image.points2D):
            assert point.has_point3D() == ((image_id, index) in links)
    assert model.is_valid()
    assert model.compute_num_observations() == len(links)


def _assert_exports(model, before, tmp_path):
    sparse = tmp_path / "sparse"
    sparse.mkdir()
    model.write(str(sparse))
    reloaded = pycolmap.Reconstruction(str(sparse))
    assert set(reloaded.points3D) == set(model.points3D)
    _assert_retained_geometry(reloaded, before)
    ply = tmp_path / "points.ply"
    model.export_PLY(str(ply))
    ply_model = pycolmap.Reconstruction()
    ply_model.import_PLY(str(ply))
    wanted = sorted(tuple(p.xyz) for p in model.points3D.values())
    actual = sorted(tuple(p.xyz) for p in ply_model.points3D.values())
    np.testing.assert_allclose(actual, wanted, rtol=1e-6, atol=1e-6)


def test_angle_rechecks_surviving_track_and_distance_preserves_geometry(tmp_path):
    from ffba.reconstruction.point_filter import filter_final_points

    model = _scene([[0, 0, 0], [.0001, 0, 0], [2, 0, 0]])
    degraded = _point(model, [0, 0, 10], [1, 2, 3])
    far = _point(model, [0, 0, 110], [1, 3])
    survivor = _point(model, [0, 0, 5], [1, 3])
    initial = deepcopy(model)
    filter_final_points(initial, max_distance_ratio=0)
    assert degraded in initial.points3D  # Baseline was sufficient before cleanup.
    lost = model.points3D[degraded].track.elements[-1]
    model.delete_observation(lost.image_id, lost.point2D_idx)
    before = _snapshot(model)

    report = filter_final_points(model)

    assert set(model.points3D) == {survivor}
    assert far not in model.points3D
    assert report["triangulation_angle"]["removed_points"] == 1
    assert report["distance"]["removed_points"] == 1
    assert report["distance"]["num_camera_centres"] == 3
    assert report["after"] == {"points3D": 1, "observations": 2}
    json.dumps(report, allow_nan=False)
    _assert_retained_geometry(model, before)
    _assert_exports(model, before, tmp_path)


def test_real_cameras_in_one_rig_are_not_grouped_by_five_camera_ids():
    from ffba.reconstruction.point_filter import filter_final_points

    model = pycolmap.Reconstruction()
    rig = pycolmap.Rig(rig_id=1)
    frame = pycolmap.Frame(frame_id=1, rig_id=1)
    for camera_id in (1, 2):
        model.add_camera(pycolmap.Camera(
            camera_id=camera_id, model="SIMPLE_PINHOLE", width=1024, height=1024,
            params=[512, 512, 512],
        ))
        sensor = pycolmap.sensor_t(type=pycolmap.SensorType.CAMERA, id=camera_id)
        if camera_id == 1:
            rig.add_ref_sensor(sensor)
        else:
            rig.add_sensor(sensor, pycolmap.Rigid3d(pycolmap.Rotation3d(), [-2, 0, 0]))
        frame.add_data_id(pycolmap.data_t(sensor_id=sensor, id=camera_id))
    model.add_rig(rig)
    model.add_frame(frame)
    for camera_id in (1, 2):
        model.add_image(pycolmap.Image(
            image_id=camera_id, camera_id=camera_id, frame_id=1,
            name=f"camera{camera_id}/frame.png",
        ))
    model.frames[1].rig_from_world = pycolmap.Rigid3d()
    model.register_frame(1)
    inside = _point(model, [0, 0, 19], [1, 2])
    outside = _point(model, [0, 0, 21], [1, 2])

    report = filter_final_points(model, min_tri_angle=0)

    assert report["distance"]["num_camera_centres"] == 2
    assert report["distance"]["trajectory_diameter90"] == pytest.approx(2)
    assert set(model.points3D) == {inside}
    assert outside not in model.points3D


@pytest.mark.parametrize("angle,ratio,expected", [(0, 0, 3), (1, 0, 2), (0, 10, 2)])
def test_angle_and_distance_can_be_disabled_independently(angle, ratio, expected):
    from ffba.reconstruction.point_filter import filter_final_points

    model = _scene([[0, 0, 0], [.0001, 0, 0], [2, 0, 0]])
    _point(model, [0, 0, 1], [1, 2])
    _point(model, [0, 0, 110], [1, 3])
    _point(model, [0, 0, 5], [1, 3])
    report = filter_final_points(model, min_tri_angle=angle, max_distance_ratio=ratio)
    assert len(model.points3D) == expected
    assert report["triangulation_angle"]["enabled"] is (angle > 0)
    assert report["distance"]["enabled"] is (ratio > 0)
    assert model.is_valid()


def test_unobserved_registered_images_set_scale_but_unregistered_images_do_not():
    from ffba.reconstruction.point_filter import filter_final_points

    model = _scene([[0, 0, 0], [1, 0, 0], [2, 0, 0], [100, 0, 0]])
    near = _point(model, [100, 0, 1], [1, 2])
    unregistered = deepcopy(model)
    unregistered.deregister_frame(4)

    report = filter_final_points(model, min_tri_angle=0, max_distance_ratio=.01)
    assert near in model.points3D
    assert report["distance"]["num_camera_centres"] == 4
    report = filter_final_points(unregistered, min_tri_angle=0, max_distance_ratio=.01)
    assert near not in unregistered.points3D
    assert report["distance"]["num_camera_centres"] == 3


def test_refinement_filters_once_after_final_ba_cleanup_and_before_stats(monkeypatch, tmp_path):
    from ffba.runtime import _ensure_gluemap_imports
    _ensure_gluemap_imports()
    from ffba.reconstruction import bae, budget, database, tracks, point_filter
    from ffba.reconstruction.refinement import run_merg3r_augmented_refinement_loop

    model = _scene([[0, 0, 0], [.0001, 0, 0], [2, 0, 0]])
    degraded = _point(model, [0, 0, 10], [1, 2, 3])
    _point(model, [0, 0, 110], [1, 3])
    survivor = _point(model, [0, 0, 5], [1, 3])
    events = []
    final_before = []
    monkeypatch.setattr(database, "load_database_keypoints_per_image", lambda *a: {})
    monkeypatch.setattr(bae, "build_seed_reconstruction_for_ba", lambda *a, **kw: model)

    def triangulate(_pycolmap, seed, *args):
        events.append("triangulate")
        return deepcopy(seed)

    def select(*args, **kwargs):
        events.append("select")
        return {}, {}

    def observation_filter(*args, **kwargs):
        events.append("pre_ba_observation_filter")
        return {}

    def ba(real, virtual, negative, *, options):
        events.append("ba")
        if options.run_post_ba_filter:
            events.append("final_post_ba_observation_filter")
            lost = real.points3D[degraded].track.elements[-1]
            real.delete_observation(lost.image_id, lost.point2D_idx)
        return real, None

    original_filter = point_filter.filter_final_points

    def final_filter(real, **kwargs):
        events.append("final_point_filter")
        final_before.append(_snapshot(real))
        return original_filter(real, **kwargs)

    monkeypatch.setattr(tracks, "triangulate_from_seed_reconstruction", triangulate)
    monkeypatch.setattr(tracks, "run_select_tracks", select)
    monkeypatch.setattr(tracks, "run_reprojection_filter_with_stats", observation_filter)
    monkeypatch.setattr(budget, "prune_reconstruction_for_bae_observation_budget",
                        lambda *a, **kw: {"applied": False})
    monkeypatch.setattr(bae, "iterative_bundle_adjustment", ba)
    monkeypatch.setattr(point_filter, "filter_final_points", final_filter)
    args = SimpleNamespace(
        num_refinement_iterations=3, filter_reproj_error_threshold=1,
        filter_reproj_error_type="pixel", augmented_ba_max_filter_iterations=3,
        augmented_ba_normalized_reproj_threshold=.01, enable_select_tracks=True,
        select_track_min_support=512, enable_reprojection_filter=True,
        debug_print=False, final_min_tri_angle=1, max_point_distance_ratio=10,
    )
    images = [model.images[i] for i in sorted(model.images)]
    result, virtual, stats = run_merg3r_augmented_refinement_loop(
        args, pycolmap, tmp_path, [im.name for im in images], (1024, 1024),
        "SIMPLE_PINHOLE", np.asarray([im.cam_from_world().matrix() for im in images]),
        [], {}, {}, [{"keypoints": np.zeros((len(im.points2D), 2))} for im in images],
        tmp_path / "unused.db",
    )

    assert events == ["triangulate", "select", "pre_ba_observation_filter", "ba"] * 3 + [
        "final_post_ba_observation_filter", "final_point_filter",
    ]
    assert virtual is None
    assert set(result.points3D) == {survivor}
    assert stats["iterations"][-1]["bundle_adjustment"]["after"]["real"] == {
        "points3D": 3, "observations": 6,
    }
    assert stats["final"]["real"] == {"points3D": 1, "observations": 2}
    assert stats["final"]["real_by_source"] == {
        "total": 1, "s_only": 1, "p_only": 0, "mixed": 0,
    }
    saved = json.loads((tmp_path / "final_point_filter.json").read_text())
    assert saved == stats["final_point_filter"]
    assert saved["after"] == stats["final"]["real"]
    assert saved["triangulation_angle"]["removed_points"] == 1
    assert saved["distance"]["removed_points"] == 1
    _assert_retained_geometry(result, final_before[0])
    _assert_exports(result, final_before[0], tmp_path)


@pytest.mark.parametrize("angle,ratio", [(1, 10), (0, 0), (2.5, 30)])
def test_refinement_configuration_forwards_final_thresholds(angle, ratio):
    from ffba.refinement_config import GluemapSpvRefineConfig, _make_refine_args

    config = GluemapSpvRefineConfig(final_min_tri_angle=angle, max_point_distance_ratio=ratio)
    args = _make_refine_args(config)
    assert args.final_min_tri_angle == angle
    assert args.max_point_distance_ratio == ratio
