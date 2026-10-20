"""Post-BA zero-support pruning controls the next native COLMAP seed."""

from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest


pycolmap = pytest.importorskip("pycolmap")


def _scene():
    model = pycolmap.Reconstruction()
    model.add_camera_with_trivial_rig(pycolmap.Camera(
        camera_id=1, model="SIMPLE_PINHOLE", width=64, height=48,
        params=[40., 32., 24.],
    ))
    for image_id in range(1, 5):
        model.add_image_with_trivial_frame(
            pycolmap.Image(image_id=image_id, camera_id=1,
                           name=f"nested/frame_{image_id}.png"),
            pycolmap.Rigid3d(pycolmap.Rotation3d(), [-.5 * (image_id - 1), 0., 0.]),
        )
    assert model.is_valid()
    return model


def _point(model, xyz, image_ids):
    xyz = np.asarray(xyz, dtype=np.float64)
    track = pycolmap.Track()
    for image_id in image_ids:
        image = model.images[image_id]
        local = image.cam_from_world().matrix() @ np.r_[xyz, 1.]
        f, cx, cy = model.cameras[image.camera_id].params
        xy = local[:2] / local[2] * f + [cx, cy]
        index = len(image.points2D)
        image.points2D.append(pycolmap.Point2D(xy))
        track.add_element(image_id, index)
    return model.add_point3D(xyz, track)


def _install_loop(monkeypatch, tmp_path, *, enabled, distance_ratio=0., empty_after_ba=False):
    from ffba.runtime import _ensure_gluemap_imports

    _ensure_gluemap_imports()
    from ffba.reconstruction import bae, budget, database, frame_filter, point_filter, tracks
    from ffba.reconstruction.refinement import run_merg3r_augmented_refinement_loop
    from ffba.reporting.tracks import build_s_keypoint_count

    initial = _scene()
    features = [{"keypoints": np.zeros((10 * image_id, 2), dtype=np.float32)}
                for image_id in range(1, 5)]
    names = [initial.images[i].name for i in range(1, 5)]
    state = SimpleNamespace(events=[], seeds=[], after_tri=[], after_ba=[],
                            pruned=[], final_calls=0, models=[], initial=deepcopy(initial))
    monkeypatch.setattr(database, "load_database_keypoints_per_image", lambda *_: {})
    monkeypatch.setattr(bae, "build_seed_reconstruction_for_ba", lambda *a, **kw: initial)

    def triangulate(_pycolmap, seed, *_):
        iteration = len(state.seeds) + 1
        state.events.append(("tri", iteration))
        state.seeds.append(deepcopy(seed))
        model = deepcopy(seed)
        for point_id in list(model.points3D):
            model.delete_point3D(point_id)
        # Image 2 cannot triangulate initially, but could recover next round if
        # retained. Image 3 starts with exactly one valid 3D observation.
        _point(model, [0., 0., 10.], [1, 4])
        if 3 in model.images:
            _point(model, [.1, .1, 10.], [3, 4])
        if iteration >= 2 and 2 in model.images:
            _point(model, [.2, 0., 12.], [2, 4])
        assert model.is_valid()
        state.after_tri.append(deepcopy(model))
        return model

    def select(model, passed_features, *_args, **_kwargs):
        iteration = len(state.seeds)
        state.events.append(("select", iteration))
        # Dropping images must not compact the original SIFT feature slots.
        assert passed_features is features and len(passed_features) == 4
        assert build_s_keypoint_count(model, passed_features) == {
            int(image_id): 10 * int(image_id) for image_id in model.images
        }
        return {}, {}

    def observation_filter(*_args, **_kwargs):
        state.events.append(("observation_filter", len(state.seeds)))
        return {}

    def ba(model, virtual, negative, *, options):
        iteration = len(state.seeds)
        state.events.append(("ba", iteration))
        assert virtual is None and negative == {}
        assert options.bae_max_iterations == 20
        assert options.run_post_ba_filter is (iteration == 3)
        if empty_after_ba:
            for point_id in list(model.points3D):
                model.delete_point3D(point_id)
        elif iteration == 2:
            # A different view loses its last observation only after this BA.
            for point_id, point in list(model.points3D.items()):
                if any(element.image_id == 3 for element in point.track.elements):
                    model.delete_point3D(point_id)
        options.last_ba_summary = {"iteration": iteration, "max_iterations": 20}
        state.after_ba.append(deepcopy(model))
        state.models.append(model)
        return model, None

    original_prune = frame_filter.prune_zero_observation_frames

    def prune(model):
        iteration = len(state.seeds)
        state.events.append(("drop", iteration))
        assert state.events[-2] == ("ba", iteration)
        report = original_prune(model)
        assert model.is_valid()
        state.pruned.append(report)
        return report

    def forbidden_prune(_model):
        pytest.fail("Disabled/default zero-frame filtering must not call its helper")

    original_final = point_filter.filter_final_points

    def final_filter(model, **kwargs):
        state.events.append(("final", len(state.seeds)))
        state.final_calls += 1
        return original_final(model, **kwargs)

    monkeypatch.setattr(tracks, "triangulate_from_seed_reconstruction", triangulate)
    monkeypatch.setattr(tracks, "run_select_tracks", select)
    monkeypatch.setattr(tracks, "run_reprojection_filter_with_stats", observation_filter)
    monkeypatch.setattr(budget, "prune_reconstruction_for_bae_observation_budget",
                        lambda *_args, **_kwargs: {"applied": False})
    monkeypatch.setattr(bae, "iterative_bundle_adjustment", ba)
    monkeypatch.setattr(frame_filter, "prune_zero_observation_frames",
                        prune if enabled else forbidden_prune)
    monkeypatch.setattr(point_filter, "filter_final_points", final_filter)
    args = SimpleNamespace(
        num_refinement_iterations=3, filter_reproj_error_threshold=1.,
        filter_reproj_error_type="pixel", augmented_ba_max_filter_iterations=3,
        augmented_ba_normalized_reproj_threshold=.01, enable_select_tracks=True,
        select_track_min_support=512, enable_reprojection_filter=True,
        bae_max_num_iterations=20, device="cpu", debug_print=False,
        final_min_tri_angle=0., max_point_distance_ratio=distance_ratio,
    )
    if enabled is not None:
        args.drop_zero_observation_frames = enabled

    def run():
        return run_merg3r_augmented_refinement_loop(
            args, pycolmap, tmp_path, names, (48, 64), "SIMPLE_PINHOLE",
            np.asarray([initial.images[i].cam_from_world().matrix() for i in range(1, 5)]),
            [], {}, None, features, tmp_path / "unused.db",
        )

    state.run = run
    return state


def test_enabled_post_ba_drop_reaches_next_seed_without_reindexing(monkeypatch, tmp_path):
    state = _install_loop(monkeypatch, tmp_path, enabled=True, distance_ratio=.01)
    result, virtual, stats = state.run()

    expected_events = []
    for iteration in range(1, 4):
        expected_events.extend((stage, iteration) for stage in
                               ("tri", "select", "observation_filter", "ba", "drop"))
    assert state.events == expected_events + [("final", 3)]
    assert state.final_calls == 1 and virtual is None
    assert [set(seed.images) for seed in state.seeds] == [{1, 2, 3, 4}, {1, 3, 4}, {1, 4}]
    assert [set(seed.frames) for seed in state.seeds] == [{1, 2, 3, 4}, {1, 3, 4}, {1, 4}]
    assert state.after_ba[0].images[2].num_points3D == 0
    assert state.after_ba[0].images[3].num_points3D == 1
    assert state.seeds[1].images[3].num_points3D == 1
    assert state.after_ba[1].images[3].num_points3D == 0
    assert [report["num_dropped"] for report in state.pruned] == [1, 1, 0]
    for index, iteration_stats in enumerate(stats["iterations"]):
        report = iteration_stats["zero_observation_frame_filter"]
        assert report["enabled"] is True
        assert report["num_dropped"] == state.pruned[index]["num_dropped"]
        assert iteration_stats["bundle_adjustment"]["summary"] == {
            "iteration": index + 1, "max_iterations": 20,
        }
    aggregate = stats["zero_observation_frame_filter"]
    assert aggregate["enabled"] is True and aggregate["num_dropped"] == 2
    assert [row["image_id"] for row in aggregate["dropped"]] == [2, 3]

    # The final real distance filter makes both remaining images zero-support.
    # There must be no extra pruning outside the requested per-round BA hook.
    assert set(result.images) == set(result.frames) == {1, 4}
    assert result.num_reg_images() == 2 and not result.points3D
    assert all(image.num_points3D == 0 for image in result.images.values())
    assert stats["final_point_filter"]["distance"]["removed_points"] == 1
    assert stats["final"]["real"] == {"points3D": 0, "observations": 0}
    saved = json.loads((tmp_path / "final_point_filter.json").read_text())
    assert saved == stats["final_point_filter"]
    for image_id in result.images:
        np.testing.assert_array_equal(result.images[image_id].cam_from_world().params,
                                      state.initial.images[image_id].cam_from_world().params)
    assert result.is_valid()
    sparse = tmp_path / "sparse"
    sparse.mkdir()
    result.write(str(sparse))
    loaded = pycolmap.Reconstruction(str(sparse))
    assert set(loaded.images) == set(loaded.frames) == {1, 4}
    assert loaded.is_valid()


@pytest.mark.parametrize("enabled", [False, None], ids=["explicit_false", "absent_default"])
def test_disabled_keeps_retriangulation_recovery_and_never_calls_pruner(monkeypatch, tmp_path, enabled):
    state = _install_loop(monkeypatch, tmp_path, enabled=enabled)
    result, _, stats = state.run()

    expected_events = []
    for iteration in range(1, 4):
        expected_events.extend((stage, iteration) for stage in
                               ("tri", "select", "observation_filter", "ba"))
    assert state.events == expected_events + [("final", 3)]
    assert state.final_calls == 1 and not state.pruned
    assert all(set(seed.images) == {1, 2, 3, 4} for seed in state.seeds)
    assert state.after_tri[0].images[2].num_points3D == 0
    assert state.after_tri[1].images[2].num_points3D == 1
    assert state.after_ba[1].images[3].num_points3D == 0
    assert state.after_tri[2].images[3].num_points3D == 1
    assert result.images[2].num_points3D == result.images[3].num_points3D == 1
    assert stats["zero_observation_frame_filter"]["enabled"] is False
    assert stats["zero_observation_frame_filter"]["num_dropped"] == 0
    assert stats["zero_observation_frame_filter"]["dropped"] == []
    assert result.is_valid()


def test_all_zero_post_ba_stops_before_next_tri_or_final_filter(monkeypatch, tmp_path):
    state = _install_loop(monkeypatch, tmp_path, enabled=True, empty_after_ba=True)

    with pytest.raises(RuntimeError):
        state.run()

    assert state.events == [(stage, 1) for stage in
                            ("tri", "select", "observation_filter", "ba", "drop")]
    assert state.pruned[0]["num_dropped"] == 4
    assert state.final_calls == 0 and len(state.seeds) == 1
    assert not (tmp_path / "final_point_filter.json").exists()
    assert not state.models[0].images and not state.models[0].frames
    assert state.models[0].is_valid()
