"""A full database cannot revive a view physically removed from the seed."""

from copy import deepcopy
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pytest

from ffba.reconstruction.frame_filter import prune_zero_observation_frames
from ffba.reconstruction.tracks import triangulate_from_seed_reconstruction


pycolmap = pytest.importorskip("pycolmap")


def _seed_and_database(database_path):
    model = pycolmap.Reconstruction()
    model.add_camera_with_trivial_rig(pycolmap.Camera(
        camera_id=1, model="SIMPLE_PINHOLE", width=640, height=480,
        params=[400., 320., 240.],
    ))
    xyz = np.random.default_rng(3).uniform([-.5, -.5, 4.], [.5, .5, 6.], (40, 3))
    for image_id in range(1, 5):
        model.add_image_with_trivial_frame(
            pycolmap.Image(image_id=image_id, camera_id=1, name=f"{image_id}.png"),
            pycolmap.Rigid3d(pycolmap.Rotation3d(), [-.3 * (image_id - 1), 0., 0.]),
        )
        image = model.images[image_id]
        local = np.c_[xyz, np.ones(len(xyz))] @ image.cam_from_world().matrix().T
        xy = local[:, :2] / local[:, 2:] * 400. + [320., 240.]
        for coordinate in xy:
            image.points2D.append(pycolmap.Point2D(coordinate))
    for index, point in enumerate(xyz):
        track = pycolmap.Track()
        for image_id in (1, 3, 4):
            track.add_element(image_id, index)
        model.add_point3D(point, track)
    assert model.images[2].num_points3D == 0 and model.is_valid()

    database = pycolmap.Database.open(str(database_path))
    try:
        for camera in model.cameras.values():
            database.write_camera(camera, use_camera_id=True)
        for rig in model.rigs.values():
            database.write_rig(rig, use_rig_id=True)
        for frame in model.frames.values():
            database.write_frame(frame, use_frame_id=True)
        for image in model.images.values():
            database.write_image(image, use_image_id=True)
            database.write_keypoints(image.image_id, np.asarray(
                [point.xy for point in image.points2D], dtype=np.float32,
            ))
        matches = np.c_[np.arange(40), np.arange(40)].astype(np.uint32)
        for left, right in combinations(range(1, 5), 2):
            geometry = pycolmap.TwoViewGeometry()
            geometry.config = pycolmap.TwoViewGeometryConfiguration.CALIBRATED
            geometry.inlier_matches = matches
            database.write_matches(left, right, matches)
            database.write_two_view_geometry(left, right, geometry)
    finally:
        database.close()
    return model


def test_native_retriangulation_recovers_kept_zero_view_but_never_readds_pruned_id(
    monkeypatch, tmp_path,
):
    # Exercise the production wrapper and its geometry thresholds. Only CPU
    # thread count and optional color extraction differ; no RGB files, GLUEMAP
    # runtime, matcher, BA, or GPU are needed for registered-pose triangulation.
    options_type = pycolmap.IncrementalPipelineOptions

    def cpu_options():
        options = options_type()
        options.num_threads = 1
        options.extract_colors = False
        return options

    monkeypatch.setattr(pycolmap, "IncrementalPipelineOptions", cpu_options)
    database_path = tmp_path / "all_four_views.db"
    seed = _seed_and_database(database_path)
    args = SimpleNamespace(tri_min_angle=1., tri_create_max_angle_error=.5)

    baseline = triangulate_from_seed_reconstruction(
        pycolmap, seed, database_path, tmp_path / "baseline", args,
    )
    assert set(baseline.reg_image_ids()) == {1, 2, 3, 4}
    assert baseline.images[2].num_points3D == 40
    assert baseline.num_points3D() == 40
    assert baseline.compute_num_observations() == 160
    assert baseline.is_valid()
    # The wrapper deep-copies its seed; its successful recovery cannot mutate
    # the shared initial state used by the pruning branch.
    assert seed.images[2].num_points3D == 0

    pruned = deepcopy(seed)
    report = prune_zero_observation_frames(pruned)
    assert [row["image_id"] for row in report["dropped"]] == [2]
    assert set(pruned.images) == set(pruned.frames) == {1, 3, 4}
    assert pruned.compute_num_observations() == 120 and pruned.is_valid()
    expected_poses = {i: pruned.images[i].cam_from_world().params.copy() for i in pruned.images}

    current = pruned
    for iteration in (1, 2):
        current = triangulate_from_seed_reconstruction(
            pycolmap, current, database_path, tmp_path / f"pruned_round_{iteration}", args,
        )
        # Check physical maps as well as registered IDs: a hidden unregistered
        # reintroduction must not be mistaken for a successful permanent drop.
        assert set(current.images) == set(current.frames) == {1, 3, 4}
        assert set(current.reg_image_ids()) == {1, 3, 4}
        assert current.num_points3D() == 40
        assert current.compute_num_observations() == 120
        assert all(point.track.length() == 3 for point in current.points3D.values())
        assert current.is_valid()
        for image_id, pose in expected_poses.items():
            np.testing.assert_array_equal(current.images[image_id].cam_from_world().params, pose)

    # Both branches used the same unchanged full database, including real
    # inlier edges involving the deleted view; database pruning cannot explain
    # why that view stays absent from the native reconstruction.
    database = pycolmap.Database.open(str(database_path))
    try:
        assert {image.image_id for image in database.read_all_images()} == {1, 2, 3, 4}
        for neighbor in (1, 3, 4):
            assert len(database.read_two_view_geometry(2, neighbor).inlier_matches) == 40
    finally:
        database.close()
