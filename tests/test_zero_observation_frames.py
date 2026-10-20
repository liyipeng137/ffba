"""Zero-support view pruning preserves native COLMAP identity and geometry."""

from copy import deepcopy
import json

import numpy as np
import pytest

from ffba.reconstruction.frame_filter import prune_zero_observation_frames


pycolmap = pytest.importorskip("pycolmap")


def _camera(model, camera_id=17):
    model.add_camera_with_trivial_rig(pycolmap.Camera(
        camera_id=camera_id, model="SIMPLE_PINHOLE", width=64, height=48,
        params=[40., 32., 24.],
    ))


def _image(model, image_id, frame_id, *, camera_id=17, registered=True):
    sensor = pycolmap.sensor_t(type=pycolmap.SensorType.CAMERA, id=camera_id)
    frame = pycolmap.Frame(frame_id=frame_id, rig_id=camera_id)
    frame.add_data_id(pycolmap.data_t(sensor_id=sensor, id=image_id))
    model.add_frame(frame)
    model.add_image(pycolmap.Image(
        image_id=image_id, camera_id=camera_id, frame_id=frame_id,
        name=f"nested/camera {image_id}.png",
    ))
    if registered:
        model.frames[frame_id].rig_from_world = pycolmap.Rigid3d(
            pycolmap.Rotation3d(), [image_id / 100., 0., 0.],
        )
        model.register_frame(frame_id)
    for xy in ([9., 10.], [15., 20.], [23., 24.]):
        model.images[image_id].points2D.append(pycolmap.Point2D(xy))


def _point(model, observations):
    track = pycolmap.Track()
    for image_id, point2d_index in observations:
        track.add_element(image_id, point2d_index)
    return model.add_point3D(
        np.array([1., 2., 5.]), track, np.array([17, 23, 41], dtype=np.uint8),
    )


def _snapshot(model):
    return {
        "cameras": {key: (camera.model, camera.width, camera.height, camera.params.copy())
                    for key, camera in model.cameras.items()},
        "images": {key: (image.name, image.camera_id, image.frame_id, image.has_pose,
                         image.cam_from_world().params.copy() if image.has_pose else None,
                         np.array([point.xy for point in image.points2D]),
                         [int(point.point3D_id) for point in image.points2D])
                   for key, image in model.images.items()},
        "frames": {key: (frame.rig_id, frame.has_pose(),
                         frame.rig_from_world.params.copy() if frame.has_pose() else None,
                         sorted(int(data.id) for data in frame.image_ids))
                   for key, frame in model.frames.items()},
        "points": {key: (point.xyz.copy(), point.color.copy(), point.error,
                         [(int(item.image_id), int(item.point2D_idx))
                          for item in point.track.elements])
                   for key, point in model.points3D.items()},
    }


def _assert_snapshot_equal(actual, expected):
    assert actual.keys() == expected.keys()
    for category in expected:
        assert actual[category].keys() == expected[category].keys()
        for key in expected[category]:
            for value, wanted in zip(actual[category][key], expected[category][key], strict=True):
                np.testing.assert_array_equal(value, wanted)


def test_zero_vs_one_observation_preserves_ids_shared_camera_and_roundtrip(tmp_path):
    model = pycolmap.Reconstruction()
    _camera(model)
    # Image and frame IDs deliberately differ, with neither insertion nor ID order
    # matching the filename's position. One registered image has no 3D links.
    for image_id, frame_id in ((103, 41), (7, 89), (211, 3)):
        _image(model, image_id, frame_id)
    point_id = _point(model, [(7, 2), (211, 1)])
    before = _snapshot(model)
    assert model.images[7].num_points3D == model.images[211].num_points3D == 1

    report = prune_zero_observation_frames(model)

    assert report["before"] == {"registered_images": 3, "registered_frames": 3}
    assert report["after"] == {"registered_images": 2, "registered_frames": 2}
    assert report["num_dropped"] == report["num_dropped_images"] == report["num_dropped_frames"] == 1
    assert report["skipped_unregistered_images"] == 0
    assert report["dropped"] == [{"image_id": 103, "frame_id": 41,
                                  "name": "nested/camera 103.png", "num_observations": 0}]
    json.dumps(report, allow_nan=False)
    assert set(model.images) == {7, 211} and set(model.frames) == {89, 3}
    assert set(model.cameras) == set(model.rigs) == {17}
    assert set(model.points3D) == {point_id}
    del before["images"][103]
    del before["frames"][41]
    _assert_snapshot_equal(_snapshot(model), before)
    assert model.is_valid()
    # The next seed is a deepcopy, and actual binary exports cannot contain
    # the removed posed image even though retained IDs remain noncontiguous.
    _assert_snapshot_equal(_snapshot(deepcopy(model)), before)
    output = tmp_path / "sparse"
    output.mkdir()
    model.write(str(output))
    loaded = pycolmap.Reconstruction(str(output))
    _assert_snapshot_equal(_snapshot(loaded), before)
    assert loaded.is_valid()
    assert prune_zero_observation_frames(model)["dropped"] == []


def test_unregistered_zero_image_is_skipped_and_registered_zero_is_removed():
    model = pycolmap.Reconstruction()
    _camera(model)
    _image(model, 103, 41, registered=False)
    _image(model, 7, 89)
    report = prune_zero_observation_frames(model)
    assert report["skipped_unregistered_images"] == 1
    assert report["num_dropped"] == 1
    assert set(model.images) == {103} and not model.images[103].has_pose
    assert set(model.frames) == {41} and model.is_valid()


@pytest.mark.parametrize("count", [0, 1, 3])
def test_all_zero_including_last_registered_frame_is_well_defined(tmp_path, count):
    model = pycolmap.Reconstruction()
    _camera(model)
    for index in range(count):
        _image(model, 100 + index, 200 + index)
    report = prune_zero_observation_frames(model)
    assert report["num_dropped"] == count
    assert report["after"] == {"registered_images": 0, "registered_frames": 0}
    assert not model.images and not model.frames and not model.points3D
    assert set(model.cameras) == set(model.rigs) == {17}
    assert model.is_valid()
    model.write(str(tmp_path))
    loaded = pycolmap.Reconstruction(str(tmp_path))
    assert not loaded.images and not loaded.frames and set(loaded.cameras) == {17}
    assert loaded.is_valid()


def _shared_frame(model):
    rig = pycolmap.Rig(rig_id=1)
    frame = pycolmap.Frame(frame_id=91, rig_id=1)
    for camera_id, image_id in ((1, 105), (2, 9)):
        model.add_camera(pycolmap.Camera(
            camera_id=camera_id, model="SIMPLE_PINHOLE", width=64, height=48,
            params=[40., 32., 24.],
        ))
        sensor = pycolmap.sensor_t(type=pycolmap.SensorType.CAMERA, id=camera_id)
        if camera_id == 1:
            rig.add_ref_sensor(sensor)
        else:
            rig.add_sensor(sensor, pycolmap.Rigid3d(pycolmap.Rotation3d(), [-1., 0., 0.]))
        frame.add_data_id(pycolmap.data_t(sensor_id=sensor, id=image_id))
    model.add_rig(rig)
    model.add_frame(frame)
    for camera_id, image_id in ((1, 105), (2, 9)):
        model.add_image(pycolmap.Image(
            image_id=image_id, camera_id=camera_id, frame_id=91,
            name=f"rig/camera{camera_id}.png",
        ))
        model.images[image_id].points2D.append(pycolmap.Point2D([10., 12.]))
    model.frames[91].rig_from_world = pycolmap.Rigid3d()
    model.register_frame(91)


@pytest.mark.parametrize("supported_member", [False, True])
def test_shared_frame_fail_fast_without_mutating_other_candidate_or_member(supported_member):
    model = pycolmap.Reconstruction()
    _camera(model)
    _image(model, 3, 5)  # Would sort before the unsafe rig candidate.
    _image(model, 211, 97)
    _shared_frame(model)
    if supported_member:
        _point(model, [(105, 0), (211, 1)])
    else:
        _point(model, [(211, 1)])
    before = _snapshot(model)
    with pytest.raises(ValueError, match="single-image frame"):
        prune_zero_observation_frames(model)
    _assert_snapshot_equal(_snapshot(model), before)
    assert model.num_reg_images() == 4 and model.num_reg_frames() == 3


def test_supported_shared_frame_needs_no_pruning_and_is_untouched():
    model = pycolmap.Reconstruction()
    _shared_frame(model)
    _point(model, [(105, 0), (9, 0)])
    before = _snapshot(model)
    report = prune_zero_observation_frames(model)
    assert report["num_dropped"] == 0 and report["before"] == report["after"]
    _assert_snapshot_equal(_snapshot(model), before)
    assert model.is_valid()


def test_inconsistent_reference_is_rejected_without_deleting_retained_geometry():
    model = pycolmap.Reconstruction()
    _camera(model)
    _image(model, 3, 5)
    _image(model, 7, 89)
    _image(model, 211, 97)
    point_id = _point(model, [(7, 2), (211, 1)])
    model.images[3].points2D[0].point3D_id = point_id  # Missing reciprocal link.
    before = _snapshot(model)
    with pytest.raises(ValueError, match="without reciprocal"):
        prune_zero_observation_frames(model)
    _assert_snapshot_equal(_snapshot(model), before)


def test_inconsistent_track_is_rejected_before_mutation():
    model = pycolmap.Reconstruction()
    _camera(model)
    _image(model, 3, 5)
    _image(model, 7, 89)
    _image(model, 211, 97)
    _point(model, [(7, 2), (211, 1)])
    model.images[7].reset_point3D_for_point2D(2)
    before = _snapshot(model)
    with pytest.raises(ValueError, match="Inconsistent 3D observation"):
        prune_zero_observation_frames(model)
    _assert_snapshot_equal(_snapshot(model), before)
