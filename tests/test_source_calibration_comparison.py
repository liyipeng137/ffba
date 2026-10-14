"""Independent capture exclusion and pose identity for the source A/B CLI."""

import json
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from evaluate_source_calibrations import (
    assert_same_seed_poses,
    exclude_calibration_tracks,
    freeze_three_capture_tracks,
    read_calibration_captures,
    remap_seed_feature_coordinates,
)

from ffba.dualfisheye.evaluation import work_to_source_pixels
from ffba.dualfisheye.geometry import VIEW_NAMES, FisheyeCalibration, pinhole_intrinsics
from ffba.dualfisheye.scene import build_rig_reconstruction, rigid3d


def small_reference():
    pycolmap = pytest.importorskip("pycolmap")
    captures = np.arange(3)
    records = [
        {"capture_index": int(c), "image_id": 10 * c + 5 * lens + view + 1,
         "sensor_id": 5 * lens + view + 1, "image_name": f"{c}_{lens}_{name}.jpg"}
        for c in captures for lens in (0, 1) for view, name in enumerate(VIEW_NAMES)
    ]
    poses = np.repeat(np.eye(4)[None], 3, axis=0)
    poses[:, 0, 3] = [0., -.3, -.6]
    scene = build_rig_reconstruction(
        records, captures, poses, np.diag([-1., 1., -1., 1.]), pinhole_intrinsics(), 1024,
    )
    for count in (2, 3):
        xyz = np.array([.2, .1, 5.])
        track = pycolmap.Track()
        for c in range(count):
            image = scene.images[c * 10 + 1]
            local = image.cam_from_world().matrix() @ np.r_[xyz, 1.]
            f, cx, cy = scene.cameras[image.camera_id].params
            index = len(image.points2D)
            image.points2D.append(pycolmap.Point2D(local[:2] / local[2] * f + [cx, cy]))
            track.add_element(image.image_id, index)
        scene.add_point3D(xyz, track)
    return scene


def test_calibration_capture_parser_accepts_explicit_protocol_and_rejects_duplicates(tmp_path):
    path = tmp_path / "captures.json"
    path.write_text(json.dumps({"protocol": {"calibration_capture_indices": [0, 12, 24]}}))
    assert read_calibration_captures(path) == [0, 12, 24]
    path.write_text(json.dumps({"calibration_capture_indices": [0, 0]}))
    with pytest.raises(ValueError, match="unique"):
        read_calibration_captures(path)
    path.write_text(json.dumps({"calibration_capture_indices": [False, 1]}))
    with pytest.raises(ValueError, match="integers"):
        read_calibration_captures(path)


def test_entire_heldout_track_is_excluded_for_calibration_image_fields():
    tracks = [
        {"reference_point_id": 1, "observations": [{"frame_id": 1}, {"frame_id": 2}, {"frame_id": 3}]},
        {"reference_point_id": 2, "observations": [{"frame_id": 4}, {"frame_id": 5}, {"frame_id": 6}]},
    ]
    retained, report = exclude_calibration_tracks(tracks, [0])
    assert retained == tracks[1:]
    assert report["heldout_tracks_excluded_for_calibration_captures"] == 1


def test_freezing_filters_capture_support_before_sampling_and_preserves_source_pixels():
    scene = small_reference()
    fish = FisheyeCalibration(1920, 1920, 959.5, 959.5, 1000.)
    tracks, report = freeze_three_capture_tracks(scene, [fish, fish], 20000)
    assert report["eligible_preba_tracks"] == report["frozen_tracks"] == 1
    assert len(tracks[0]["observations"]) == 3
    assert not report["cohort_matches_earlier_insv_ab"]
    assert all(np.isfinite(row["source_uv"]).all() for row in tracks[0]["observations"])


def test_pose_audit_rejects_candidate_pose_changes_even_when_image_graph_matches():
    reference = small_reference()
    candidate = deepcopy(reference)
    assert assert_same_seed_poses(reference, candidate)["max_rig_pose_difference"] == 0.
    matrix = np.vstack([candidate.frames[2].rig_from_world.matrix(), [0., 0., 0., 1.]])
    matrix[0, 3] += .01
    candidate.frames[2].rig_from_world = rigid3d(matrix)
    with pytest.raises(ValueError, match="seed poses"):
        assert_same_seed_poses(reference, candidate)


def test_all_seed_features_are_remapped_from_reference_with_explicit_invalid_placeholders():
    pycolmap = pytest.importorskip("pycolmap")
    reference = small_reference()
    reference.images[1].points2D.append(pycolmap.Point2D([1000., 512.]))
    candidate = deepcopy(reference)
    for image in candidate.images.values():
        for point in image.points2D:
            point.xy = [400., 200.]
    rough = FisheyeCalibration(1920, 1920, 959.5, 959.5, 1000.)
    changed = FisheyeCalibration(1920, 1920, 959.5, 959.5, 1000.,
                                 focal_pixels=rough.focal * .4)
    result = remap_seed_feature_coordinates(reference, candidate, [rough] * 2, [changed] * 2)
    assert result["num_invalid_placeholder_features"] == 1
    assert not result["candidate_seed_xy_used"]
    np.testing.assert_array_equal(candidate.images[1].points2D[-1].xy, [-1., -1.])
    original_xy = reference.images[1].points2D[0].xy
    target_xy = candidate.images[1].points2D[0].xy
    assert np.linalg.norm(target_xy - original_xy) > 1.
    source_uv, valid = work_to_source_pixels(original_xy, pinhole_intrinsics(), "center", rough)
    transported_uv, target_valid = work_to_source_pixels(target_xy, pinhole_intrinsics(), "center", changed)
    assert valid and target_valid
    np.testing.assert_allclose(source_uv, transported_uv, atol=1e-8)
    np.testing.assert_array_equal(reference.images[1].points2D[-1].xy, [1000., 512.])
