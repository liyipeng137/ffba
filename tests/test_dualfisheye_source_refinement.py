"""Shared source-focal recovery and holdout isolation on known rig geometry."""

from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from ffba.dualfisheye.evaluation import partition_tracks
from ffba.dualfisheye.geometry import (
    VIEW_NAMES,
    MeiCalibration,
    MeiRadtanProCalibration,
    pinhole_intrinsics,
    project_lens_rays,
)
from ffba.dualfisheye.scene import build_rig_reconstruction
from ffba.dualfisheye.source_refinement import refine_source_intrinsics


def synthetic_geometry():
    pycolmap = pytest.importorskip("pycolmap")
    captures = np.arange(4)
    records = [
        {
            "capture_index": int(c),
            "image_id": int(10 * c + 5 * lens + view + 1),
            "sensor_id": 5 * lens + view + 1,
            "image_name": f"{c}_{lens}_{name}.png",
        }
        for c in captures
        for lens in (0, 1)
        for view, name in enumerate(VIEW_NAMES)
    ]
    poses = np.repeat(np.eye(4)[None], 4, axis=0)
    poses[:, 0, 3] = [-0.3, -0.1, 0.1, 0.3]
    back = np.diag([-1.0, 1.0, -1.0, 1.0])
    back[2, 3] = -0.03
    reconstruction = build_rig_reconstruction(
        records, captures, poses, back, pinhole_intrinsics(), 1024
    )
    truth = [
        MeiCalibration(
            1920,
            1920,
            960,
            962,
            1000,
            2.0,
            1800,
            1840,
            (0.25, -0.3, -0.85, 0.001, -0.0005),
        ),
        MeiRadtanProCalibration(
            1920,
            1920,
            957,
            959,
            1000,
            2.45,
            1790,
            1800,
            distortion=(
                1.2,
                -0.5,
                -1.8,
                20,
                0,
                -0.002,
                0.001,
                -0.004,
                0.008,
                0.003,
                -0.001,
                -0.02,
                -0.01,
            ),
        ),
    ]
    tracks = []
    rng = np.random.default_rng(5)
    for lens in (0, 1):
        for xyz in rng.uniform([-1, -0.8, 4], [1, 0.8, 7], (24, 3)):
            if lens:
                xyz[2] *= -1
            track, rows = pycolmap.Track(), []
            for capture in captures:
                image = reconstruction.images[int(10 * capture + 5 * lens + 1)]
                local = image.cam_from_world().matrix() @ np.r_[xyz, 1]
                f, cx, cy = reconstruction.cameras[image.camera_id].params
                index = len(image.points2D)
                image.points2D.append(
                    pycolmap.Point2D(local[:2] / local[2] * f + [cx, cy])
                )
                track.add_element(image.image_id, index)
                uv, valid = project_lens_rays(local, truth[lens])
                assert valid
                rows.append(
                    {
                        "image_name": image.name,
                        "point2D_idx": index,
                        "image_id": image.image_id,
                        "frame_id": image.frame_id,
                        "lens_index": lens,
                        "source_uv": uv.tolist(),
                    }
                )
            point_id = reconstruction.add_point3D(xyz, track)
            tracks.append({"reference_point_id": point_id, "observations": rows})
    initial = [
        replace(c, focal_pixels=c.focal * 0.92, focal_y_pixels=c.focal_y * 1.07)
        for c in truth
    ]
    return reconstruction, tracks, initial, truth


def test_source_focal_fit_recovers_both_shared_lenses_without_mutating_model():
    reconstruction, tracks, initial, truth = synthetic_geometry()
    frozen = deepcopy(tracks)
    original_points = {i: p.xyz.copy() for i, p in reconstruction.points3D.items()}
    original_poses = {
        i: p.cam_from_world().matrix().copy() for i, p in reconstruction.images.items()
    }
    candidates, report = refine_source_intrinsics(reconstruction, tracks, initial)
    for candidate, actual in zip(candidates, truth, strict=True):
        np.testing.assert_allclose(
            [candidate.focal, candidate.focal_y],
            [actual.focal, actual.focal_y],
            atol=1e-7,
        )
        assert candidate.xi == actual.xi
        assert candidate.distortion == actual.distortion
        assert candidate.cx == actual.cx and candidate.cy == actual.cy
    assert report["training_before"]["median_all"] > 1
    assert report["training_after"]["p95_all"] < 1e-7
    assert report["heldout_after"]["p95_all"] < 1e-7
    assert report["requires_reprojection_and_pinhole_bae"]
    assert not report["accepted_for_export"]
    assert tracks == frozen
    for i, xyz in original_points.items():
        np.testing.assert_array_equal(reconstruction.points3D[i].xyz, xyz)
    for i, pose in original_poses.items():
        np.testing.assert_array_equal(
            reconstruction.images[i].cam_from_world().matrix(), pose
        )


def test_heldout_pixels_do_not_affect_candidate_focal_lengths():
    reconstruction, tracks, initial, _ = synthetic_geometry()
    baseline, _ = refine_source_intrinsics(reconstruction, tracks, initial)
    contaminated = deepcopy(tracks)
    _, heldout = partition_tracks(contaminated, 0.2, 42)
    for track in heldout:
        for row in track["observations"]:
            row["source_uv"] = (np.asarray(row["source_uv"]) + [500, -500]).tolist()
    candidates, report = refine_source_intrinsics(reconstruction, contaminated, initial)
    for candidate, expected in zip(candidates, baseline, strict=True):
        np.testing.assert_array_equal(
            [candidate.focal, candidate.focal_y], [expected.focal, expected.focal_y]
        )
    assert report["heldout_after"]["median_all"] > 700


def test_missing_model_observations_remain_failures_in_fixed_denominator():
    reconstruction, tracks, initial, _ = synthetic_geometry()
    train, _ = partition_tracks(tracks, 0.2, 42)
    reconstruction.delete_point3D(train[0]["reference_point_id"])
    _, report = refine_source_intrinsics(reconstruction, tracks, initial)
    expected_count = sum(len(t["observations"]) for t in train)
    assert report["training_after"]["num_observations"] == expected_count
    assert report["training_before"]["num_nonfinite"] == 4
    assert report["training_after"]["num_nonfinite"] == 4
    assert report["structural_failure_counts"] == {"unreconstructed_observation": 4}


def test_focal_constraints_are_reported_without_silent_acceptance():
    reconstruction, tracks, initial, _ = synthetic_geometry()
    _, report = refine_source_intrinsics(
        reconstruction, tracks, initial, focal_ratio_bounds=(0.99, 1.01)
    )
    assert all(lens["ratio_at_bound"] for lens in report["lenses"])
    assert not report["accepted_for_export"]
    assert report["training_after"]["median_all"] > 1
    with pytest.raises(ValueError, match="enclose one"):
        refine_source_intrinsics(
            reconstruction, tracks, initial, focal_ratio_bounds=(1, 2)
        )


def test_explicit_holdout_never_enters_fitting_and_needs_no_existing_points():
    reconstruction, tracks, initial, truth = synthetic_geometry()
    train, heldout = partition_tracks(tracks, 0.2, 42)
    for track in heldout:
        reconstruction.delete_point3D(track["reference_point_id"])
    candidates, report = refine_source_intrinsics(
        reconstruction,
        None,
        initial,
        training_tracks=train,
        heldout_tracks=heldout,
        heldout_independent_of_bae=True,
    )
    assert report["num_training_tracks"] == len(train)
    assert report["num_heldout_tracks"] == len(heldout)
    assert report["heldout_after"]["num_nonfinite"] == len(heldout) * 4
    assert report["heldout_cross_view_after"]["independent_of_bae"]
    assert report["heldout_cross_view_after"]["source_pixels"]["p95_all"] < 1e-7
    assert (
        report["heldout_cross_view_after"]["source_pixels"]["num_observations"]
        == len(heldout) * 2
    )
    for candidate, actual in zip(candidates, truth, strict=True):
        np.testing.assert_allclose(
            [candidate.focal, candidate.focal_y],
            [actual.focal, actual.focal_y],
            atol=1e-7,
        )
    with pytest.raises(ValueError, match="overlap"):
        refine_source_intrinsics(
            reconstruction,
            None,
            initial,
            training_tracks=train,
            heldout_tracks=heldout + train[:1],
        )
