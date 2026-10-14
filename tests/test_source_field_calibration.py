"""Check the physical-source field model independently of GeoCalib's network."""

from dataclasses import replace

import numpy as np
import pytest

from ffba.dualfisheye.geometry import (
    FisheyeCalibration,
    pinhole_intrinsics,
    view_rotations,
)
from ffba.dualfisheye.source_field_calibration import (
    build_fixed_field_geometry,
    fit_shared_source_fields,
    predict_source_fields,
    theta_projection_jacobian,
)


def calibration():
    return FisheyeCalibration(1920, 1920, 959.5, 959.5, 1000)


def network_K(size=320):
    K = pinhole_intrinsics(1024, 110).copy()
    K[:2] *= size / 1024
    K[:2, 2] -= 0.5
    return K


def synthetic_observations(captures=4, grid_size=8):
    initial = [calibration(), calibration()]
    lens_rotations = np.stack([np.eye(3), np.diag([-1, 1, -1])])
    parts = []
    for capture in range(captures):
        for lens in range(2):
            for view_index, rotation in enumerate(view_rotations().values()):
                xx, yy = np.meshgrid(
                    np.linspace(12, 307, grid_size), np.linspace(12, 307, grid_size)
                )
                pixels = np.column_stack([xx.ravel(), yy.ravel()])
                fixed = build_fixed_field_geometry(
                    pixels, initial[lens], rotation, network_K()
                )
                keep = fixed["valid"]
                parts.append(
                    {
                        "source_uv": fixed["source_uv"][keep],
                        "inverse_map_jacobian": fixed["inverse_map_jacobian"][keep],
                        "lens_indices": np.full(keep.sum(), lens),
                        "capture_indices": np.full(keep.sum(), capture),
                        "pixels": pixels[keep],
                        "view_indices": np.full(keep.sum(), view_index),
                    }
                )
    observations = {
        key: np.concatenate([part[key] for part in parts]) for key in parts[0]
    }
    observations["up_weight"] = np.ones(len(observations["source_uv"]))
    observations["latitude_weight"] = np.ones(len(observations["source_uv"]))
    return observations, initial, lens_rotations


def test_original_camera_recovers_pinhole_fields_in_all_rotated_views():
    observations, initial, rotations = synthetic_observations(captures=1, grid_size=11)
    gravity = np.array([[0.12, -0.97, 0.21]])
    gravity /= np.linalg.norm(gravity, axis=-1, keepdims=True)
    result = predict_source_fields(observations, initial, rotations, gravity)
    K = network_K()
    view_rotations_list = list(view_rotations().values())
    for lens in range(2):
        for view_index, view_rotation in enumerate(view_rotations_list):
            keep = (observations["lens_indices"] == lens) & (
                observations["view_indices"] == view_index
            )
            xy = (observations["pixels"][keep] - K[:2, 2]) / np.diag(K)[:2]
            view_rays = np.column_stack([xy, np.ones(len(xy))])
            view_rays /= np.linalg.norm(view_rays, axis=-1, keepdims=True)
            view_gravity = view_rotation.T @ rotations[lens] @ gravity[0]
            sine_expected = view_rays @ view_gravity
            up_expected = view_gravity[:2] - xy * view_gravity[2]
            up_expected /= np.linalg.norm(up_expected, axis=-1, keepdims=True)
            assert np.allclose(result["sin_latitude"][keep], sine_expected, atol=1e-10)
            assert np.allclose(result["up"][keep], up_expected, atol=1e-10)
    assert np.any(result["theta"] > np.pi / 2)


def test_fixed_mapping_jacobian_matches_finite_differences():
    pixels = np.array([[159.5, 159.5], [260.0, 160.0], [15, 302]])
    rotation = view_rotations()["right"]
    fixed = build_fixed_field_geometry(pixels, calibration(), rotation, network_K())
    assert fixed["valid"].all()
    epsilon = 1e-3
    numerical = np.empty((len(pixels), 2, 2))
    for axis in range(2):
        offset = np.zeros(2)
        offset[axis] = epsilon
        plus = build_fixed_field_geometry(
            pixels + offset, calibration(), rotation, network_K()
        )
        minus = build_fixed_field_geometry(
            pixels - offset, calibration(), rotation, network_K()
        )
        numerical[:, :, axis] = (plus["source_uv"] - minus["source_uv"]) / (2 * epsilon)
    assert np.allclose(fixed["inverse_map_jacobian"] @ numerical, np.eye(2), atol=1e-9)


def test_theta_projection_jacobian_optical_axis_limit():
    jacobian = theta_projection_jacobian(
        np.array([[0, 0, 2.0]]), 600, 580, (0, 0, 0, 0)
    )
    assert np.allclose(jacobian[0], [[300, 0, 0], [0, 290, 0]])


def test_shared_fit_recovers_two_lenses_and_one_gravity_per_capture():
    observations, initial, rotations = synthetic_observations()
    known = [
        replace(
            initial[0],
            focal_pixels=initial[0].focal * 1.065,
            focal_y_pixels=initial[0].focal_y * 1.065,
            distortion=(0.019, 0, 0, 0),
        ),
        replace(
            initial[1],
            focal_pixels=initial[1].focal * 0.972,
            focal_y_pixels=initial[1].focal_y * 0.972,
            distortion=(-0.006, 0, 0, 0),
        ),
    ]
    gravity = np.array(
        [[0.10, -1, 0.12], [-0.14, -1, 0.16], [0.12, -1, -0.08], [-0.08, -1, -0.12]]
    )
    gravity /= np.linalg.norm(gravity, axis=-1, keepdims=True)
    fields = predict_source_fields(observations, known, rotations, gravity)
    observations["up"] = fields["up"]
    observations["sin_latitude"] = fields["sin_latitude"]
    result = fit_shared_source_fields(observations, initial, rotations, max_nfev=70)
    assert result["report"]["solver_success"]
    for expected, actual in zip(known, result["calibrations"]):
        assert actual.focal == pytest.approx(expected.focal, rel=2e-6)
        assert actual.distortion[0] == pytest.approx(expected.distortion[0], abs=2e-6)
        assert actual.cx == expected.cx
        assert actual.cy == expected.cy
    assert np.allclose(result["gravity_vectors"], gravity, atol=2e-6)
    assert result["report"]["final_cost"]["squared_mean"] < 1e-13


def test_invalid_trial_branch_produces_explicit_domain_excess():
    observations, initial, rotations = synthetic_observations(captures=1)
    distorted = [
        replace(
            c,
            focal_pixels=c.focal * 0.8,
            focal_y_pixels=c.focal_y * 0.8,
            distortion=(-0.05, 0, 0, 0),
        )
        for c in initial
    ]
    result = predict_source_fields(observations, distorted, rotations, [[0, -1, 0]])
    assert np.any(result["domain_excess"] > 0)
    assert np.isfinite(result["up"]).all()
    assert np.isfinite(result["sin_latitude"]).all()


def test_invalid_field_shapes_are_rejected():
    observations, initial, rotations = synthetic_observations(captures=1)
    observations["up"] = np.zeros((len(observations["source_uv"]), 3))
    observations["sin_latitude"] = np.zeros(len(observations["source_uv"]))
    with pytest.raises(ValueError, match="up"):
        fit_shared_source_fields(observations, initial, rotations)
