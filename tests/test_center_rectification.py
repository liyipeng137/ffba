import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ffba.dualfisheye.center_rectification import (
    CenterRadialCalibration,
    build_center_rectification_maps,
    original_to_rectified_pixels,
    rectified_to_original_pixels,
    rectify_center_image,
)
from ffba.dualfisheye.geometry import pinhole_intrinsics


def calibration(size=101, k1=0, principal_offset=0):
    K = pinhole_intrinsics(size, 110)
    return CenterRadialCalibration(
        size, size, K[0, 0], K[1, 1],
        K[0, 2] - 0.5 + principal_offset,
        K[1, 2] - 0.5 + principal_offset, k1,
    )


def test_identity_keeps_colmap_half_pixel_centers_and_array_indices():
    source = calibration()
    xx, yy, valid = build_center_rectification_maps(source, 101, 110)
    grid_y, grid_x = np.mgrid[:101, :101]
    assert valid.all()
    np.testing.assert_allclose(xx, grid_x, atol=1e-6)
    np.testing.assert_allclose(yy, grid_y, atol=1e-6)
    xy = np.array([[0.5, 0.5], [50.5, 50.5], [100.5, 100.5]])
    result, accepted = original_to_rectified_pixels(xy, source, 101, 110)
    assert accepted.all()
    np.testing.assert_allclose(result, xy, atol=1e-12)


def test_geocalib_integer_principal_point_is_not_silently_recentered():
    # GeoCalib's default cx=size/2 is an integer-grid coordinate, not COLMAP K.
    source = calibration(principal_offset=0.5)
    source_axis_colmap = np.array([source.cx + 0.5, source.cy + 0.5])
    result, valid = original_to_rectified_pixels(source_axis_colmap, source, 101, 110)
    assert valid
    np.testing.assert_allclose(result, [50.5, 50.5], atol=1e-12)
    np.testing.assert_allclose(source.intrinsics_colmap[:2, 2], [51, 51])
    xx, yy, valid = build_center_rectification_maps(source, 101, 110)
    np.testing.assert_allclose([xx[50, 50], yy[50, 50]], [50.5, 50.5])
    assert not valid[-1, -1]


@pytest.mark.parametrize("k1", [-0.03, 0.03, 0.15])
def test_exact_inverse_roundtrip_on_asymmetric_calibration(k1):
    source = CenterRadialCalibration(1024, 1024, 300, 320, 510.25, 507.75, k1)
    xy = np.random.default_rng(42).uniform(150, 850, (300, 2))
    original, forward_valid = rectified_to_original_pixels(xy, source)
    restored, inverse_valid = original_to_rectified_pixels(original, source)
    assert forward_valid.any()
    assert inverse_valid[forward_valid].all()
    np.testing.assert_allclose(restored[forward_valid], xy[forward_valid], atol=1e-8)


def test_inverse_is_not_geocalib_first_order_approximation():
    source = CenterRadialCalibration(1024, 1024, 300, 300, 511.5, 511.5, 0.2)
    xy = np.array([[800, 700]])
    original, valid = rectified_to_original_pixels(xy, source)
    assert valid.all()
    restored, valid = original_to_rectified_pixels(original, source)
    assert valid.all()
    np.testing.assert_allclose(restored, xy, atol=1e-9)
    distorted = (original - source.intrinsics_colmap[:2, 2]) / [source.fx, source.fy]
    approximate = distorted * (1 - source.k1 * np.sum(distorted**2, -1))[:, None]
    K = pinhole_intrinsics()
    approximate = approximate * K[0, 0] + K[:2, 2]
    assert np.linalg.norm(approximate - xy) > 1


def test_forward_projection_matches_opencv_brown_model():
    source = CenterRadialCalibration(1024, 1024, 300, 320, 510.25, 507.75, 0.12)
    target = np.array([[400, 300], [700, 650], [512, 512]], dtype=np.float64)
    K = pinhole_intrinsics()
    rays = np.column_stack([(target - K[:2, 2]) / K[0, 0], np.ones(len(target))])
    source_K = source.intrinsics_colmap.copy()
    source_K[:2, 2] -= 0.5  # OpenCV's integer pixel-center convention.
    expected, _ = cv2.projectPoints(
        rays, np.zeros(3), np.zeros(3), source_K,
        np.array([source.k1, 0, 0, 0, 0], dtype=np.float64),
    )
    result, valid = rectified_to_original_pixels(target, source)
    assert valid.all()
    np.testing.assert_allclose(result, expected[:, 0] + 0.5, atol=1e-10)


def test_folded_negative_radial_branch_is_rejected_in_both_directions():
    source = calibration(101, k1=-0.2)
    K = pinhole_intrinsics(101, 110)
    # At ru=1.4, 1+3*k1*ru^2<0: this secondary branch must be rejected.
    target = np.array([K[0, 2] + K[0, 0] * 1.4, K[1, 2]])
    original, valid = rectified_to_original_pixels(target, source, 101, 110)
    assert not valid
    assert np.isnan(original).all()
    # rd=1 is beyond the maximum of the monotonic branch (~0.861).
    original = np.array([source.cx + 0.5 + source.fx, source.cy + 0.5])
    target, valid = original_to_rectified_pixels(original, source, 101, 110)
    assert not valid
    assert np.isnan(target).all()
    _, _, valid = build_center_rectification_maps(source, 101, 110)
    assert valid[50, 50]
    assert not valid[0, 0]


def test_nonfinite_and_outside_pixels_are_invalid():
    source = calibration()
    xy = np.array([[np.nan, 5], [np.inf, 1], [0, 50], [101, 50]])
    for project in (original_to_rectified_pixels, rectified_to_original_pixels):
        result, valid = project(xy, source, 101, 110)
        assert not valid.any()
        assert np.isnan(result).all()


def test_image_and_mask_share_warp_with_conservative_bilinear_support():
    source = calibration(principal_offset=0.5)
    yy, xx = np.mgrid[:101, :101]
    image = np.stack([xx, yy, np.ones_like(xx) * 100], -1).astype(np.float32)
    mask = np.ones((101, 101), np.uint8) * 255
    mask[50, 50] = 0
    result, output_mask, valid = rectify_center_image(image, mask, source, 101, 110)
    # A half-pixel shift mixes four source pixels; every output using the hole
    # is removed, rather than accepting it based on a nearest-neighbor mask.
    assert not output_mask[49:51, 49:51].any()
    np.testing.assert_allclose(result[49, 49], [49.5, 49.5, 100], atol=1e-6)
    np.testing.assert_allclose(result[50, 50], [50.5, 50.5, 100], atol=1e-6)
    np.testing.assert_allclose(result[20, 30], [30.5, 20.5, 100], atol=1e-6)
    assert output_mask[20, 30] == 255
    assert not valid[-1].any()
    assert not output_mask[-1].any()
    assert not result[-1].any()


def test_parameters_schema_and_shape_validation():
    source = calibration()
    assert CenterRadialCalibration.from_dict(source.to_dict()) == source
    with pytest.raises(ValueError, match="integer_centers"):
        CenterRadialCalibration(101, 101, 50, 50, 50, 50, 0, "continuous_corners")
    with pytest.raises(ValueError, match="positive focals"):
        CenterRadialCalibration(101, 101, -50, 50, 50, 50, 0)
    with pytest.raises(ValueError, match="Unsupported"):
        CenterRadialCalibration.from_dict({**source.to_dict(), "model": "simple_divisional"})
    with pytest.raises(ValueError, match="mask shape"):
        rectify_center_image(np.zeros((101, 101, 3), np.uint8), np.ones((100, 100)), source)
