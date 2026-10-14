"""Projection correctness for vendor Mei sources; fixtures include real V3/V6."""

import numpy as np
import pytest

from ffba.dualfisheye.geometry import (
    FisheyeCalibration,
    MeiCalibration,
    MeiRadtanProCalibration,
    _mei_distort,
    build_projection_maps,
    calibration_from_dict,
    project_lens_rays,
    source_pixels_to_rays,
    source_to_view_maps,
    transform_calibration,
)


def brown_camera():
    return MeiCalibration(
        1920,
        1920,
        959.7387755102042,
        963.34375,
        1100,
        2.01493,
        1829.5224489795917,
        1867.43125,
        (0.23435047, -0.30983615, -0.88273162, -0.00081769, 0.00068621),
    )


def radtan_camera():
    # Real X6 V6 coefficients. The test's intrinsics use a specified crop/scale;
    # matching that crop to encoded footage is a separate integration check.
    return MeiRadtanProCalibration(
        1920,
        1920,
        953.52,
        956.965,
        1100,
        2.45543,
        1800.6075,
        distortion=(
            1.27879834,
            -0.57531703,
            -1.96965921,
            23.29715919,
            0,
            -0.00266324,
            -0.00013396,
            -0.00428481,
            0.00916666,
            0.0029156,
            -0.00001165,
            -0.02025799,
            -0.01130846,
        ),
    )


@pytest.mark.parametrize(
    "factory,expected",
    [
        (
            brown_camera,
            [
                [1076.5962177665353, 784.4307567092131],
                [1869.453894745573, 1148.6217928328274],
                [1834.7944613610416, 516.5085707607191],
            ],
        ),
        (
            radtan_camera,
            [
                [1054.50971401504, 805.4776337228327],
                [1812.2916069420153, 1128.796088805111],
                [1785.736455992852, 540.0123329629611],
            ],
        ),
    ],
)
def test_mei_published_formula_reference_pixels(factory, expected):
    # Reference values independently evaluated from video-types 0.1.1's
    # BrownV3/RadtanPro definitions, including a ray behind the lens plane.
    rays = np.array([[0.2, -0.3, 1], [1, 0.2, 0.01], [0.8, -0.4, -0.1]])
    pixels, valid = project_lens_rays(rays, factory())
    assert valid.all()
    np.testing.assert_allclose(pixels, expected, atol=1e-9)


@pytest.mark.parametrize("factory", [brown_camera, radtan_camera])
def test_mei_roundtrip_dense_azimuths_including_rear_hemisphere(factory):
    theta, phi = np.meshgrid(
        np.deg2rad([0, 40, 80, 90, 95, 99]),
        np.linspace(0, 2 * np.pi, 72, endpoint=False),
    )
    rays = np.stack(
        [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)],
        axis=-1,
    )
    calibration = factory()
    pixels, valid = project_lens_rays(rays * 3.7, calibration)
    recovered, valid_back = source_pixels_to_rays(
        pixels, calibration, return_valid=True
    )
    assert valid.sum() > 350
    assert (valid & (rays[..., 2] < 0)).any()
    np.testing.assert_array_equal(valid_back, valid)
    np.testing.assert_allclose(recovered[valid], rays[valid], atol=1e-9)
    assert np.isnan(recovered[~valid]).all()


@pytest.mark.parametrize("factory", [brown_camera, radtan_camera])
def test_analytic_distortion_jacobian_matches_finite_differences(factory):
    calibration = factory()
    plane = np.random.default_rng(12).uniform(-0.27, 0.27, (32, 2))
    _, derivative = _mei_distort(plane, calibration, jacobian=True)
    for axis in (0, 1):
        epsilon = np.zeros(2)
        epsilon[axis] = 1e-6
        numerical = (
            _mei_distort(plane + epsilon, calibration)
            - _mei_distort(plane - epsilon, calibration)
        ) / 2e-6
        np.testing.assert_allclose(derivative[..., axis], numerical, atol=1e-9)


@pytest.mark.parametrize("factory", [brown_camera, radtan_camera])
def test_resize_rotate_preserves_pixel_centres_and_tangential_geometry(factory):
    calibration = factory()
    transformed = transform_calibration(calibration, 1344, 1152, 180)
    rays = np.array([[0.3, 0.4, 1], [-0.2, 0.5, 0.3], [0.7, -0.3, -0.02]])
    old_pixels, _ = project_lens_rays(rays, calibration)
    new_rays = rays * [-1, -1, 1]
    new_pixels, valid = project_lens_rays(new_rays, transformed)
    expected = (old_pixels + 0.5) * [0.7, 0.6] - 0.5
    expected = [1343, 1151] - expected
    assert valid.all()
    np.testing.assert_allclose(new_pixels, expected, atol=1e-9)
    assert transformed.xi == calibration.xi


@pytest.mark.parametrize("factory", [brown_camera, radtan_camera])
def test_serialization_preserves_the_source_model(factory):
    calibration = factory()
    assert calibration_from_dict(calibration.to_dict()) == calibration
    assert not isinstance(
        calibration_from_dict(calibration.to_dict()), FisheyeCalibration
    )
    with pytest.raises(ValueError, match="Unsupported source camera"):
        calibration_from_dict({**calibration.to_dict(), "model": "OPENCV_FISHEYE"})


@pytest.mark.parametrize("factory", [brown_camera, radtan_camera])
def test_invalid_source_pixels_and_rays_are_excluded(factory):
    calibration = factory()
    uv = np.array([[np.nan, 1], [0, 0], [-20, 900], [1e9, 1e9]])
    rays, valid = source_pixels_to_rays(uv, calibration, return_valid=True)
    assert not valid.any()
    assert np.isnan(rays).all()
    _, valid = project_lens_rays(
        np.array([[0, 0, 0], [np.nan, 1, 1], [0, 0, -1]]), calibration
    )
    assert not valid.any()


def test_mei_rejects_noninvertible_sphere_or_distortion():
    with pytest.raises(ValueError, match="sphere branch"):
        MeiCalibration(240, 240, 119.5, 119.5, 110, 2, 200, fov_degrees=260)
    with pytest.raises(ValueError, match="folds"):
        MeiCalibration(
            240, 240, 119.5, 119.5, 110, 2, 200, distortion=(-20, 0, 0, 0, 0)
        )
    with pytest.raises(ValueError, match="Invalid"):
        MeiCalibration(240, 240, 119.5, 119.5, 110, 2, 200, distortion=(0,) * 13)


def test_mei_source_mask_maps_reject_border_and_nonexistent_rays():
    calibration = transform_calibration(brown_camera(), 120, 120)
    inverse = source_to_view_maps(calibration, size=61)
    for u, v, valid in inverse.values():
        assert np.isfinite(u).all() and np.isfinite(v).all()
        assert not valid[[0, -1], :].any()
        assert not valid[:, [0, -1]].any()
        assert ((u[~valid] == -1) & (v[~valid] == -1)).all()
        assert ((u[valid] >= 0) & (u[valid] <= 60)).all()
    maps = build_projection_maps(calibration, size=61)
    for x, y, valid in maps.values():
        assert ((x[valid] >= 1) & (x[valid] <= 118)).all()
        assert ((y[valid] >= 1) & (y[valid] <= 118)).all()
        rays, back_valid = source_pixels_to_rays(
            np.stack([x[valid], y[valid]], axis=-1), calibration, return_valid=True
        )
        assert back_valid.all()
        assert np.isfinite(rays).all()
