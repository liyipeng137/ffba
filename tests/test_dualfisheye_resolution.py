"""Sampling geometry, ten-view consistency, and immutable preparation caches."""

import json
import math
from dataclasses import replace

import cv2
import numpy as np
import pytest

from ffba.dualfisheye.geometry import (
    FisheyeCalibration,
    MeiCalibration,
    MeiRadtanProCalibration,
    pinhole_intrinsics,
    project_lens_rays,
)
from ffba.dualfisheye.preparation import prepare_dataset
from ffba.dualfisheye.resolution import (
    projection_fov_degrees,
    projection_pixel_scale,
    resolve_projection_resolution,
)


def coarse(width=1920, height=1920):
    return FisheyeCalibration(width, height, (width - 1) / 2, (height - 1) / 2,
                              min(width, height) / 2 * 25 / 24)


def test_coarse_nominal_density_and_controlled_fov():
    calibration = coarse()
    at_90 = resolve_projection_resolution([calibration] * 2, fov_degrees=90)
    at_110 = resolve_projection_resolution([calibration] * 2)
    assert at_90["unrounded_auto_size"] == pytest.approx(2000 / math.radians(100))
    assert at_90["size"] == 1152
    assert at_110["size"] == 1648
    assert at_110["unrounded_auto_size"] == pytest.approx(
        at_90["unrounded_auto_size"] * math.tan(math.radians(55))
    )
    assert not at_90["capped"] and not at_90["manual"]


@pytest.mark.parametrize("calibration_type", [MeiCalibration, MeiRadtanProCalibration])
def test_mei_uses_angular_density_not_unified_plane_focal(calibration_type):
    calibration = calibration_type(1920, 1920, 959.5, 959.5, 1000, xi=1.0,
                                   focal_pixels=1200, focal_y_pixels=1300)
    report = resolve_projection_resolution([calibration] * 2, fov_degrees=90)
    assert report["sources"][0]["native_pixels_per_radian"] == [600, 650]
    assert report["unrounded_auto_size"] == pytest.approx(1300)
    assert report["size"] == 1312
    # A finite-difference of the actual projection verifies both source axes.
    theta = 1e-6
    rays = np.array([[0, 0, 1], [math.sin(theta), 0, math.cos(theta)],
                     [0, math.sin(theta), math.cos(theta)]])
    uv, _ = project_lens_rays(rays, calibration)
    np.testing.assert_allclose([(uv[1, 0] - uv[0, 0]) / theta,
                               (uv[2, 1] - uv[0, 1]) / theta], [600, 650], rtol=1e-7)


def test_two_lens_two_axis_maximum_and_rectangular_budget_are_preserved():
    first = replace(coarse(2944, 2880), focal_pixels=800, focal_y_pixels=900)
    second = replace(coarse(1920, 1600), focal_pixels=600, focal_y_pixels=750)
    report = resolve_projection_resolution([first, second], source_max_side=1920,
                                           fov_degrees=90)
    assert report["sources"][0]["budget_scale"] == pytest.approx(1920 / 2944)
    assert report["sources"][0]["virtual_budget_size"] == pytest.approx([1920, 2880 * 1920 / 2944])
    assert report["sources"][1]["budget_scale"] == 1
    # The narrower source second lens has the highest post-budget y density.
    assert report["maximum_budget_pixels_per_radian"] == 750
    assert report["size"] == 1504
    assert report["source_resized"] is False
    assert (first.width, first.height, first.focal, first.focal_y) == (2944, 2880, 800, 900)


def test_source_budget_never_upsamples_and_manual_is_exact():
    calibration = coarse()
    no_budget = resolve_projection_resolution([calibration] * 2)
    larger_budget = resolve_projection_resolution([calibration] * 2, source_max_side=4096)
    assert no_budget["size"] == larger_budget["size"]
    assert larger_budget["sources"][0]["budget_scale"] == 1
    manual = resolve_projection_resolution([calibration] * 2, source_max_side=64,
                                          pinhole_size=1001, pinhole_max_size=1001)
    assert manual["manual"] and manual["size"] == 1001 and not manual["capped"]


def test_output_cap_is_exact_and_zero_disables_it():
    calibration = coarse(4096, 4096)
    assert resolve_projection_resolution([calibration] * 2)["size"] == 2048
    capped = resolve_projection_resolution([calibration] * 2, pinhole_max_size=1001)
    assert capped["size"] == 1001 and capped["capped"]
    assert resolve_projection_resolution([calibration] * 2, pinhole_max_size=0)["size"] > 2048
    assert resolve_projection_resolution([calibration] * 2, pinhole_max_size=7)["size"] == 7
    with pytest.raises(ValueError, match="exceeds"):
        resolve_projection_resolution([calibration] * 2, pinhole_size=1024, pinhole_max_size=1000)


@pytest.mark.parametrize("kwargs", [
    {"source_max_side": -1}, {"source_max_side": 19.2}, {"source_max_side": True},
    {"pinhole_size": -2}, {"pinhole_size": 32.0}, {"pinhole_max_size": -1},
    {"fov_degrees": 0}, {"fov_degrees": 180}, {"fov_degrees": float("nan")},
])
def test_invalid_resolution_requests_fail_before_projection(kwargs):
    with pytest.raises(ValueError):
        resolve_projection_resolution([coarse()] * 2, **kwargs)


def test_both_physical_lenses_are_required():
    with pytest.raises(ValueError, match="two"):
        resolve_projection_resolution([coarse()])


def test_pixel_scale_uses_focal_and_legacy_manifest_fallback():
    assert projection_pixel_scale({"work_size": 1024}) == 1
    assert projection_pixel_scale({"work_size": 2048}) == 2
    manifest = {"work_size": 1024, "work_fov_degrees": 90,
                "work_intrinsics": pinhole_intrinsics(1024, 90).tolist()}
    assert projection_pixel_scale(manifest) == pytest.approx(math.tan(math.radians(55)))
    assert projection_fov_degrees(manifest) == pytest.approx(90)
    manifest.pop("work_fov_degrees")
    assert projection_fov_degrees(manifest) == pytest.approx(90)
    assert projection_fov_degrees({}) == 110
    # Trust real K over an obsolete nominal size/FOV field for pixel scaling.
    manifest["work_size"] = 2048
    assert projection_pixel_scale(manifest) == pytest.approx(math.tan(math.radians(55)))
    assert projection_fov_degrees(manifest) == pytest.approx(math.degrees(2 * math.atan(2)))


def source_pair(tmp_path):
    source = tmp_path / "source"
    yy, xx = np.mgrid[:48, :64]
    image = np.stack([xx * 3, yy * 4, (xx + yy) * 2], -1).astype(np.uint8)
    for lens in (1, 2):
        path = source / f"camera{lens}" / "001.png"
        path.parent.mkdir(parents=True)
        assert cv2.imwrite(str(path), image)
    return source


def test_preparation_keeps_sources_native_and_emits_ten_consistent_views(tmp_path):
    source = source_pair(tmp_path)
    original = {p: p.read_bytes() for p in source.rglob("*.png")}
    calibrations = [replace(coarse(64, 48), focal_pixels=45, focal_y_pixels=55)] * 2
    output = tmp_path / "prepared"
    manifest = prepare_dataset(source, output, calibrations=calibrations, source_max_side=32)
    assert manifest["work_size"] == 80
    assert manifest["projection_resolution"]["sources"][0]["virtual_budget_size"] == [32, 24]
    assert manifest["source_calibrations"] == [c.to_dict() for c in calibrations]
    assert len(manifest["images"]) == 10
    for record in manifest["images"]:
        assert cv2.imread(str(output / record["path"])).shape[:2] == (80, 80)
        assert cv2.imread(str(output / record["mask_path"]), 0).shape == (80, 80)
    for path, contents in original.items():
        assert path.read_bytes() == contents
    np.testing.assert_allclose(manifest["work_intrinsics"], pinhole_intrinsics(80, 110))
    assert manifest["projection_resolution"]["pixel_scale"] == pytest.approx(projection_pixel_scale(manifest))


@pytest.mark.parametrize("changed", [
    {"source_max_side": 63}, {"pinhole_max_size": 1024}, {"fov": 90},
    {"calibrations": [replace(coarse(64, 48), cx=30)] * 2},
])
def test_sampling_policy_and_native_calibration_invalidate_preparation_cache(tmp_path, changed):
    source = source_pair(tmp_path)
    output = tmp_path / "prepared"
    original = prepare_dataset(source, output, size=32)
    assert prepare_dataset(source, output, size=32) == original
    with pytest.raises(ValueError, match="configuration differs"):
        prepare_dataset(source, output, size=32, **changed)


def test_person_dilation_is_scaled_before_backend_identity_without_double_scaling(tmp_path):
    source = source_pair(tmp_path)

    class Masker:
        dilation = 10

        @property
        def configuration(self):
            return {"dilation_work_pixels": self.dilation}

        def mask_views(self, views):
            return [np.zeros(image.shape[:2], np.uint8) for image in views]

    masker = Masker()
    output = tmp_path / "prepared"
    first = prepare_dataset(source, output, size=512, fov=90, masker=masker)
    expected = round(10 * projection_pixel_scale(first))
    assert masker.dilation == expected
    assert first["configuration"]["mask"]["dilation_reference_pixels"] == 10
    assert first["configuration"]["mask"]["backend"]["dilation_work_pixels"] == expected
    assert prepare_dataset(source, output, size=512, fov=90, masker=masker) == first
    assert masker.dilation == expected
    assert json.loads((output / "prepared_manifest.json").read_text()) == first


def test_old_preparation_cache_is_rejected_without_mutation(tmp_path):
    source = source_pair(tmp_path)
    output = tmp_path / "prepared"
    manifest = prepare_dataset(source, output, size=32)
    # Emulate the pre-adaptive identity; a complete old preparation must never
    # be silently reinterpreted under a changed sampling policy.
    manifest["configuration"].pop("projection_resolution")
    manifest["configuration"]["version"] = 1
    manifest["fingerprint"] = "legacy-preparation-identity"
    path = output / "prepared_manifest.json"
    path.write_text(json.dumps(manifest))
    before = path.read_bytes()
    with pytest.raises(ValueError, match="configuration differs"):
        prepare_dataset(source, output, size=32)
    assert path.read_bytes() == before
