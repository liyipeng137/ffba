"""Check exact person-mask preparation without neural models or a GPU."""

import cv2
import numpy as np

from ffba.dualfisheye import preparation
from ffba.dualfisheye.geometry import (
    VIEW_NAMES,
    FisheyeCalibration,
    build_projection_maps,
    source_to_view_maps,
)


def source_dataset(tmp_path, captures=3):
    source = tmp_path / "source"
    for lens in (1, 2):
        directory = source / f"camera{lens}"
        directory.mkdir(parents=True)
        for capture in range(captures):
            image = np.full((64, 64, 3), 50 + 30 * capture + lens, np.uint8)
            assert cv2.imwrite(str(directory / f"frame_{capture:06d}.png"), image)
    return source


def test_empty_person_masks_never_build_native_inverse_maps(tmp_path, monkeypatch):
    source = source_dataset(tmp_path)

    class EmptyMasker:
        def mask_views(self, views):
            return [np.zeros(view.shape[:2], np.uint8) for view in views]

    def unexpected_inverse(*_args):
        raise AssertionError("All-zero masks must not create native inverse maps")

    monkeypatch.setattr(preparation, "source_to_view_maps", unexpected_inverse)
    output = tmp_path / "prepared"
    manifest = preparation.prepare_dataset(source, output, size=32, masker=EmptyMasker())
    for lens in (1, 2):
        for capture in range(3):
            mask = cv2.imread(str(output / "source_person_masks" / f"camera{lens}" / f"capture_{capture:06d}.png"), 0)
            assert not mask.any()
    for record in manifest["images"]:
        assert record["valid_fraction"] == record["projection_valid_fraction"]


def test_lazy_per_lens_maps_match_eager_masks_exactly_and_are_built_once(tmp_path, monkeypatch):
    source = source_dataset(tmp_path)
    calibrations = [FisheyeCalibration(64, 64, 31.5, 31.5, radius) for radius in (30, 29)]
    size, fov = 32, 110
    events = []
    calls = []
    nonempty = {(0, 1): 0, (1, 0): 1, (1, 1): 4, (2, 0): 2}

    def view_masks(capture, lens):
        masks = [np.zeros((size, size), np.uint8) for _ in VIEW_NAMES]
        if (capture, lens) in nonempty:
            masks[nonempty[capture, lens]][11:19, 13:21] = 255
        return masks

    class Masker:
        call = 0

        def mask_views(self, _views):
            capture, lens = divmod(self.call, 2)
            self.call += 1
            events.append(("mask", capture, lens))
            return view_masks(capture, lens)

    def inverse_builder(calibration, *args):
        lens = calibrations.index(calibration)
        calls.append(lens)
        events.append(("inverse", lens))
        return source_to_view_maps(calibration, *args)

    monkeypatch.setattr(preparation, "source_to_view_maps", inverse_builder)
    output = tmp_path / "prepared"
    manifest = preparation.prepare_dataset(source, output, size=size, fov=fov, calibrations=calibrations, masker=Masker())
    assert calls == [1, 0]
    assert events[:5] == [("mask", 0, 0), ("mask", 0, 1), ("inverse", 1), ("mask", 1, 0), ("inverse", 0)]

    # Reproduce the previous eager algorithm, including remapping zero masks
    # and unconditional dilation. Every saved source/view mask must agree.
    eager_inverse = [source_to_view_maps(c, size, fov) for c in calibrations]
    projections = [build_projection_maps(c, size, fov) for c in calibrations]
    for capture in range(3):
        for lens in (0, 1):
            expected_source = np.zeros((64, 64), np.uint8)
            for view, person in zip(VIEW_NAMES, view_masks(capture, lens), strict=True):
                u, v, valid = eager_inverse[lens][view]
                expected_source |= np.where(valid, cv2.remap(person, u, v, cv2.INTER_NEAREST), 0).astype(np.uint8)
            expected_source = cv2.dilate(expected_source, np.ones((5, 5), np.uint8))
            actual_source = cv2.imread(str(output / "source_person_masks" / f"camera{lens + 1}" / f"capture_{capture:06d}.png"), 0)
            np.testing.assert_array_equal(actual_source, expected_source)
            for record in manifest["images"]:
                if (record["capture_index"], record["lens_index"]) != (capture, lens):
                    continue
                u, v, valid = projections[lens][record["view_name"]]
                expected = (valid & (cv2.remap(expected_source, u, v, cv2.INTER_NEAREST) == 0)).astype(np.uint8) * 255
                actual = cv2.imread(str(output / record["mask_path"]), 0)
                np.testing.assert_array_equal(actual, expected)


def test_preparation_time_includes_projection_map_setup(tmp_path, monkeypatch):
    source = source_dataset(tmp_path, captures=1)
    clock = [100.0]

    def timed_maps(*args):
        clock[0] += 7.5
        return build_projection_maps(*args)

    monkeypatch.setattr(preparation, "build_projection_maps", timed_maps)
    monkeypatch.setattr(preparation.time, "time", lambda: clock[0])
    manifest = preparation.prepare_dataset(source, tmp_path / "prepared", size=32)
    assert manifest["preparation_seconds"] == 15.0
