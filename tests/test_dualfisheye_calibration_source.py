"""Vendor crop/pixel conventions and raw-mask reuse stay geometrically aligned."""

import json

import cv2
import numpy as np
import pytest

from ffba.dualfisheye.calibration_source import (
    calibrations_from_insv,
    select_source_calibration,
)
from ffba.dualfisheye.geometry import MeiCalibration, project_lens_rays
from ffba.dualfisheye.preparation import prepare_dataset


def vendor_report():
    lenses = [
        {
            "lens_index": index,
            "model": "MEI_BROWN",
            "local_domain": {"width": 400, "height": 400, "cx": 210, "cy": 190},
            "fx": 400,
            "fy": 420,
            "xi": 2,
            "distortion": {key: 0.0 for key in ("k1", "k2", "k3", "p1", "p2")},
        }
        for index in range(2)
    ]
    return {
        "selected_offset_field": "offset_v3",
        "offsets": {"offset_v3": {"lenses": lenses}},
        "metadata": {
            "window_crop_info": {
                "src_width": 400,
                "src_height": 400,
                "dst_width": 360,
                "dst_height": 360,
            }
        },
    }


def mapping():
    return {
        "pixel_convention": "continuous_corners",
        "cameras": {
            "camera1": {"lens_index": 1, "rotation_degrees": 180},
            "camera2": {"lens_index": 0, "rotation_degrees": 0},
        },
    }


def test_factory_axis_passes_through_crop_resize_and_rotation():
    cameras, transforms = calibrations_from_insv(
        vendor_report(), [(180, 180), (180, 180)], mapping()
    )
    # Corner-coordinate principal point (210,190), center crop (20,20),
    # resize 1/2: integer-center coordinates are (94.5,84.5).
    for camera, expected in zip(cameras, [(84.5, 94.5), (94.5, 84.5)], strict=True):
        uv, valid = project_lens_rays(np.array([[0.0, 0.0, 1.0]]), camera)
        assert valid[0]
        assert uv[0] == pytest.approx(expected)
        assert (camera.focal_pixels, camera.focal_y_pixels) == (200, 210)
    assert transforms[0]["crop"] == [20, 20, 360, 360]


def test_factory_conversion_rejects_ambiguous_or_impossible_mapping():
    mirrored = vendor_report()
    mirrored["offsets"]["offset_v3"]["mirror_flag_byte"] = 5
    with pytest.raises(ValueError, match="horizontal mirror"):
        calibrations_from_insv(mirrored, [(180, 180)] * 2, mapping())
    bindings = mapping()
    bindings["cameras"]["camera1"]["lens_index"] = 0
    with pytest.raises(ValueError, match="distinct"):
        calibrations_from_insv(vendor_report(), [(180, 180)] * 2, bindings)
    bindings = mapping()
    bindings["cameras"]["camera1"]["crop"] = [50, 0, 360, 360]
    with pytest.raises(ValueError, match="beyond"):
        calibrations_from_insv(vendor_report(), [(180, 180)] * 2, bindings)
    bindings = mapping()
    bindings.pop("pixel_convention")
    with pytest.raises(ValueError, match="continuous-corner"):
        calibrations_from_insv(vendor_report(), [(180, 180)] * 2, bindings)


def test_explicit_calibration_keeps_model_and_auto_reports_missing_mapping(tmp_path):
    cameras, _ = calibrations_from_insv(vendor_report(), [(180, 180)] * 2, mapping())
    path = tmp_path / "calibration.json"
    path.write_text(
        json.dumps(
            dict(
                zip(("camera1", "camera2"), [c.to_dict() for c in cameras], strict=True)
            )
        )
    )
    loaded, selection = select_source_calibration(
        tmp_path, "auto", calibration_json=path
    )
    assert all(isinstance(c, MeiCalibration) for c in loaded)
    assert selection["selected"] == "explicit_json"
    estimated, selection = select_source_calibration(
        tmp_path, "auto", insv_path="exists.insv"
    )
    assert estimated is None
    assert "mapping" in selection["fallback_reason"]
    with pytest.raises(ValueError, match="needs"):
        select_source_calibration(tmp_path, "insv")


class FixedMasker:
    def mask_views(self, views):
        masks = [np.zeros(v.shape[:2], np.uint8) for v in views]
        masks[0][20:40, 20:40] = 255
        return masks


def masked_source(tmp_path):
    source = tmp_path / "source"
    for name in ("camera1", "camera2"):
        (source / name).mkdir(parents=True)
        assert cv2.imwrite(
            str(source / name / "000.png"), np.full((180, 180, 3), 120, np.uint8)
        )
    prepared = tmp_path / "mask_reference"
    prepare_dataset(source, prepared, size=60, masker=FixedMasker())
    return source, prepared


def test_changed_projection_reuses_same_raw_person_mask_and_checks_cache(tmp_path):
    source, original = masked_source(tmp_path)
    cameras, _ = calibrations_from_insv(vendor_report(), [(180, 180)] * 2, mapping())
    output = tmp_path / "factory"
    manifest = prepare_dataset(
        source, output, size=60, calibrations=cameras, source_mask_prepared_dir=original
    )
    assert manifest["person_masks_enabled"]
    raw_mask = "source_person_masks/camera1/capture_000000.png"
    assert (output / raw_mask).read_bytes() == (original / raw_mask).read_bytes()
    assert (
        prepare_dataset(
            source,
            output,
            size=60,
            calibrations=cameras,
            source_mask_prepared_dir=original,
        )
        == manifest
    )
    mask = cv2.imread(str(original / raw_mask), cv2.IMREAD_GRAYSCALE)
    mask[0, 0] ^= 255
    assert cv2.imwrite(str(original / raw_mask), mask)
    with pytest.raises(ValueError, match="configuration differs"):
        prepare_dataset(
            source,
            output,
            size=60,
            calibrations=cameras,
            source_mask_prepared_dir=original,
        )


def test_cached_masks_reject_changed_source_or_wrong_dimensions(tmp_path):
    source, original = masked_source(tmp_path)
    raw_mask = original / "source_person_masks/camera1/capture_000000.png"
    assert cv2.imwrite(str(raw_mask), np.zeros((3, 3), np.uint8))
    with pytest.raises(ValueError, match="dimensions"):
        prepare_dataset(
            source, tmp_path / "bad_mask", size=60, source_mask_prepared_dir=original
        )
    image_path = source / "camera1/000.png"
    image = cv2.imread(str(image_path))
    image[0, 0] = 0
    assert cv2.imwrite(str(image_path), image)
    with pytest.raises(ValueError, match="changed"):
        prepare_dataset(
            source,
            tmp_path / "changed_source",
            size=60,
            source_mask_prepared_dir=original,
        )
