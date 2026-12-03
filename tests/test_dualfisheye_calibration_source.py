"""Vendor crop/pixel conventions stay geometrically aligned."""

import json
import struct

import numpy as np
import pytest
from PIL import Image, PngImagePlugin

from ffba.dualfisheye.calibration_source import (
    calibrations_from_insv,
    select_source_calibration,
)
from ffba.dualfisheye.geometry import MeiCalibration, project_lens_rays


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
        "source": {"metadata_sha256": "synthetic-calibration"},
        "selected_offset_field": "offset_v3",
        "offsets": {"offset_v3": {"lenses": lenses}},
        "metadata": {
            "stream_type": 4,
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


def test_explicit_calibration_keeps_model_and_auto_reports_absent_insv(tmp_path):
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
        tmp_path, "auto"
    )
    assert estimated is None
    assert "INSV path" in selection["fallback_reason"]
    with pytest.raises(ValueError, match="needs"):
        select_source_calibration(tmp_path, "insv")


def image_sequence(tmp_path, sizes=((180, 180), (180, 180)), count=2):
    dataset = tmp_path / "images"
    for lens, size in enumerate(sizes, 1):
        folder = dataset / f"camera{lens}"
        folder.mkdir(parents=True)
        for index in range(count):
            Image.new("RGB", size, (50, 100, 150)).save(folder / f"{index:03d}.png")
    return dataset


def mock_insv_metadata(tmp_path, monkeypatch, report):
    path = tmp_path / "source.insv"
    path.write_bytes(b"source identity; metadata parser is exercised separately")
    monkeypatch.setattr("ffba.dualfisheye.calibration_source.extract_insv_calibration",
                        lambda *_args: report)
    monkeypatch.setattr("ffba.dualfisheye.video._probe_streams",
                        lambda *_args: [{"index": 0}, {"index": 1}])
    return path


@pytest.mark.parametrize("stream_type,indices", [(3, [0, 1]), (4, [1, 0])])
def test_existing_images_infer_stream_binding_and_uniform_full_frame_resize(tmp_path, monkeypatch, stream_type, indices):
    dataset = image_sequence(tmp_path)
    report = vendor_report()
    report["metadata"]["stream_type"] = stream_type
    insv = mock_insv_metadata(tmp_path, monkeypatch, report)
    cameras, selection = select_source_calibration(dataset, "insv", insv_path=insv)
    assert selection["mapping_path"] is None
    assert selection["mapping"]["source"] == "insv_stream_type"
    assert not selection["mapping"]["physical_front_back_identity_verified"]
    assert [r["lens_index"] for r in selection["transforms"]] == indices
    for camera in cameras:
        uv, valid = project_lens_rays(np.array([[0, 0, 1.0]]), camera)
        assert valid[0]
        assert uv[0] == pytest.approx([94.5, 84.5])
        assert (camera.focal, camera.focal_y) == (200, 210)
        assert (camera.width, camera.height) == (180, 180)
    assert "uniform resize" in selection["input_contract"]


@pytest.mark.parametrize("ordinal", ["00", "10"])
@pytest.mark.parametrize("symlink", [False, True])
def test_image_metadata_single_stream_uses_filename_binding_without_companion(tmp_path, monkeypatch, ordinal, symlink):
    dataset = image_sequence(tmp_path)
    metadata_source = mock_insv_metadata(tmp_path, monkeypatch, vendor_report())
    insv = metadata_source.with_name(f"VID_20260913_174452_{ordinal}_003.insv")
    if symlink:
        insv.symlink_to(metadata_source)
    else:
        metadata_source.rename(insv)
    monkeypatch.setattr("ffba.dualfisheye.video._probe_streams", lambda *_args: [{"index": 0}])
    _, selection = select_source_calibration(dataset, "insv", insv_path=insv)
    # Single-file stream_type=4 would reverse these lenses; _00_/_10_ takes
    # priority just as it does in direct video decoding, including _10_ input.
    assert [item["lens_index"] for item in selection["transforms"]] == [0, 1]
    assert selection["mapping"]["source"] == "paired_filename_layout"
    assert selection["stream_layout"]["kind"] == "paired_single_stream_files"
    assert "_00_/_10_" in selection["input_contract"]


def test_image_metadata_unknown_single_stream_filename_requires_mapping(tmp_path, monkeypatch):
    dataset = image_sequence(tmp_path)
    insv = mock_insv_metadata(tmp_path, monkeypatch, vendor_report())
    monkeypatch.setattr("ffba.dualfisheye.video._probe_streams", lambda *_args: [{"index": 0}])
    with pytest.raises(ValueError, match="Unknown paired INSV filenames.*explicit"):
        select_source_calibration(dataset, "insv", insv_path=insv)
    bindings = tmp_path / "mapping.json"
    bindings.write_text(json.dumps(mapping()))
    monkeypatch.setattr("ffba.dualfisheye.video._probe_streams",
                        lambda *_args: pytest.fail("Explicit mapping must not require video layout"))
    assert select_source_calibration(dataset, "insv", insv_path=insv, mapping_json=bindings)[1]["selected"] == "insv"


@pytest.mark.parametrize("window", [{}, {"src_width": 402, "src_height": 400,
                                          "dst_width": 360, "dst_height": 360}])
def test_supplied_insv_rejects_unknown_window_instead_of_guessing_full_crop(tmp_path, monkeypatch, window):
    dataset = image_sequence(tmp_path)
    report = vendor_report()
    report["metadata"]["window_crop_info"] = window
    insv = mock_insv_metadata(tmp_path, monkeypatch, report)
    with pytest.raises(ValueError, match="Unknown.*crop"):
        select_source_calibration(dataset, "auto", insv_path=insv)


def test_existing_explicit_mapping_overrides_unknown_window_and_keeps_known_resize_rotation(tmp_path, monkeypatch):
    dataset = image_sequence(tmp_path, ((180, 90), (180, 90)))
    report = vendor_report()
    report["metadata"]["window_crop_info"] = {}
    insv = mock_insv_metadata(tmp_path, monkeypatch, report)
    bindings = mapping()
    bindings["source_insv"] = str(insv)
    for binding in bindings["cameras"].values():
        binding["crop"] = [20, 20, 360, 360]
    path = tmp_path / "mapping.json"
    path.write_text(json.dumps(bindings))
    cameras, selection = select_source_calibration(dataset, "insv", insv_path=insv, mapping_json=path)
    assert selection["mapping"]["source"] == "explicit_mapping"
    assert [r["lens_index"] for r in selection["transforms"]] == [1, 0]
    assert [r["rotation_degrees"] for r in selection["transforms"]] == [180, 0]
    assert all((c.focal, c.focal_y) == (200, 105) for c in cameras)


def test_automatic_mapping_rejects_aspect_change_and_unknown_stream_type(tmp_path, monkeypatch):
    dataset = image_sequence(tmp_path, ((180, 90), (180, 90)))
    report = vendor_report()
    insv = mock_insv_metadata(tmp_path, monkeypatch, report)
    with pytest.raises(ValueError, match="uniform resize"):
        select_source_calibration(dataset, "insv", insv_path=insv)
    report["metadata"]["stream_type"] = 99
    with pytest.raises(ValueError, match="stream_type.*explicit"):
        select_source_calibration(dataset, "insv", insv_path=insv)


def test_image_calibration_rejects_exif_rotation_and_later_size_change(tmp_path, monkeypatch):
    dataset = image_sequence(tmp_path)
    insv = mock_insv_metadata(tmp_path, monkeypatch, vendor_report())
    path = dataset / "camera2/001.png"
    Image.new("RGB", (90, 90)).save(path)
    with pytest.raises(ValueError, match="dimensions change.*camera2"):
        select_source_calibration(dataset, "insv", insv_path=insv)
    Image.new("RGB", (180, 180)).save(path)
    rotated = dataset / "camera1/000.jpg"
    exif = Image.Exif()
    exif[274] = 3  # Square images retain their dimensions after 180 degrees.
    Image.new("RGB", (180, 180)).save(rotated, exif=exif)
    (dataset / "camera1/000.png").unlink()
    with pytest.raises(ValueError, match="EXIF image rotation"):
        select_source_calibration(dataset, "insv", insv_path=insv)


def test_png_geometry_validation_skips_pixel_decode(tmp_path, monkeypatch):
    dataset = image_sequence(tmp_path)
    insv = mock_insv_metadata(tmp_path, monkeypatch, vendor_report())
    monkeypatch.setattr(PngImagePlugin.PngImageFile, "load",
                        lambda *_args: pytest.fail("Image geometry inspection must not decode PNG pixels"))
    assert select_source_calibration(dataset, "insv", insv_path=insv)[1]["selected"] == "insv"


@pytest.mark.parametrize("after_pixels", [False, True])
def test_png_exif_rotation_is_rejected_even_after_pixel_chunks(tmp_path, monkeypatch, after_pixels):
    dataset = image_sequence(tmp_path)
    insv = mock_insv_metadata(tmp_path, monkeypatch, vendor_report())
    path = dataset / "camera1/000.png"
    exif = Image.Exif()
    exif[274] = 3
    Image.new("RGB", (180, 180)).save(path, exif=exif)
    if after_pixels:
        # A valid PNG may place eXIf after compressed image data. Move the
        # existing metadata chunk there while retaining its original CRC.
        data = path.read_bytes()
        chunks, offset = [], 8
        while offset < len(data):
            length = struct.unpack(">I", data[offset:offset + 4])[0]
            chunks.append(data[offset:offset + length + 12])
            offset += length + 12
        metadata = next(chunk for chunk in chunks if chunk[4:8] == b"eXIf")
        chunks.remove(metadata)
        chunks.insert(-1, metadata)
        path.write_bytes(data[:8] + b"".join(chunks))
    monkeypatch.setattr(PngImagePlugin.PngImageFile, "load",
                        lambda *_args: pytest.fail("EXIF inspection must not decode PNG pixels"))
    with pytest.raises(ValueError, match="EXIF image rotation"):
        select_source_calibration(dataset, "insv", insv_path=insv)


@pytest.mark.parametrize("field,value,message", [
    ("rotation_degrees", 90, "Only 0/180"),
    ("flip_horizontal", True, "Mirrored"),
    ("crop", [False, 0, 360, 360], "finite numbers"),
])
def test_explicit_mapping_rejects_unsupported_transforms(field, value, message):
    bindings = mapping()
    bindings["cameras"]["camera1"][field] = value
    with pytest.raises(ValueError, match=message):
        calibrations_from_insv(vendor_report(), [(180, 180)] * 2, bindings)
