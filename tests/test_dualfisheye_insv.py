import json
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ffba.dualfisheye.insv import (
    FOOTER_SIZE,
    MAGIC,
    InsvFormatError,
    calibration_report,
    decode_lens_metadata,
    extract_insv_calibration,
    parse_offset_string,
    read_metadata_payload,
)

V3 = (
    "2_2.014930_2988.220_2987.890_1567.110_1529.350_-0.288_0.143_-179.862_"
    "0.000000_0.000000_0.000000_0.23435047_-0.30983615_-0.88273162_"
    "0.00081769_-0.00068621_6272_3072_62_"
    "2.014930_2993.030_2992.640_4701.940_1532.040_0.250_-0.006_0.431_"
    "-0.000053_-0.000060_-0.039948_0.23814762_-0.30738661_-0.94659877_"
    "-0.00025536_-0.00057454_6272_3072_62_199680"
)
V2 = (
    "2_1632.390_1565.110_1530.980_-0.233_0.194_-179.824_"
    "0_0_0_1_-0.07414827_0.14683999_-0.07283983_6272_3072_62_"
    "1634.210_4700.280_1532.000_0.235_0.038_0.400_"
    "0.001904_0.000512_-0.040024_1_-0.07726109_0.15148522_-0.07460231_"
    "6272_3072_62_134144"
)
V6 = (
    "2_2.455430_7202.430_7202.430_3846.080_3859.860_-0.791_-0.834_89.046_"
    "0_0_0_1.27879834_-0.57531703_-1.96965921_23.29715919_0_"
    "-0.00266324_-0.00013396_-0.00428481_0.00916666_0.00291560_"
    "-0.00001165_-0.02025799_-0.01130846_15488_7744_193_"
    "2.455430_7203.730_7203.730_11611.400_3880.680_0.742_-0.756_90.589_"
    "-0.000155_-0.000119_-0.032320_1.29516268_-1.05877101_1.93417203_"
    "13.55101490_0_0.00043749_0.00092812_-0.00886081_0.00254070_"
    "0.00065849_-0.00104459_0.00054944_-0.00351561_15488_7744_193_394240"
)


def varint(value):
    result = bytearray()
    while value > 127:
        result.append((value & 127) | 128)
        value >>= 7
    result.append(value)
    return bytes(result)


def message(fields):
    output = b""
    for number, value in fields:
        if isinstance(value, str):
            value = value.encode()
        if isinstance(value, bytes):
            output += varint((number << 3) | 2) + varint(len(value)) + value
        else:
            output += varint(number << 3) + varint(value)
    return output


def metadata():
    return message(
        [
            (1, "private-serial"),
            (2, "Insta360 OneRS"),
            (11, b"private-gps"),
            (19, message([(1, 2944), (2, 2880)])),
            (27, message([(1, 3136), (2, 3072), (3, 3136), (4, 3072)])),
            (53, V2),
            (54, V3),
            (55, V2),
            (56, V3),
            (99, b"unrelated-new-field"),
        ]
    )


def trailer(records):
    data = b"".join(
        payload + struct.pack("<BBI", fmt, record_id, len(payload))
        for fmt, record_id, payload in records
    )
    return data + bytes(32) + struct.pack("<II", len(data) + FOOTER_SIZE, 3) + MAGIC


def test_extract_preserves_models_and_domains_without_exposing_telemetry(tmp_path):
    payload = metadata()
    path = tmp_path / "sample.insv"
    path.write_bytes(
        b"video-container" + trailer([(1, 1, payload), (0, 3, b"skip-imu")])
    )
    before = path.read_bytes()
    output = tmp_path / "out"
    output.mkdir()
    (output / "ffprobe.json").write_text('{"streams": []}')
    report = extract_insv_calibration(path, output, working_size=1920)
    assert path.read_bytes() == before
    assert (output / "metadata_payload.bin").read_bytes() == payload
    assert (output / "ffprobe.json").read_text() == '{"streams": []}'
    saved = json.loads((output / "insv_calibration.json").read_text())
    assert saved == report
    assert "private-serial" not in json.dumps(report)
    assert "private-gps" not in json.dumps(report)
    assert report["schema"] == "ffba.insv_lens_metadata.v1"
    assert not report["compatible_with_existing_calibration_json"]
    assert report["required_projection_model"] == "MEI_BROWN"
    assert report["media_original_equal"] == {"offset_v2": True, "offset_v3": True}
    assert report["baseline_metres_candidate"] == pytest.approx(0.03994808021670128)
    lens = report["offsets"]["offset_v3"]["lenses"][1]
    assert lens["calibration_domain"]["cx"] == 4701.94
    assert lens["local_domain"]["cx"] == pytest.approx(1565.94)
    assert lens["local_domain"]["width"] == 3136
    assert lens["xi"] == 2.01493
    assert lens["distortion"]["p1"] == -0.00025536
    scaled = report["conditional_scaled_intrinsics"]
    assert not scaled["verified"]
    assert scaled["lenses"][1]["camera_matrix"][0][0] == pytest.approx(
        2993.03 * 1920 / 3136
    )
    assert scaled["lenses"][1]["model"] == "MEI_BROWN"
    assert all(value is False for value in report["validation"].values())


def test_v2_remains_a_distinct_theta_model():
    parsed = parse_offset_string(V2)
    lens = parsed["lenses"][0]
    assert lens["model"] == "INSTA360_THETA_POLYNOMIAL"
    assert lens["theta_polynomial_coefficients"] == [
        1,
        -0.07414827,
        0.14683999,
        -0.07283983,
    ]
    assert "fx" not in lens
    assert "distortion" not in lens
    report = calibration_report({"offset_v2": V2}, {}, working_size=1920)
    assert report["required_projection_model"] == "INSTA360_THETA_POLYNOMIAL"
    assert report["conditional_scaled_intrinsics"]["lenses"] == []


def test_indexed_metadata_without_per_record_descriptor(tmp_path):
    payload = metadata()
    directory = struct.pack("<BBII", 1, 1, len(payload), 0)
    data = payload + directory + struct.pack("<BBI", 0, 0, len(directory))
    path = tmp_path / "indexed.insv"
    path.write_bytes(
        b"prefix"
        + data
        + bytes(32)
        + struct.pack("<II", len(data) + FOOTER_SIZE, 3)
        + MAGIC
    )
    read, location = read_metadata_payload(path)
    assert read == payload
    assert location["used_directory"]
    assert location["metadata_offset"] == len(b"prefix")


@pytest.mark.parametrize(
    "mutation", ["magic", "trailer_size", "record_size", "format", "empty_record"]
)
def test_trailer_rejects_corrupt_bounds_and_formats(tmp_path, mutation):
    data = bytearray(b"prefix" + trailer([(1, 1, metadata())]))
    if mutation == "magic":
        data[-1] ^= 1
    elif mutation == "trailer_size":
        struct.pack_into("<I", data, len(data) - 40, len(data) + 1)
    elif mutation == "record_size":
        struct.pack_into("<I", data, len(data) - FOOTER_SIZE - 4, len(data))
    elif mutation == "empty_record":
        struct.pack_into("<I", data, len(data) - FOOTER_SIZE - 4, 0)
    else:
        data[-FOOTER_SIZE - 6] = 2
    path = tmp_path / "bad.insv"
    path.write_bytes(data)
    with pytest.raises(InsvFormatError):
        read_metadata_payload(path)


def test_directory_offsets_cannot_reach_video_or_footer(tmp_path):
    payload = metadata()
    directory = struct.pack("<BBII", 1, 1, len(payload), 0xFFFFFFFF)
    data = payload + directory + struct.pack("<BBI", 0, 0, len(directory))
    path = tmp_path / "bad-index.insv"
    path.write_bytes(
        data + bytes(32) + struct.pack("<II", len(data) + FOOTER_SIZE, 3) + MAGIC
    )
    with pytest.raises(InsvFormatError, match="Directory entry"):
        read_metadata_payload(path)


@pytest.mark.parametrize(
    "payload", [b"\x00", b"\x80", b"\x12\x10short", b"\x08" + b"\xff" * 10, b"\x13"]
)
def test_metadata_rejects_malformed_protobuf(payload):
    with pytest.raises(InsvFormatError):
        decode_lens_metadata(payload)


def test_unknown_fixed_width_fields_are_skipped_without_decoding_them():
    extra = varint((101 << 3) | 1) + b"12345678" + varint((102 << 3) | 5) + b"1234"
    assert decode_lens_metadata(extra + metadata())["camera_type"] == "Insta360 OneRS"


@pytest.mark.parametrize(
    "mutation", ["nan", "short", "wrong_version", "negative_focal", "bad_frame"]
)
def test_offset_rejects_nonfinite_and_inconsistent_calibration(mutation):
    parts = V3.split("_")
    if mutation == "nan":
        parts[4] = "nan"
    elif mutation == "short":
        parts.pop(10)
    elif mutation == "wrong_version":
        parts[-1] = str(7 << 16)
    elif mutation == "negative_focal":
        parts[2] = "-1"
    else:
        parts[17] = "6273"
    with pytest.raises(InsvFormatError):
        parse_offset_string("_".join(parts))


def test_protobuf_dimensions_and_string_types_are_checked():
    with pytest.raises(InsvFormatError, match="dimension"):
        decode_lens_metadata(message([(19, message([(1, 0), (2, 100)]))]))
    with pytest.raises(InsvFormatError, match="wire type"):
        decode_lens_metadata(message([(54, 123)]))


def test_original_only_v3_is_available_without_claiming_equality():
    report = calibration_report({"original_offset_v3": V3}, {})
    assert report["selected_offset_field"] == "original_offset_v3"
    assert report["media_original_equal"] == {}


def test_original_difference_is_reported_and_media_value_is_selected():
    changed = V3.replace("1567.110", "1568.110")
    report = calibration_report({"offset_v3": changed, "original_offset_v3": V3}, {})
    assert report["selected_offset_field"] == "offset_v3"
    assert report["media_original_equal"] == {"offset_v3": False}
    assert report["offsets"]["offset_v3"]["lenses"][0]["local_domain"]["cx"] == 1568.11


def test_legacy_circle_is_not_treated_as_a_calibrated_fisheye_model():
    text = "2_1634.040_1565.090_1530.150_-0.315_0.199_-179.830_1636.290_4700.390_1531.250_0.280_0.037_0.406_6272_3072_3134"
    report = calibration_report({"offset": text}, {})
    assert report["required_projection_model"] == "INSTA360_LEGACY_CIRCLE_ONLY"
    lens = report["offsets"]["offset"]["lenses"][1]
    assert lens["radius_pixels"] == 1636.29
    assert "camera_matrix_local" not in lens


def test_external_mapping_does_not_infer_factory_identity_or_apply_rotation(tmp_path):
    path = tmp_path / "clip.insv"
    path.write_bytes(trailer([(1, 1, metadata())]))
    mapping = tmp_path / "stream_mapping.json"
    mapping.write_text(
        json.dumps(
            {
                "insv_video_stream": 0,
                "dataset_lens": "camera1",
                "image_rotation_degrees": 180,
            }
        )
    )
    report = extract_insv_calibration(path, working_size=1920, mapping_report=mapping)
    external = report["external_stream_mapping"]
    assert external["image_rotation_degrees"] == 180
    assert external["report_path"] == str(mapping.resolve())
    assert not external["factory_lens_index_semantics_verified"]
    assert not external["working_intrinsics_transform_applied"]
    # This remains a labelled factory-domain resize; the external rotation must
    # be applied separately once the lens's pixel mapping is validated.
    assert report["conditional_scaled_intrinsics"]["lenses"][0]["camera_matrix"][0][
        2
    ] == pytest.approx(1567.11 * 1920 / 3136)


def test_v6_preserves_all_thirteen_coefficients_and_prefers_latest_generation():
    report = calibration_report({"offset_v3": V3, "offset_v6": V6}, {})
    assert report["selected_offset_field"] == "offset_v6"
    assert report["required_projection_model"] == "MEI_RADTAN_PRO"
    lens = report["offsets"]["offset_v6"]["lenses"][1]
    assert lens["local_domain"]["width"] == 7744
    assert lens["local_domain"]["cx"] == pytest.approx(3867.4)
    assert lens["distortion"]["d3"] == 13.55101490
    assert lens["distortion"]["d12"] == -0.00351561
    assert len(lens["distortion"]) == 13
    assert "p1" not in lens["distortion"]


def test_v6_crop_then_scale_is_explicit_and_keeps_reverse_stream_binding_unverified():
    meta = {
        "offset_v6": V6,
        "original_offset_v6": V6,
        "stream_type": 4,
        "window_crop_info": {
            "src_width": 7744,
            "src_height": 7744,
            "dst_width": 7680,
            "dst_height": 7680,
        },
    }
    report = calibration_report(meta, {}, working_size=1920)
    cropped = report["conditional_crop_then_scale_intrinsics"]
    assert cropped["crop_offset_pixels"] == [32.0, 32.0]
    assert not cropped["verified"]
    assert cropped["lenses"][0]["camera_matrix"][0][2] == pytest.approx(
        (3846.08 - 32) / 4
    )
    assert cropped["lenses"][0]["camera_matrix"][0][0] == 7202.43 / 4
    assert cropped["lenses"][1]["distortion"]["d12"] == -0.00351561
    assert report["stream_layout_candidate"]["lens_to_video_stream"] == [1, 0]
    assert not report["stream_layout_candidate"]["verified"]
    assert report["media_original_equal"] == {"offset_v6": True}


def test_crop_candidate_rejects_negative_center_crop():
    meta = {
        "offset_v6": V6,
        "window_crop_info": {
            "src_width": 7744,
            "src_height": 7744,
            "dst_width": 8000,
            "dst_height": 8000,
        },
    }
    with pytest.raises(InsvFormatError, match="crop enlarges"):
        calibration_report(meta, {}, working_size=1920)


def test_single_stream_is_not_guessed_to_have_two_video_tracks():
    report = calibration_report({"offset_v3": V3, "stream_type": 1}, {})
    assert "stream_layout_candidate" not in report
