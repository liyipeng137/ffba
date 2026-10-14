"""Read Insta360 lens metadata without decoding video or converting its model.

INSV offsets are vendor calibration strings. In particular, V3/V6 are Mei/unified
sphere with distinct distortion blocks, not COLMAP's OPENCV_FISHEYE model. This module
preserves that distinction and leaves video-track binding and pixel transforms
to a separate validation step.
"""

import hashlib
import json
import math
import struct
from pathlib import Path

MAGIC = b"8db42d694ccc418790edff439fe026bf"
FOOTER_SIZE = 72  # 32 padding, uint32 size, uint32 version, 32 magic
MAX_METADATA_BYTES = 1024 * 1024
MAX_INDEX_BYTES = 64 * 1024
MAX_RECORDS = 4096
TELEMETRY_PARSER_REVISION = "54c85e861641f957803ca91c1961d22e3f045137"
_SOURCE_BASE = (
    "https://github.com/AdrianEddy/telemetry-parser/blob/"
    f"{TELEMETRY_PARSER_REVISION}/src/insta360/"
)

_STRING_FIELDS = {
    2: "camera_type",
    3: "fw_version",
    4: "file_type",
    5: "offset",
    17: "original_offset",
    34: "original_offset_3d",
    53: "offset_v2",
    54: "offset_v3",
    55: "original_offset_v2",
    56: "original_offset_v3",
    111: "offset_v6",
    112: "original_offset_v6",
}
_INTEGER_FIELDS = {
    20: "frame_rate",
    46: "cam_posture",
    52: "media_data_rotate_angle",
    57: "focus_sensor",
    131: "stream_type",
    136: "capture_offset_version",
}
_NESTED_FIELDS = {
    19: ("dimension", {1: "width", 2: "height"}),
    27: (
        "window_crop_info",
        {1: "src_width", 2: "src_height", 3: "dst_width", 4: "dst_height"},
    ),
    44: ("resolution_size", {1: "width", 2: "height"}),
}


class InsvFormatError(ValueError):
    """The bounded trailer or calibration record is malformed/unsupported."""


def _read_exact(handle, count):
    value = handle.read(count)
    if len(value) != count:
        raise InsvFormatError("Truncated INSV trailer")
    return value


def read_metadata_payload(path):
    """Return the small protobuf record and its file offsets; skip other data.

    Supports backward record descriptors and an optional ten-byte-entry trailer
    directory. IMU, GPS and preview payloads are never read in the backward scan.
    """
    path = Path(path)
    file_size = path.stat().st_size
    if file_size < FOOTER_SIZE + 6:
        raise InsvFormatError("File is too short for an INSV trailer")
    with path.open("rb") as handle:
        handle.seek(file_size - FOOTER_SIZE)
        footer = _read_exact(handle, FOOTER_SIZE)
        if len(MAGIC) != 32 or footer[40:] != MAGIC:
            raise InsvFormatError("Missing 32-byte Insta360 trailer magic")
        trailer_size, version = struct.unpack_from("<II", footer, 32)
        if not FOOTER_SIZE + 6 <= trailer_size <= file_size:
            raise InsvFormatError("Insta360 trailer size is outside the file")
        if version == 0:
            raise InsvFormatError("Invalid zero trailer version")
        trailer_start = file_size - trailer_size
        records_end = file_size - FOOTER_SIZE
        location = {
            "file_size_bytes": file_size,
            "trailer_start": trailer_start,
            "trailer_size_bytes": trailer_size,
            "trailer_version": version,
        }

        def read_metadata(start, size, fmt, upper_bound, indexed):
            if fmt != 1:
                raise InsvFormatError("Lens metadata is not protobuf format 1")
            if not 0 < size <= MAX_METADATA_BYTES:
                raise InsvFormatError("Lens metadata exceeds the bounded size limit")
            if start < trailer_start or start + size > upper_bound:
                raise InsvFormatError("Lens metadata offset is outside trailer records")
            handle.seek(start)
            payload = _read_exact(handle, size)
            return payload, {
                **location,
                "metadata_offset": start,
                "metadata_size_bytes": size,
                "record_id": 1,
                "record_format": fmt,
                "used_directory": indexed,
            }

        for _ in range(MAX_RECORDS):
            descriptor_start = records_end - 6
            if descriptor_start < trailer_start:
                break
            handle.seek(descriptor_start)
            fmt, record_id, size = struct.unpack("<BBI", _read_exact(handle, 6))
            data_start = descriptor_start - size
            if data_start < trailer_start:
                raise InsvFormatError("Record size extends before the INSV trailer")
            if record_id == 1:
                return read_metadata(data_start, size, fmt, descriptor_start, False)
            if record_id == 0 and size:
                if fmt != 0 or size > MAX_INDEX_BYTES or size % 10:
                    raise InsvFormatError("Malformed or oversized trailer directory")
                handle.seek(data_start)
                directory = _read_exact(handle, size)
                metadata_entries = []
                for offset in range(0, size, 10):
                    item_id, item_fmt, item_size, relative = struct.unpack_from(
                        "<BBII", directory, offset
                    )
                    if not item_id:
                        continue
                    item_start = trailer_start + relative
                    if (
                        item_start < trailer_start
                        or item_start + item_size > data_start
                    ):
                        raise InsvFormatError("Directory entry is outside trailer data")
                    if item_id == 1:
                        metadata_entries.append((item_start, item_size, item_fmt))
                if len(metadata_entries) != 1:
                    raise InsvFormatError(
                        "Trailer directory must name one metadata record"
                    )
                return read_metadata(*metadata_entries[0], data_start, True)
            records_end = data_start
        raise InsvFormatError("No bounded protobuf lens metadata record found")


def _varint(data, position):
    value = 0
    for index in range(10):
        if position >= len(data):
            raise InsvFormatError("Truncated protobuf varint")
        byte = data[position]
        position += 1
        if index == 9 and byte > 1:
            raise InsvFormatError("Protobuf varint exceeds uint64")
        value |= (byte & 0x7F) << (7 * index)
        if byte < 0x80:
            return value, position
    raise InsvFormatError("Protobuf varint exceeds ten bytes")


def _protobuf_fields(data):
    position = 0
    while position < len(data):
        key, position = _varint(data, position)
        number, wire = key >> 3, key & 7
        if not 0 < number < 1 << 29:
            raise InsvFormatError("Invalid protobuf field number")
        if wire == 0:
            value, position = _varint(data, position)
        elif wire in (1, 2, 5):
            size = {1: 8, 5: 4}.get(wire)
            if wire == 2:
                size, position = _varint(data, position)
            end = position + size
            if end > len(data):
                raise InsvFormatError("Protobuf field extends beyond the payload")
            value = data[position:end]
            position = end
        else:
            raise InsvFormatError(f"Unsupported protobuf wire type {wire}")
        yield number, wire, value


def decode_lens_metadata(payload):
    """Decode calibration/geometry fields only, omitting identity and telemetry."""
    if not 0 < len(payload) <= MAX_METADATA_BYTES:
        raise InsvFormatError("Metadata payload is empty or oversized")
    output = {}
    for number, wire, value in _protobuf_fields(payload):
        if number in _STRING_FIELDS:
            if wire != 2:
                raise InsvFormatError("Calibration string has the wrong wire type")
            try:
                output[_STRING_FIELDS[number]] = value.decode("utf-8")
            except UnicodeDecodeError as error:
                raise InsvFormatError("Calibration string is not UTF-8") from error
        elif number in _INTEGER_FIELDS:
            if wire != 0:
                raise InsvFormatError("Metadata integer has the wrong wire type")
            output[_INTEGER_FIELDS[number]] = value
        elif number in _NESTED_FIELDS:
            if wire != 2:
                raise InsvFormatError("Geometry message has the wrong wire type")
            name, fields = _NESTED_FIELDS[number]
            nested = {}
            for nested_number, nested_wire, nested_value in _protobuf_fields(value):
                if nested_number in fields:
                    if nested_wire != 0 or not 0 < nested_value <= 0xFFFFFFFF:
                        raise InsvFormatError("Invalid geometry dimension")
                    nested[fields[nested_number]] = nested_value
            output[name] = nested
    return output


def parse_offset_string(text):
    """Parse V1/V2/V3/V6, retaining source models and their pixel domains."""
    parts = text.split("_")
    try:
        count, flags = int(parts[0]), int(parts[-1])
    except (ValueError, IndexError) as error:
        raise InsvFormatError(
            "Offset must start/end with integer count/flags"
        ) from error
    version = flags >> 16
    if flags < 0 or version not in (0, 2, 3, 6):
        raise InsvFormatError(f"Offset generation {version} is not supported")
    per_lens = {0: 6, 2: 16, 3: 19, 6: 27}[version]
    if not 1 <= count <= 16 or len(parts) != per_lens * count + (
        4 if version == 0 else 2
    ):
        raise InsvFormatError("Offset count does not match its calibration generation")
    try:
        numbers = [float(value) for value in parts]
    except ValueError as error:
        raise InsvFormatError("Offset contains a nonnumeric value") from error
    if not all(math.isfinite(value) for value in numbers):
        raise InsvFormatError("Offset contains a nonfinite value")
    lenses = []
    for index in range(count):
        values = numbers[1 + index * per_lens : 1 + (index + 1) * per_lens]
        if version == 0:
            radius, cx, cy, yaw, pitch, roll = values
            width, height = numbers[1 + count * per_lens : 3 + count * per_lens]
            lens_type = flags & 0xFF
            origin = None
            model = "INSTA360_LEGACY_CIRCLE_ONLY"
        elif version == 2:
            radius, cx, cy, yaw, pitch, roll = values[:6]
            origin = values[6:9]
            width, height, lens_type = values[13:16]
            model = "INSTA360_THETA_POLYNOMIAL"
        else:
            xi, fx, fy, cx, cy, yaw, pitch, roll = values[:8]
            origin = values[8:11]
            coefficient_count = 5 if version == 3 else 13
            width, height, lens_type = values[
                11 + coefficient_count : 14 + coefficient_count
            ]
            model = "MEI_BROWN" if version == 3 else "MEI_RADTAN_PRO"
            if xi < 0 or fx <= 0 or fy <= 0:
                raise InsvFormatError("Mei mirror parameter/focal length is invalid")
        if width <= 0 or height <= 0 or width != int(width) or height != int(height):
            raise InsvFormatError("Offset calibration frame dimensions are invalid")
        if lens_type < 0 or lens_type != int(lens_type):
            raise InsvFormatError("Offset lens type is not a nonnegative integer")
        lens_width = width / count
        if lens_width != int(lens_width):
            raise InsvFormatError(
                "Side-by-side calibration width is not divisible by lenses"
            )
        if version in (0, 2) and radius <= 0:
            raise InsvFormatError("Legacy calibration radius must be positive")
        local_cx = cx - index * lens_width
        lens = {
            "lens_index": index,
            "model": model,
            "lens_type": int(lens_type),
            "calibration_domain": {
                "width": int(width),
                "height": int(height),
                "layout": "lenses_side_by_side",
                "cx": cx,
                "cy": cy,
            },
            "local_domain": {
                "width": int(lens_width),
                "height": int(height),
                "cx": local_cx,
                "cy": cy,
                "x_offset_in_calibration_domain": index * lens_width,
            },
            "yaw_pitch_roll_degrees_raw": [yaw, pitch, roll],
            "rotation_status": "raw vendor angles; not converted to ffba rig coordinates",
        }
        if origin is not None:
            lens["origin_metres_candidate"] = origin
        if version in (3, 6):
            lens.update(
                xi=xi,
                fx=fx,
                fy=fy,
                camera_matrix_local=[
                    [fx, 0.0, local_cx],
                    [0.0, fy, cy],
                    [0.0, 0.0, 1.0],
                ],
                distortion=dict(
                    zip(
                        ("k1", "k2", "k3", "p1", "p2")
                        if version == 3
                        else tuple(f"d{i}" for i in range(13)),
                        values[11 : 11 + (5 if version == 3 else 13)],
                    )
                ),
            )
        else:
            lens["radius_pixels"] = radius
            if version == 2:
                lens["theta_polynomial_coefficients"] = values[9:13]
                lens["radial_formula"] = (
                    "r = f * theta * (c0 + c1*theta + c2*theta^2 + c3*theta^3)"
                )
                lens["focal_status"] = (
                    "requires the vendor lens-type field-angle convention"
                )
        lenses.append(lens)
    if (
        len(
            {
                (lens["local_domain"]["width"], lens["local_domain"]["height"])
                for lens in lenses
            }
        )
        != 1
    ):
        raise InsvFormatError("Offset lenses disagree on calibration frame dimensions")
    return {
        "version": 1 if version == 0 else version,
        "packed_flags": flags,
        "lens_count": count,
        "mirror_flag_byte": (flags >> 8) & 0xFF,
        "lenses": lenses,
        "origin_units_status": "metres according to reverse-engineered telemetry-parser; not validated here",
    }


def calibration_report(metadata, location, working_size=None):
    """Describe extracted calibration without creating a pipeline calibration file."""
    if working_size is not None and (
        not isinstance(working_size, int) or working_size <= 0
    ):
        raise ValueError("working_size must be a positive integer")
    offsets = {}
    geometry = {}
    for name, value in metadata.items():
        if "offset" in name and isinstance(value, str):
            if value:
                try:
                    offsets[name] = {"raw": value, **parse_offset_string(value)}
                except InsvFormatError as error:
                    offsets[name] = {"raw": value, "parse_error": str(error)}
        else:
            geometry[name] = value
    selected = next(
        (
            name
            for name in (
                "offset_v6",
                "original_offset_v6",
                "offset_v3",
                "original_offset_v3",
                "offset_v2",
                "original_offset_v2",
                "offset",
            )
            if name in offsets and "lenses" in offsets[name]
        ),
        None,
    )
    if selected is None:
        raise InsvFormatError("No supported V1/V2/V3/V6 lens calibration found")
    selected_offset = offsets[selected]
    report = {
        "schema": "ffba.insv_lens_metadata.v1",
        "compatible_with_existing_calibration_json": False,
        "required_projection_model": selected_offset["lenses"][0]["model"],
        "selected_offset_field": selected,
        "source": location,
        "metadata": geometry,
        "offsets": offsets,
        "media_original_equal": {
            name: metadata[name] == metadata[original]
            for name, original in (
                ("offset", "original_offset"),
                ("offset_v2", "original_offset_v2"),
                ("offset_v3", "original_offset_v3"),
                ("offset_v6", "original_offset_v6"),
            )
            if metadata.get(name) and metadata.get(original)
        },
        "validation": {
            "video_track_binding_verified": False,
            "calibration_to_decoded_pixels_verified": False,
            "rig_coordinate_conversion_verified": False,
            "projection_model_converted_to_opencv_fisheye": False,
        },
        "provenance": {
            "parser": "AdrianEddy/telemetry-parser",
            "revision": TELEMETRY_PARSER_REVISION,
            "trailer_layout": _SOURCE_BASE + "mod.rs#L17-L150",
            "directory_layout": _SOURCE_BASE + "record.rs#L58-L73",
            "protobuf_fields": _SOURCE_BASE + "extra_info.rs#L8-L121",
            "offset_models_and_fields": _SOURCE_BASE + "rig.rs#L140-L212",
            "lens_model_definitions": _SOURCE_BASE + "rig.rs#L476-L521",
            "extended_distortion_definition": "https://docs.rs/crate/video-types/0.1.1/source/src/geometry.rs#1616-1624",
            "official_offset_description": "https://insta360develop.github.io/Insta360-Developer_Docs/en/x/android/camera-api/",
        },
    }
    stream_type = metadata.get("stream_type")
    if stream_type in (3, 4) and selected_offset["lens_count"] == 2:
        report["stream_layout_candidate"] = {
            "stream_type": stream_type,
            "lens_to_video_stream": [1, 0] if stream_type == 4 else [0, 1],
            "verified": False,
            "source": _SOURCE_BASE + "rig.rs#L571-L597",
            "note": "Metadata interpretation only; does not independently confirm physical front/back identity",
        }
    if (
        selected_offset["lens_count"] == 2
        and "origin_metres_candidate" in selected_offset["lenses"][0]
    ):
        a, b = [lens["origin_metres_candidate"] for lens in selected_offset["lenses"]]
        report["baseline_metres_candidate"] = math.sqrt(
            sum((x - y) ** 2 for x, y in zip(a, b))
        )
    if working_size is not None:
        conditional = []
        for lens in selected_offset["lenses"]:
            if lens["model"] not in ("MEI_BROWN", "MEI_RADTAN_PRO"):
                continue
            local = lens["local_domain"]
            sx, sy = working_size / local["width"], working_size / local["height"]
            conditional.append(
                {
                    "lens_index": lens["lens_index"],
                    "width": working_size,
                    "height": working_size,
                    "model": lens["model"],
                    "camera_matrix": [
                        [lens["fx"] * sx, 0.0, local["cx"] * sx],
                        [0.0, lens["fy"] * sy, local["cy"] * sy],
                        [0.0, 0.0, 1.0],
                    ],
                    "xi": lens["xi"],
                    "distortion": lens["distortion"],
                }
            )
        report["conditional_scaled_intrinsics"] = {
            "verified": False,
            "assumption": "Direct origin-preserving resize of each calibration domain to a square; no crop, rotation, mirror or stabilization; pixel-origin convention and track binding unverified",
            "lenses": conditional,
        }
        crop = metadata.get("window_crop_info", {})
        needed = ("src_width", "src_height", "dst_width", "dst_height")
        if all(crop.get(name, 0) > 0 for name in needed):
            crop_x = (crop["src_width"] - crop["dst_width"]) / 2
            crop_y = (crop["src_height"] - crop["dst_height"]) / 2
            if crop_x < 0 or crop_y < 0:
                raise InsvFormatError("Window crop enlarges its stated source")
            cropped = []
            for lens in selected_offset["lenses"]:
                if lens["model"] not in ("MEI_BROWN", "MEI_RADTAN_PRO"):
                    continue
                local = lens["local_domain"]
                if (local["width"], local["height"]) != (
                    crop["src_width"],
                    crop["src_height"],
                ):
                    continue
                sx, sy = (
                    working_size / crop["dst_width"],
                    working_size / crop["dst_height"],
                )
                cropped.append(
                    {
                        "lens_index": lens["lens_index"],
                        "width": working_size,
                        "height": working_size,
                        "model": lens["model"],
                        "camera_matrix": [
                            [lens["fx"] * sx, 0.0, (local["cx"] - crop_x) * sx],
                            [0.0, lens["fy"] * sy, (local["cy"] - crop_y) * sy],
                            [0.0, 0.0, 1.0],
                        ],
                        "xi": lens["xi"],
                        "distortion": lens["distortion"],
                    }
                )
            report["conditional_crop_then_scale_intrinsics"] = {
                "verified": False,
                "assumption": "Centered window_crop in the local calibration domain, followed by origin-preserving resize; no rotation or mirror applied; vendor continuous-corner coordinates retained",
                "crop_offset_pixels": [crop_x, crop_y],
                "lenses": cropped,
            }
    return report


def extract_insv_calibration(
    path, output_dir=None, working_size=None, mapping_report=None
):
    """Extract lens metadata, optionally preserving the small diagnostic payload."""
    path = Path(path)
    payload, location = read_metadata_payload(path)
    location.update(
        path=str(path.resolve()),
        metadata_sha256=hashlib.sha256(payload).hexdigest(),
    )
    report = calibration_report(decode_lens_metadata(payload), location, working_size)
    if mapping_report is not None:
        mapping_path = Path(mapping_report)
        mapping_bytes = mapping_path.read_bytes()
        mapping = json.loads(mapping_bytes)
        # Refer to the external image experiment without inferring factory lens
        # identity, or applying its transform to all lenses automatically.
        report["external_stream_mapping"] = {
            "report_path": str(mapping_path.resolve()),
            "report_sha256": hashlib.sha256(mapping_bytes).hexdigest(),
            "insv_video_stream": mapping.get("insv_video_stream"),
            "dataset_lens": mapping.get("dataset_lens"),
            "image_rotation_degrees": mapping.get("image_rotation_degrees"),
            "scope": "external image-correspondence experiment; not a factory lens-index validation",
            "factory_lens_index_semantics_verified": False,
            "working_intrinsics_transform_applied": False,
        }
    if output_dir is not None:
        output = Path(output_dir)
        report_path = output / "insv_calibration.json"
        payload_path = output / "metadata_payload.bin"
        if path.resolve() in (report_path.resolve(), payload_path.resolve()):
            raise ValueError("Output would overwrite the source INSV")
        output.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        payload_path.write_bytes(payload)
    return report
