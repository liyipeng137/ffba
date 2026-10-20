"""Select source calibration with explicit stream and decoded-pixel contracts."""

import hashlib
import json
import math
import struct
from numbers import Real
from pathlib import Path

from PIL import Image

from .geometry import (
    MeiCalibration,
    MeiRadtanProCalibration,
    calibration_from_dict,
    transform_calibration,
)
from .insv import extract_insv_calibration
from .preparation import collect_pairs


def resolve_lens_mapping(report, paths, mapping_json="", layout=None, *, allow_rotation=False):
    """Bind camera folder ordinals to metadata lenses, without guessing direction.

    For a dual-stream file, camera1/camera2 mean original video ordinals 0/1.
    Canonical single-stream siblings instead mean _00_/_10_, as in the decoder.
    Neither convention establishes which lens points toward ground or sky.
    """
    stream_type = report["metadata"].get("stream_type")
    if mapping_json:
        mapping_path = Path(mapping_json).expanduser().resolve()
        payload = mapping_path.read_bytes()
        mapping = json.loads(payload)
        if mapping.get("source_insv") and Path(mapping["source_insv"]).expanduser().resolve() not in paths:
            raise ValueError("Explicit lens mapping belongs to a different INSV file")
        for name in ("camera1", "camera2"):
            if not allow_rotation and mapping["cameras"][name].get("rotation_degrees", 0) != 0:
                raise ValueError("Direct INSV decoding requires zero image rotation in mapping_json")
        return mapping, {
            "source": "explicit_mapping", "path": str(mapping_path),
            "sha256": hashlib.sha256(payload).hexdigest(), "stream_type": stream_type,
            "metadata_or_filename_order_overridden": True,
        }
    if layout is None:
        raise ValueError("Automatic lens binding requires the original INSV stream layout")
    if layout["kind"] == "paired_single_stream_files":
        if not layout["filename_binding_known"]:
            raise ValueError("Unknown paired INSV filenames need an explicit lens mapping_json")
        order, evidence = (0, 1), layout["evidence"]
        source = "paired_filename_layout"
    elif stream_type in (3, 4):
        order = (0, 1) if stream_type == 3 else (1, 0)
        evidence, source = f"INSV metadata stream_type={stream_type}", "insv_stream_type"
    else:
        raise ValueError("Unknown or missing INSV stream_type needs an explicit lens mapping_json")
    return {
        "pixel_convention": "continuous_corners",
        "cameras": {
            f"camera{index + 1}": {
                "lens_index": lens, "rotation_degrees": 0,
                "evidence": f"{evidence}; decoded camera ordinal {index}",
            } for index, lens in enumerate(order)
        },
    }, {"source": source, "stream_type": stream_type,
         "physical_front_back_identity_verified": False}


def _calibration_crop(local, window, binding):
    crop = binding.get("crop")
    if crop is None:
        if (window.get("src_width"), window.get("src_height")) != (local["width"], local["height"]):
            raise ValueError("Unknown calibration-to-image crop; provide an explicit mapping crop")
        cw, ch = window.get("dst_width"), window.get("dst_height")
        if (not isinstance(cw, Real) or not isinstance(ch, Real)
                or isinstance(cw, bool) or isinstance(ch, bool)
                or not math.isfinite(cw) or not math.isfinite(ch)):
            raise ValueError("Unknown calibration-to-image crop; incomplete window_crop_info")
        crop = [(local["width"] - cw) / 2, (local["height"] - ch) / 2, cw, ch]
    if (not isinstance(crop, (list, tuple)) or len(crop) != 4
            or any(not isinstance(value, Real) or isinstance(value, bool)
                   or not math.isfinite(value) for value in crop)):
        raise ValueError("Source crop must be four finite numbers [left, top, width, height]")
    x, y, cw, ch = crop
    if min(x, y) < 0 or min(cw, ch) <= 0 or x + cw > local["width"] or y + ch > local["height"]:
        raise ValueError("Source crop extends beyond the calibration domain")
    if cw != int(cw) or ch != int(ch):
        raise ValueError("Source crop dimensions must be integer pixel counts")
    return list(crop)


def calibrations_from_insv(report, image_sizes, mapping, fov=200.0, radius_scale=25 / 24):
    """Convert vendor K through declared crop/resize/rotation, never an unknown crop.

    Vendor window sizes define the supported centered-window convention. An
    explicit crop overrides it for known image preprocessing. No metric baseline
    or vendor rig rotation is injected into the reconstruction's arbitrary scale.
    """
    selected = report["offsets"][report["selected_offset_field"]]
    if selected.get("mirror_flag_byte") == 5:
        raise ValueError("INSV lens-0 horizontal mirror is not supported by this projection mapping")
    lenses = selected["lenses"]
    if len(lenses) != 2 or len(image_sizes) != 2:
        raise ValueError("Dual-fisheye conversion requires exactly two lenses")
    if mapping.get("pixel_convention") != "continuous_corners":
        raise ValueError("INSV mapping must state the vendor continuous-corner convention")
    bindings = mapping["cameras"]
    indices = [bindings[name]["lens_index"] for name in ("camera1", "camera2")]
    if sorted(indices) != [0, 1] or any(type(i) is not int for i in indices):
        raise ValueError("Each source camera must bind one distinct metadata lens")
    result, transforms = [], []
    window = report["metadata"].get("window_crop_info", {})
    for name, size in zip(("camera1", "camera2"), image_sizes, strict=True):
        binding = bindings[name]
        if any(binding.get(key) for key in ("mirror", "flip_horizontal", "flip_vertical")):
            raise ValueError("Mirrored source images are not supported by this projection mapping")
        lens = lenses[binding["lens_index"]]
        local = lens["local_domain"]
        width, height = size
        crop = _calibration_crop(local, window, binding)
        x, y, cw, ch = crop
        rotation = binding.get("rotation_degrees", 0)
        if lens["model"] == "MEI_BROWN":
            cls = MeiCalibration
            distortion = tuple(lens["distortion"][k] for k in ("k1", "k2", "k3", "p1", "p2"))
        elif lens["model"] == "MEI_RADTAN_PRO":
            cls = MeiRadtanProCalibration
            distortion = tuple(lens["distortion"][f"d{i}"] for i in range(13))
        else:
            raise ValueError(f"INSV model is not supported for exact projection: {lens['model']}")
        working_radius = min(width, height) / 2 * radius_scale
        native = cls(
            width=int(cw), height=int(ch), cx=local["cx"] - x - 0.5,
            cy=local["cy"] - y - 0.5,
            radius=working_radius / max(width / cw, height / ch), xi=lens["xi"],
            focal_pixels=lens["fx"], focal_y_pixels=lens["fy"],
            distortion=distortion, fov_degrees=fov,
        )
        result.append(transform_calibration(native, width, height, rotation))
        transforms.append({
            "camera": name, "lens_index": lens["lens_index"], "crop": crop,
            "rotation_degrees": rotation, "source_size": list(size),
            "binding_evidence": binding.get("evidence", "explicit mapping"),
        })
    return result, transforms


def _paired_image_sizes(pairs):
    """Reject changing pixel geometry before the pipeline loads GPU models."""
    sizes = [None, None]
    for _, *paths in pairs:
        for lens, path in enumerate(paths):
            with Image.open(path) as image:
                if _image_orientation(image, path) != 1:
                    raise ValueError(f"EXIF image rotation is unsupported; provide unrotated pixels: {path}")
                size = image.size
            if sizes[lens] is None:
                sizes[lens] = size
            elif sizes[lens] != size:
                raise ValueError(f"Source image dimensions change within camera{lens + 1}: {path}")
    return sizes


def _image_orientation(image, path):
    if image.format != "PNG" or "exif" in image.info:
        return image.getexif().get(274, 1)
    # PNG.getexif() loads every pixel when no EXIF precedes IDAT. Seek over
    # compressed pixel chunks instead, including EXIF stored after IDAT.
    orientation = Image.Image.getexif(image).get(274, 1)
    with Path(path).open("rb") as handle:
        handle.seek(8)  # PNG signature, already validated by Image.open.
        while header := handle.read(8):
            if len(header) != 8:
                raise ValueError(f"Truncated PNG chunk header: {path}")
            length, kind = struct.unpack(">I4s", header)
            if kind == b"eXIf":
                exif = Image.Exif()
                exif.load(b"Exif\x00\x00" + handle.read(length))
                return exif.get(274, orientation)
            if kind == b"IEND":
                return orientation
            handle.seek(length + 4, 1)  # Skip payload and CRC without decoding.
    raise ValueError(f"PNG has no end chunk: {path}")


def select_source_calibration(
    dataset, mode="auto", calibration_json="", insv_path="", mapping_json="",
    report_dir=None, fov=200.0, radius_scale=25 / 24,
):
    """Use explicit JSON/INSV calibration, or coarse calibration without metadata.

    Automatic INSV binding assumes camera1/camera2 contain original video
    ordinals 0/1 (or canonical _00_/_10_ single-stream files), complete unrotated
    frames, and only aspect-preserving resize.
    Other known preprocessing needs an explicit mapping. It is impossible to
    detect an arbitrary crop or rotation resized back to the same dimensions;
    callers must honor that input contract. Supplied but ambiguous metadata is
    rejected instead of silently switching to coarse calibration.

    The existing signature/modes remain available to scripts/prepare_dualfisheye.
    """
    if mode not in {"estimated", "insv", "auto"}:
        raise ValueError("calibration_source must be estimated, insv or auto")
    if calibration_json:
        data = json.loads(Path(calibration_json).expanduser().read_text())
        return [calibration_from_dict(data[name]) for name in ("camera1", "camera2")], {
            "requested": mode, "selected": "explicit_json",
            "path": str(Path(calibration_json).expanduser().resolve()),
        }
    if mode == "estimated":
        return None, {"requested": mode, "selected": "estimated"}
    if not insv_path:
        if mode == "insv" or mapping_json:
            raise ValueError("INSV calibration needs insv_path; mapping_json alone is insufficient")
        return None, {"requested": mode, "selected": "estimated",
                      "fallback_reason": "INSV path is absent"}
    requested_path = Path(insv_path).expanduser().absolute()
    path = requested_path.resolve()
    report = extract_insv_calibration(path, report_dir)
    layout = None
    if not mapping_json:
        # Image input only needs the calibration-bearing file: its companion
        # need not remain available once both image sequences were extracted.
        # Import locally because the video decoder uses this module's factory.
        from .video import _paired_filename, _probe_streams

        layout = {"kind": "single_file_dual_stream"}
        if len(_probe_streams(path)) == 1:
            layout = {
                "kind": "paired_single_stream_files",
                "filename_binding_known": bool(_paired_filename(requested_path)),
                "evidence": "canonical _00_/_10_ filename; camera1 is _00_, camera2 is _10_",
            }
    mapping, identity = resolve_lens_mapping(
        report, [path], mapping_json, layout, allow_rotation=True
    )
    image_sizes = _paired_image_sizes(collect_pairs(dataset))
    calibrations, transforms = calibrations_from_insv(report, image_sizes, mapping, fov, radius_scale)
    if not mapping_json:
        for size, transform in zip(image_sizes, transforms, strict=True):
            _, _, cw, ch = transform["crop"]
            if not math.isclose(size[0] / cw, size[1] / ch, rel_tol=1e-9):
                raise ValueError("Automatic INSV calibration only supports full-frame uniform resize; provide an explicit mapping for known crop/resize")
    if mapping_json:
        input_contract = "explicit lens/crop/rotation mapping"
    else:
        camera_order = (
            "camera1/camera2 are original _00_/_10_ single-stream frames"
            if layout["kind"] == "paired_single_stream_files" else
            "camera1/camera2 are original stream ordinals 0/1"
        )
        input_contract = f"{camera_order}; complete unrotated frames with uniform resize only"
    return calibrations, {
        "requested": mode, "selected": "insv", "source_insv": str(path),
        "metadata_field": report["selected_offset_field"],
        "metadata_sha256": report["source"]["metadata_sha256"],
        "mapping_path": str(Path(mapping_json).expanduser().resolve()) if mapping_json else None,
        "mapping": identity, "transforms": transforms,
        "stream_layout": layout,
        "input_contract": input_contract,
        "baseline_metres_candidate_not_applied": report.get("baseline_metres_candidate"),
        "projection_policy": "exact source model; final pinhole K and rig BAE unchanged",
    }
