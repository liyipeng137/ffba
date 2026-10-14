"""Select source calibration while keeping vendor coordinates and bindings explicit."""

import json
from pathlib import Path

import cv2

from .geometry import (
    MeiCalibration,
    MeiRadtanProCalibration,
    calibration_from_dict,
    transform_calibration,
)
from .insv import extract_insv_calibration
from .preparation import collect_pairs


def calibrations_from_insv(
    report, image_sizes, mapping, fov=200.0, radius_scale=25 / 24
):
    """Convert continuous-corner vendor K through an explicit crop/resize/rotation.

    Mapping is supplied independently of calibration fitting. No hardware
    baseline or rig rotation is injected into the scene's arbitrary scale.
    """
    selected = report["offsets"][report["selected_offset_field"]]
    if selected.get("mirror_flag_byte") == 5:
        raise ValueError(
            "INSV lens-0 horizontal mirror is not supported by this projection mapping"
        )
    lenses = selected["lenses"]
    if len(lenses) != 2 or len(image_sizes) != 2:
        raise ValueError("Dual-fisheye conversion requires exactly two lenses")
    if mapping.get("pixel_convention") != "continuous_corners":
        raise ValueError(
            "INSV mapping must state the vendor continuous-corner convention"
        )
    bindings = mapping["cameras"]
    indices = [bindings[name]["lens_index"] for name in ("camera1", "camera2")]
    if sorted(indices) != [0, 1] or any(type(i) is not int for i in indices):
        raise ValueError("Each source camera must bind one distinct metadata lens")
    result, transforms = [], []
    window = report["metadata"].get("window_crop_info", {})
    for name, size in zip(("camera1", "camera2"), image_sizes, strict=True):
        binding = bindings[name]
        lens = lenses[binding["lens_index"]]
        local = lens["local_domain"]
        width, height = size
        crop = binding.get("crop")
        if crop is None:
            if (window.get("src_width"), window.get("src_height")) == (
                local["width"],
                local["height"],
            ):
                cw, ch = window["dst_width"], window["dst_height"]
                crop = [(local["width"] - cw) / 2, (local["height"] - ch) / 2, cw, ch]
            else:
                crop = [0, 0, local["width"], local["height"]]
        if len(crop) != 4:
            raise ValueError("Source crop must be [left, top, width, height]")
        x, y, cw, ch = crop
        if (
            min(x, y) < 0
            or min(cw, ch) <= 0
            or x + cw > local["width"]
            or y + ch > local["height"]
        ):
            raise ValueError("Source crop extends beyond the calibration domain")
        if cw != int(cw) or ch != int(ch):
            raise ValueError("Source crop dimensions must be integer pixel counts")
        rotation = binding.get("rotation_degrees", 0)
        if lens["model"] == "MEI_BROWN":
            cls = MeiCalibration
            distortion = tuple(
                lens["distortion"][k] for k in ("k1", "k2", "k3", "p1", "p2")
            )
        elif lens["model"] == "MEI_RADTAN_PRO":
            cls = MeiRadtanProCalibration
            distortion = tuple(lens["distortion"][f"d{i}"] for i in range(13))
        else:
            raise ValueError(
                f"INSV model is not supported for exact projection: {lens['model']}"
            )
        working_radius = min(width, height) / 2 * radius_scale
        native = cls(
            width=int(cw),
            height=int(ch),
            cx=local["cx"] - x - 0.5,
            cy=local["cy"] - y - 0.5,
            radius=working_radius / max(width / cw, height / ch),
            xi=lens["xi"],
            focal_pixels=lens["fx"],
            focal_y_pixels=lens["fy"],
            distortion=distortion,
            fov_degrees=fov,
        )
        result.append(transform_calibration(native, width, height, rotation))
        transforms.append(
            {
                "camera": name,
                "lens_index": lens["lens_index"],
                "crop": crop,
                "rotation_degrees": rotation,
                "source_size": list(size),
                "binding_evidence": binding.get("evidence", "explicit mapping"),
            }
        )
    return result, transforms


def select_source_calibration(
    dataset,
    mode="auto",
    calibration_json="",
    insv_path="",
    mapping_json="",
    report_dir=None,
    fov=200.0,
    radius_scale=25 / 24,
):
    """Prefer supplied INSV only when its lens/pixel mapping is explicit.

    Auto uses available metadata only with an explicit mapping; otherwise it
    reports why the unchanged estimated projection was selected.
    """
    if mode not in {"estimated", "insv", "auto"}:
        raise ValueError("calibration_source must be estimated, insv or auto")
    if calibration_json:
        data = json.loads(Path(calibration_json).expanduser().read_text())
        return [calibration_from_dict(data[name]) for name in ("camera1", "camera2")], {
            "requested": mode,
            "selected": "explicit_json",
            "path": str(Path(calibration_json).expanduser().resolve()),
        }
    if mode == "estimated":
        return None, {"requested": mode, "selected": "estimated"}
    if not insv_path or not mapping_json:
        if mode == "insv":
            raise ValueError("INSV calibration needs insv_path and insv_mapping_json")
        return None, {
            "requested": mode,
            "selected": "estimated",
            "fallback_reason": "INSV path or explicit lens/pixel mapping is absent",
        }
    try:
        report = extract_insv_calibration(Path(insv_path).expanduser(), report_dir)
        mapping = json.loads(Path(mapping_json).expanduser().read_text())
        if (
            mapping.get("source_insv")
            and Path(mapping["source_insv"]).expanduser().resolve()
            != Path(insv_path).expanduser().resolve()
        ):
            raise ValueError("Lens mapping belongs to a different INSV file")
        pairs = collect_pairs(dataset)
        image_sizes = []
        for path in pairs[0][1:]:
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f"Unreadable source image: {path}")
            image_sizes.append((image.shape[1], image.shape[0]))
        calibrations, transforms = calibrations_from_insv(
            report, image_sizes, mapping, fov, radius_scale
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        if mode == "insv":
            raise
        return None, {
            "requested": mode,
            "selected": "estimated",
            "fallback_reason": str(error),
        }
    selection = {
        "requested": mode,
        "selected": "insv",
        "source_insv": str(Path(insv_path).expanduser().resolve()),
        "metadata_field": report["selected_offset_field"],
        "metadata_sha256": report["source"]["metadata_sha256"],
        "mapping_path": str(Path(mapping_json).expanduser().resolve()),
        "transforms": transforms,
        "baseline_metres_candidate_not_applied": report.get(
            "baseline_metres_candidate"
        ),
        "projection_policy": "exact source model; final pinhole K and rig BAE unchanged",
    }
    return calibrations, selection
