"""Prepare immutable source pairs, ten working views and source-consistent masks."""

import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np

from .geometry import (
    VIEW_NAMES,
    FisheyeCalibration,
    build_projection_maps,
    pinhole_intrinsics,
    view_rotations,
)
from .resolution import resolve_projection_resolution

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}


def collect_pairs(root, folders=("camera1", "camera2")):
    root = Path(root).resolve()
    inventories = []
    for folder in folders:
        directory = root / folder
        if not directory.is_dir():
            raise ValueError(f"Missing lens directory: {directory}")
        images = {}
        for path in sorted(directory.rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                identity = path.relative_to(directory).with_suffix("").as_posix()
                if identity in images:
                    raise ValueError(
                        f"Duplicate capture identity in {directory}: {identity}"
                    )
                images[identity] = path
        inventories.append(images)
    if set(inventories[0]) != set(inventories[1]):
        missing = sorted(set(inventories[0]) ^ set(inventories[1]))
        raise ValueError(f"Unpaired captures: {missing[:10]} ({len(missing)} total)")
    if not inventories[0]:
        raise ValueError("No synchronized images found")
    return [
        (name, inventories[0][name], inventories[1][name])
        for name in sorted(inventories[0])
    ]


def _write_image(path, image, params=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image, params or []):
        raise OSError(f"Cannot write image: {path}")


def _fingerprint_configuration(configuration):
    return hashlib.sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()


def resolve_source_calibrations(pairs, calibrations=None, *, source_fov=200.0, radius_scale=25 / 24):
    """Keep supplied native models, or estimate them from the first source pair."""
    if calibrations is not None:
        if len(calibrations) != 2:
            raise ValueError("Exactly two source lens calibrations are required")
        return list(calibrations)
    result = []
    for path in pairs[0][1:]:
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Cannot read source image: {path}")
        h, w = image.shape[:2]
        result.append(FisheyeCalibration(
            w, h, (w - 1) / 2, (h - 1) / 2,
            min(w, h) / 2 * radius_scale, source_fov,
        ))
    return result


def prepare_dataset(
    root,
    output,
    size=None,
    fov=110.0,
    source_fov=200.0,
    radius_scale=25 / 24,
    calibrations=None,
    subsample=1,
    num_captures=-1,
    *,
    source_max_side=0,
    pinhole_max_size=2048,
):
    """Prepare ten native-source projections at an automatic or manual size.

    ``size`` remains a low-level compatibility argument for experiment scripts;
    positive values specify an exact manual pinhole edge. The source budget
    affects sampling density only and never resizes source arrays or models.
    Person masks are applied later on these pinhole views. Configuration
    changes cannot reuse stale images or masks.
    """
    cv2.setNumThreads(4)
    if subsample <= 0 or num_captures == 0 or num_captures < -1:
        raise ValueError("subsample must be positive and num_captures positive or -1")
    output = Path(output).resolve()
    pairs = collect_pairs(root)[::subsample]
    if num_captures > 0:
        pairs = pairs[:num_captures]
    calibrations = resolve_source_calibrations(
        pairs, calibrations, source_fov=source_fov, radius_scale=radius_scale
    )
    resolution = resolve_projection_resolution(
        calibrations, fov_degrees=fov, source_max_side=source_max_side,
        pinhole_size=0 if size is None else size, pinhole_max_size=pinhole_max_size,
    )
    size = resolution["size"]
    config = {
        "root": str(Path(root).resolve()),
        "size": size,
        "fov": fov,
        "source_fov": source_fov,
        "radius_scale": radius_scale,
        "subsample": subsample,
        "num_captures": num_captures,
        "calibrations": [c.to_dict() for c in calibrations],
        "projection_resolution": resolution,
        "source_files": [
            [str(p), p.stat().st_size, p.stat().st_mtime_ns]
            for pair in pairs
            for p in pair[1:]
        ],
        "version": 2,
    }
    fingerprint = _fingerprint_configuration(config)
    manifest_path = output / "prepared_manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if previous["fingerprint"] != fingerprint:
            raise ValueError(
                "Preparation configuration differs; use another output directory"
            )
        if all(
            (output / record[key]).is_file()
            for record in previous["images"]
            for key in ("path", "mask_path")
        ):
            print(f"[DUALFISH] Reusing prepared dataset: {manifest_path}", flush=True)
            return previous
    output.mkdir(parents=True, exist_ok=True)
    configuration_path = output / "preparation_configuration.json"
    if configuration_path.exists():
        previous_config = json.loads(configuration_path.read_text())
        if previous_config["fingerprint"] != fingerprint:
            raise ValueError(
                "Partial preparation configuration differs; use another output directory"
            )
    configuration_path.write_text(
        json.dumps({"fingerprint": fingerprint, "configuration": config}, indent=2)
    )
    started = time.time()
    print(
        f"[DUALFISH] Projection: {size}x{size}, FOV={fov:g}deg, "
        f"mode={'manual' if resolution['manual'] else 'auto'}, "
        f"source_max_side={source_max_side or 'native'}, "
        f"pixel_scale={resolution['pixel_scale']:.6f}",
        flush=True,
    )
    projection_maps = [build_projection_maps(c, size, fov) for c in calibrations]
    K = pinhole_intrinsics(size, fov)
    records, capture_records = [], []
    for capture_index, (capture_name, *paths) in enumerate(pairs):
        capture_records.append(
            {
                "capture_index": capture_index,
                "source_identity": capture_name,
                "source_paths": [str(p) for p in paths],
            }
        )
        capture_cache = output / "capture_cache" / f"capture_{capture_index:06d}.json"
        if capture_cache.exists():
            cached_records = json.loads(capture_cache.read_text())
            if all(
                (output / record[key]).is_file()
                for record in cached_records
                for key in ("path", "mask_path")
            ):
                records.extend(cached_records)
                print(
                    f"[DUALFISH] Reused capture {capture_index + 1}/{len(pairs)}",
                    flush=True,
                )
                continue
        for lens_index, (path, calibration, maps) in enumerate(
            zip(paths, calibrations, projection_maps, strict=True)
        ):
            image = cv2.imread(str(path))
            if image is None or image.shape[:2] != (
                calibration.height,
                calibration.width,
            ):
                raise ValueError(f"Source image missing or dimensions changed: {path}")
            views = [
                cv2.remap(
                    image,
                    maps[name][0],
                    maps[name][1],
                    cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                )
                for name in VIEW_NAMES
            ]
            for name, view in zip(VIEW_NAMES, views, strict=True):
                _u, _v, projection_valid = maps[name]
                valid = projection_valid
                relative = (
                    f"camera{lens_index + 1}/{name}/capture_{capture_index:06d}.jpg"
                )
                mask_relative = f"masks/{relative}.png"
                _write_image(
                    output / "images" / relative, view, [cv2.IMWRITE_JPEG_QUALITY, 95]
                )
                _write_image(output / mask_relative, valid.astype(np.uint8) * 255)
                transform = np.eye(4)
                transform[:3, :3] = view_rotations()[name].T
                records.append(
                    {
                        "image_id": len(records) + 1,
                        "capture_index": capture_index,
                        "lens_index": lens_index,
                        "view_name": name,
                        "sensor_id": lens_index * 5 + VIEW_NAMES.index(name) + 1,
                        "source_path": str(path),
                        "image_name": relative,
                        "path": f"images/{relative}",
                        "mask_path": mask_relative,
                        "view_from_lens": transform.tolist(),
                        "valid_fraction": float(valid.mean()),
                        "projection_valid_fraction": float(projection_valid.mean()),
                    }
                )
            if capture_index in {0, len(pairs) // 2, len(pairs) - 1}:
                panels = []
                for name, view in zip(VIEW_NAMES, views, strict=True):
                    panel = view.copy()
                    panel[~maps[name][2]] = 0
                    panel = cv2.resize(panel, (320, 320))
                    cv2.putText(panel, name, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                    panels.append(panel)
                _write_image(
                    output / "previews" / f"capture_{capture_index:06d}_camera{lens_index + 1}.jpg",
                    np.concatenate(panels, axis=1),
                )
        capture_cache.parent.mkdir(parents=True, exist_ok=True)
        capture_cache.write_text(json.dumps(records[-10:], indent=2))
        print(
            f"[DUALFISH] Prepared capture {capture_index + 1}/{len(pairs)} ({time.time() - started:.1f}s)",
            flush=True,
        )
    manifest = {
        "schema_version": 1,
        "fingerprint": fingerprint,
        "configuration": config,
        "source_calibrations": [c.to_dict() for c in calibrations],
        "work_intrinsics": K.tolist(),
        "work_size": size,
        "work_fov_degrees": fov,
        "projection_resolution": resolution,
        "working_pixel_center_offset": 0.5,
        "captures": capture_records,
        "images": records,
        "person_masks_enabled": False,
        "preparation_seconds": time.time() - started,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return manifest
