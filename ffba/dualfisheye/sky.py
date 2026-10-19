"""DA3 semantic sky masks projected through the exact prepared source geometry.

Sky masks are semantic masks (white means sky). They are deliberately separate
from the white-is-valid feature and training masks.
"""

import hashlib
import json
import shutil
import time
import warnings
from pathlib import Path

import cv2
import numpy as np

from ffba.sky import DA3SkySegmenter, DEFAULT_SKY_MODEL

from .geometry import (
    VIEW_NAMES,
    build_projection_maps,
    calibration_from_dict,
    project_lens_rays,
    source_pixels_to_rays,
)

DEFAULT_DA3_SOURCE = ""


def _erp_rays(width, height):
    y, x = np.mgrid[:height, :width]
    longitude = ((x + 0.5) / width - 0.5) * (2 * np.pi)
    latitude = (0.5 - (y + 0.5) / height) * np.pi
    # Front lens coordinates follow OpenCV: X right, Y down, Z forward.
    return np.stack([
        np.cos(latitude) * np.sin(longitude),
        -np.sin(latitude),
        np.cos(latitude) * np.cos(longitude),
    ], axis=-1)


def _back_rotation(lens, back_from_front_rotation=None):
    if lens not in (0, 1):
        raise ValueError("Lens index must be 0 or 1")
    if lens == 0:
        return np.eye(3)
    rotation = np.diag([-1.0, 1.0, -1.0]) if back_from_front_rotation is None else np.asarray(back_from_front_rotation)
    if rotation.shape != (3, 3) or not np.isfinite(rotation).all() or not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-7) or not np.isclose(np.linalg.det(rotation), 1, atol=1e-7):
        raise ValueError("Back-from-front rotation must be a proper rotation matrix")
    return rotation


def build_erp_maps(calibrations, width=2048, back_from_front_rotation=None):
    """Map ERP pixels to the exact prepared source camera models."""
    if width < 16 or width % 2:
        raise ValueError("ERP width must be an even integer of at least 16")
    if len(calibrations) != 2:
        raise ValueError("Exactly two source calibrations are required")
    rays = _erp_rays(width, width // 2)
    maps = []
    for lens, calibration in enumerate(calibrations):
        local = rays @ _back_rotation(lens, back_from_front_rotation).T
        uv, valid = project_lens_rays(local, calibration)
        angle = np.arctan2(np.linalg.norm(local[..., :2], axis=-1), local[..., 2])
        maps.append((uv[..., 0].astype(np.float32), uv[..., 1].astype(np.float32), valid, angle))
    return maps


def stitch_erp(images, maps):
    """Use the source lens nearest its optical axis in the overlap."""
    first, second = maps
    use_first = first[2] & (~second[2] | (first[3] <= second[3]))
    use_second = second[2] & ~use_first
    result = np.zeros((*use_first.shape, 3), dtype=np.uint8)
    for image, mapping, selected in zip(images, maps, (use_first, use_second), strict=True):
        projected = cv2.remap(
            image, mapping[0], mapping[1], cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )
        result[selected] = projected[selected]
    return result


def build_source_erp_maps(calibration, lens, width=2048, row_chunk=256, back_from_front_rotation=None):
    """Backproject in row chunks to avoid 4096-square float64 intermediates."""
    if row_chunk < 1:
        raise ValueError("row_chunk must be positive")
    height = width // 2
    shape = calibration.height, calibration.width
    u_map = np.empty(shape, np.float32)
    v_map = np.empty(shape, np.float32)
    validity = np.empty(shape, bool)
    for start in range(0, calibration.height, row_chunk):
        end = min(start + row_chunk, calibration.height)
        y, x = np.mgrid[start:end, :calibration.width]
        pixels = np.stack([x, y], axis=-1)
        rays, valid = source_pixels_to_rays(pixels, calibration, return_valid=True)
        front = rays @ _back_rotation(lens, back_from_front_rotation)
        longitude = np.arctan2(front[..., 0], front[..., 2])
        latitude = np.arctan2(-front[..., 1], np.hypot(front[..., 0], front[..., 2]))
        u = np.mod((longitude / (2 * np.pi) + 0.5) * width - 0.5, width)
        v = np.clip((0.5 - latitude / np.pi) * height - 0.5, 0, height - 1)
        valid &= np.isfinite(u) & np.isfinite(v)
        u_map[start:end] = np.where(valid, u, -1)
        v_map[start:end] = np.where(valid, v, -1)
        validity[start:end] = valid
    return u_map, v_map, validity


def erp_mask_to_source(mask, mapping):
    u, v, valid = mapping
    sampled = cv2.remap(mask, u, v, cv2.INTER_NEAREST, borderMode=cv2.BORDER_WRAP)
    return np.where(valid & (sampled > 127), 255, 0).astype(np.uint8)


def source_mask_to_views(mask, maps):
    result = {}
    for name in VIEW_NAMES:
        u, v, valid = maps[name]
        sampled = cv2.remap(
            mask, u, v, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )
        result[name] = np.where(valid & (sampled > 127), 255, 0).astype(np.uint8)
    return result


def rotate_erp(image, source_to_destination, interpolation):
    """Rotate ERP pixel centers using the sky helper's X-right/Y-up convention."""
    rotation = np.asarray(source_to_destination)
    if (rotation.shape != (3, 3) or not np.isfinite(rotation).all()
            or not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-7)
            or not np.isclose(np.linalg.det(rotation), 1, atol=1e-7)):
        raise ValueError("ERP rotation must be a proper rotation matrix")
    height, width = image.shape[:2]
    destination_rays = _erp_rays(width, height)
    destination_rays[..., 1] *= -1
    source_rays = destination_rays @ rotation
    longitude = np.arctan2(source_rays[..., 0], source_rays[..., 2])
    latitude = np.arctan2(source_rays[..., 1], np.hypot(source_rays[..., 0], source_rays[..., 2]))
    # _erp_rays samples x+0.5/y+0.5; OpenCV remap uses integer pixel centers.
    u = np.mod((longitude / (2 * np.pi) + 0.5) * width - 0.5, width)
    v = np.clip((0.5 - latitude / np.pi) * height - 0.5, 0, height - 1)
    return cv2.remap(image, u.astype(np.float32), v.astype(np.float32), interpolation, borderMode=cv2.BORDER_WRAP)


def _largest_sky_component(mask):
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        (mask > 127).astype(np.uint8), connectivity=8)
    if count == 1:
        return None, None
    label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == label, tuple(float(value) for value in centroids[label])


def _sky_component_direction(component):
    rays = _erp_rays(component.shape[1], component.shape[0])
    rays[..., 1] *= -1  # Uprighting rotations use X-right/Y-up coordinates.
    direction = rays[component].mean(axis=0)
    norm = np.linalg.norm(direction)
    return direction / norm if np.isfinite(norm) and norm > 1e-8 else None


def _rotation_between_vectors(source, destination):
    source = np.asarray(source, dtype=float) / np.linalg.norm(source)
    destination = np.asarray(destination, dtype=float) / np.linalg.norm(destination)
    cross = np.cross(source, destination)
    sine = np.linalg.norm(cross)
    cosine = float(np.clip(source @ destination, -1, 1))
    if sine < 1e-8:
        if cosine > 0:
            return np.eye(3)
        basis = np.array([1., 0., 0.]) if abs(source[0]) <= 0.9 else np.array([0., 1., 0.])
        axis = np.cross(source, basis)
        axis /= np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    axis = cross / sine
    x, y, z = axis
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + skew * sine + (skew @ skew) * (1 - cosine)


def _validate_mask(mask, shape):
    if mask is None or mask.shape != tuple(shape) or mask.dtype != np.uint8 or not np.isin(mask, [0, 255]).all():
        raise ValueError("DA3 returned invalid sky-mask dimensions, dtype or values")


def detect_upright_sky(segmenter, image):
    """Detect ERP sky, optionally rotate its main component up and detect again."""
    rough = segmenter(image)
    _validate_mask(rough, image.shape[:2])
    component, centroid = _largest_sky_component(rough)
    already_upright = (
        component is not None
        and np.array_equal(component, rough.astype(bool))
        and centroid[1] < rough.shape[0] / 2
    )
    if component is None or already_upright:
        return rough, {"upright_second_pass": False, "rough_sky_fraction": float((rough > 127).mean())}
    direction = _sky_component_direction(component)
    if direction is None:
        return rough, {"upright_second_pass": False, "rough_sky_fraction": float((rough > 127).mean()),
                       "upright_skipped_reason": "sky component has no stable spherical direction"}
    rotation = _rotation_between_vectors(direction, np.array([0.0, 1.0, 0.0]))
    upright = rotate_erp(image, rotation, cv2.INTER_LINEAR)
    refined = segmenter(upright)
    _validate_mask(refined, image.shape[:2])
    final = rotate_erp(refined, rotation.T, cv2.INTER_NEAREST)
    return final, {"upright_second_pass": True, "rough_sky_fraction": float((rough > 127).mean())}


def validate_sky_options(eq_width, process_res, threshold, max_captures):
    if eq_width < 16 or eq_width % 2:
        raise ValueError("ERP width must be an even integer of at least 16")
    if process_res <= 0:
        raise ValueError("Sky processing resolution must be positive")
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Sky threshold must be between 0 and 1")
    if max_captures < 0:
        raise ValueError("max_captures must be nonnegative (0 means all)")


def _write_mask(path, mask):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), mask):
        raise ValueError(f"Cannot write sky mask: {path}")


def _write_json(path, content):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(content, indent=2))
    temporary.replace(path)


def _validate_prepared_binding(prepared, manifest, conversion):
    """Reject unrelated prepared frames even when capture/view ordinals agree.

    New conversions carry their preparation fingerprint. Older conversions can
    use their original export manifest, or media hashes when that export has
    been removed to keep the converted dataset portable.
    """
    fingerprint = conversion.get("prepared_fingerprint")
    if fingerprint is not None and fingerprint != manifest["fingerprint"]:
        raise ValueError("Converted dataset belongs to a different prepared dataset")
    source = conversion.get("source")
    source_manifest_path = Path(source) / "manifest.json" if source else None
    if source_manifest_path is not None and source_manifest_path.is_file():
        original = json.loads(source_manifest_path.read_text())
        if original["identity_sha256"] != conversion["source_identity_sha256"]:
            raise ValueError("Conversion source export identity has changed")
        if original["prepared_fingerprint"] != manifest["fingerprint"]:
            raise ValueError("Converted source export belongs to a different prepared dataset")
        return
    if fingerprint is not None:
        return
    # Before prepared_fingerprint was exported, per-image byte hashes and K
    # provide the portable link to the prepared pixels used for projection.
    prepared_records = {
        (r["capture_index"], r["lens_index"], r["view_name"]): r
        for r in manifest["images"]
    }
    for record in conversion["images"]:
        source_record = prepared_records[record["capture_index"], record["lens_index"], record["view_name"]]
        if ((record["width"], record["height"]) != (manifest["work_size"],) * 2
                or not np.allclose(record["intrinsics"], manifest["work_intrinsics"], rtol=0, atol=1e-10)):
            raise ValueError("Converted view dimensions/intrinsics disagree with prepared projection")
        digest = hashlib.sha256()
        with (prepared / source_record["path"]).open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != record["image_path_sha256"]:
            raise ValueError("Converted view pixels disagree with prepared dataset")


def _fitted_lens_rotation(sfm, conversion):
    """Read the synchronized physical center cameras from the final rigid model."""
    import pycolmap

    reconstruction = pycolmap.Reconstruction(str(sfm / conversion["model_path"]))
    centers = {}
    for record in conversion["images"]:
        if record["view_name"] == "center":
            if record["image_id"] not in reconstruction.images:
                raise ValueError("Converted image identity disagrees with final rig model")
            image = reconstruction.images[record["image_id"]]
            if image.name != record["image_name"]:
                raise ValueError("Converted image identity disagrees with final rig model")
            centers[record["capture_index"], record["lens_index"]] = image.cam_from_world().rotation.matrix()
    rotations = []
    for capture in sorted({key[0] for key in centers}):
        rotations.append(centers[capture, 1] @ centers[capture, 0].T)
    if not rotations:
        raise ValueError("No synchronized center camera poses found")
    if np.max(np.abs(np.asarray(rotations) - rotations[0])) > 1e-7:
        raise ValueError("Converted model does not have a global shared physical-lens rotation")
    return _back_rotation(1, rotations[0])


def _relative_mask_path(image_name):
    relative = Path(image_name)
    if relative.is_absolute() or ".." in relative.parts or not relative.name:
        raise ValueError(f"Unsafe prepared image name: {image_name}")
    return relative.with_suffix(".png")


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _artifact(path, output, shape):
    return {"path": path.relative_to(output).as_posix(), "sha256": _sha256(path), "shape": list(shape)}


def _cached_capture(cache, output, expected, fingerprint):
    if not cache.is_file():
        return None
    try:
        stats = json.loads(cache.read_text())
        artifacts = {record["path"]: record for record in stats["artifacts"]}
        if stats["fingerprint"] != fingerprint or len(artifacts) != len(expected):
            return None
        for path, shape in expected:
            record = artifacts.get(path.relative_to(output).as_posix())
            if (record is None or record["shape"] != list(shape) or not path.is_file()
                    or record["sha256"] != _sha256(path)):
                return None
        return stats
    except (KeyError, TypeError, ValueError, OSError):
        return None


def _preview(records, prepared, sky_root, output):
    rows = []
    for index in np.linspace(0, len(records) - 1, min(10, len(records)), dtype=int):
        record = records[index]
        image = cv2.imread(str(prepared / record["path"]))
        path = sky_root / _relative_mask_path(record["image_name"])
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None or image.shape[:2] != mask.shape:
            raise ValueError(f"Missing prepared image/sky mask for preview: {record['image_name']}")
        overlay = image.copy()
        selected = mask > 127
        overlay[selected] = (image[selected] * 0.5 + np.array([255, 100, 0]) * 0.5).astype(np.uint8)
        row = np.concatenate([cv2.resize(image, (320, 320)), cv2.resize(overlay, (320, 320))], axis=1)
        cv2.putText(row, f"capture {record['capture_index']} / cam {record['lens_index'] + 1} / {record['view_name']}",
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        rows.append(row)
    path = output / "sky_preview.jpg"
    if not cv2.imwrite(str(path), np.concatenate(rows, axis=0)):
        raise ValueError(f"Cannot write preview: {path}")
    return str(path)


def generate_prepared_sky_masks(
    prepared_dir, output_dir, back_from_front_rotation, *, model_dir=DEFAULT_SKY_MODEL,
    da3_source_dir="", device="cuda", eq_width=2048, process_res=960, threshold=0.5,
    capture_indices=None,
):
    """Create semantic sky masks without requiring a downstream conversion.

    Mask paths preserve the complete prepared image hierarchy. Each synchronized
    pair is inferred once as an ERP (with at most one upright second pass), then
    projected back through the exact source models to all ten formal views.
    """
    validate_sky_options(eq_width, process_res, threshold, 0)
    rotation = _back_rotation(1, back_from_front_rotation)
    prepared, output = Path(prepared_dir).resolve(), Path(output_dir).resolve()
    prepared_bytes = (prepared / "prepared_manifest.json").read_bytes()
    manifest = json.loads(prepared_bytes)
    calibrations = [calibration_from_dict(value) for value in manifest["source_calibrations"]]
    if len(calibrations) != 2:
        raise ValueError("Prepared dataset must contain two physical lenses")
    by_capture = {int(record["capture_index"]): record for record in manifest["captures"]}
    selected = sorted(by_capture) if capture_indices is None else sorted(set(map(int, capture_indices)))
    if not selected or not set(selected) <= set(by_capture):
        raise ValueError("Sky capture_indices must select existing prepared captures")
    records = [record for record in manifest["images"] if record["capture_index"] in selected]
    keys = {(record["capture_index"], record["lens_index"], record["view_name"]) for record in records}
    expected_keys = {(capture, lens, view) for capture in selected for lens in (0, 1) for view in VIEW_NAMES}
    if keys != expected_keys or len(keys) != len(records):
        raise ValueError("Sky export requires exactly ten distinct prepared views per selected capture")
    relative_paths = [_relative_mask_path(record["image_name"]) for record in records]
    if len(set(relative_paths)) != len(relative_paths):
        raise ValueError("Prepared image names collide after changing the sky-mask suffix")
    segmenter = DA3SkySegmenter(model_dir, source_dir=da3_source_dir, device=device,
                               process_res=process_res, threshold=threshold)
    config = {
        "protocol": "prepared_erp_sky_v2", "adapter_sha256": _sha256(Path(__file__)),
        "prepared_manifest_sha256": hashlib.sha256(prepared_bytes).hexdigest(),
        "prepared_fingerprint": manifest["fingerprint"], "segmenter": segmenter.configuration,
        "model_identity": segmenter.model_identity(), "eq_width": eq_width,
        "back_from_front_rotation": rotation.tolist(),
    }
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    identity_path = output / "sky_configuration.json"
    sky_root = output / "skymasks"
    if identity_path.exists():
        if json.loads(identity_path.read_text())["fingerprint"] != fingerprint:
            raise ValueError("Sky configuration changed; use a new output_dir")
    elif any(output.iterdir()):
        raise ValueError("Existing sky output lacks sky_configuration.json; use a new output_dir")
    _write_json(identity_path, {"fingerprint": fingerprint, "configuration": config})
    sky_root.mkdir(parents=True, exist_ok=True)
    print(f"[SKY] {len(selected)} paired captures, {len(records)} views; native prepared geometry", flush=True)
    started = time.monotonic()
    source_shapes = [(calibration.height, calibration.width) for calibration in calibrations]
    view_shape = (manifest["work_size"],) * 2
    source_stats = {str(path): (size, modified) for path, size, modified
                    in manifest.get("configuration", {}).get("source_files", [])}
    erp_maps = source_maps = view_maps = None
    capture_stats, cache_hits = [], 0
    try:
        for index, capture_id in enumerate(selected):
            capture = by_capture[capture_id]
            # Preparation owns immutable source pixels. Check cheap file stats
            # even on a cache hit, without decoding native-resolution images.
            for source in capture["source_paths"]:
                path = Path(source)
                if str(path) in source_stats and (not path.is_file() or
                        (path.stat().st_size, path.stat().st_mtime_ns) != source_stats[str(path)]):
                    raise ValueError(f"Source image changed since preparation: {path}")
            capture_records = [record for record in records if record["capture_index"] == capture_id]
            source_paths = [output / "source_skymasks" / f"camera{lens + 1}" / f"capture_{capture_id:06d}.png"
                            for lens in (0, 1)]
            targets = [sky_root / _relative_mask_path(record["image_name"]) for record in capture_records]
            cache = output / f"capture_{capture_id:06d}.json"
            expected = list(zip(source_paths, source_shapes, strict=True)) + [(path, view_shape) for path in targets]
            stats = _cached_capture(cache, output, expected, fingerprint)
            if stats is not None:
                cache_hits += 1
                capture_stats.append(stats)
                print(f"[SKY] {index + 1}/{len(selected)} capture {capture_id}: cached", flush=True)
                continue
            if erp_maps is None:
                erp_maps = build_erp_maps(calibrations, eq_width, rotation)
                source_maps = [build_source_erp_maps(calibration, lens, eq_width, back_from_front_rotation=rotation)
                               for lens, calibration in enumerate(calibrations)]
                view_maps = [build_projection_maps(calibration, manifest["work_size"], manifest["work_fov_degrees"])
                             for calibration in calibrations]
            images = []
            for source, shape in zip(capture["source_paths"], source_shapes, strict=True):
                path = Path(source)
                image = cv2.imread(str(path))
                if image is None or image.shape[:2] != shape:
                    raise ValueError(f"Source image missing or has changed dimensions: {path}")
                images.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            erp = stitch_erp(images, erp_maps)
            mask, detection_stats = detect_upright_sky(segmenter, erp)
            stats = {"fingerprint": fingerprint, "capture_index": capture_id, **detection_stats,
                     "final_erp_sky_fraction": float((mask > 127).mean()), "source_sky_fractions": [], "views": []}
            for lens in (0, 1):
                source_mask = erp_mask_to_source(mask, source_maps[lens])
                _write_mask(source_paths[lens], source_mask)
                stats["source_sky_fractions"].append(float((source_mask > 127).mean()))
                views = source_mask_to_views(source_mask, view_maps[lens])
                for record in capture_records:
                    if record["lens_index"] == lens:
                        sky = views[record["view_name"]]
                        _validate_mask(sky, view_shape)
                        if np.any((sky > 127) & ~view_maps[lens][record["view_name"]][2]):
                            raise ValueError("Sky mask escaped prepared projection support")
                        relative = _relative_mask_path(record["image_name"])
                        _write_mask(sky_root / relative, sky)
                        stats["views"].append({"image_name": record["image_name"], "mask_path": relative.as_posix(),
                                               "sky_fraction": float((sky > 127).mean())})
            stats["artifacts"] = [_artifact(path, output, shape) for path, shape in expected]
            _write_json(cache, stats)
            capture_stats.append(stats)
            print(f"[SKY] {index + 1}/{len(selected)} capture {capture_id}: ERP sky {stats['final_erp_sky_fraction']:.1%}", flush=True)
    finally:
        segmenter.close()
    fractions = [view["sky_fraction"] for capture in capture_stats for view in capture["views"]]
    report = {
        "status": "complete" if len(selected) == len(by_capture) else "sample_complete",
        "fingerprint": fingerprint, "configuration": config, "capture_indices": selected,
        "num_selected_captures": len(selected), "num_total_captures": len(by_capture),
        "num_source_masks": 2 * len(selected), "num_view_masks_validated": len(records),
        "num_cached_captures": cache_hits, "num_inferred_captures": len(selected) - cache_hits,
        "mask_convention": "255 sky; 0 non-sky or outside projection support",
        "source_masks": str(output / "source_skymasks"), "view_masks": str(sky_root),
        "feature_and_training_masks": "Unchanged; semantic sky masks remain separate",
        "assumptions": ["Temporary ERP uses the supplied shared physical-lens rotation and ignores lens baseline",
                        "Both source projections use the exact prepared camera models; no pose or gravity changes"],
        "upright_second_pass_count": sum(capture["upright_second_pass"] for capture in capture_stats),
        "view_sky_fraction": {"min": float(np.min(fractions)), "median": float(np.median(fractions)),
                              "mean": float(np.mean(fractions)), "max": float(np.max(fractions))},
        "preview": _preview(records, prepared, sky_root, output),
        "elapsed_seconds": time.monotonic() - started, "captures": capture_stats,
    }
    _write_json(output / "sky_report.json", report)
    return report


def generate_sky_masks(
    prepared_dir, sfm_dir, output_dir, *, helper_path=None, da3_source_dir=DEFAULT_DA3_SOURCE,
    model_dir=DEFAULT_SKY_MODEL, eq_width=2048, process_res=960, threshold=0.5, max_captures=0,
    device="cuda",
):
    """Compatibility export for a converted MoGe/FastGS dataset.

    ``helper_path`` is deprecated and ignored; DA3 is loaded by FFBA's backend.
    """
    validate_sky_options(eq_width, process_res, threshold, max_captures)
    if helper_path is not None:
        warnings.warn("helper_path is deprecated and ignored; FFBA owns its DA3 sky backend", DeprecationWarning, stacklevel=2)
    prepared, sfm, output = (Path(path).resolve() for path in (prepared_dir, sfm_dir, output_dir))
    manifest = json.loads((prepared / "prepared_manifest.json").read_text())
    conversion_bytes = (sfm / "conversion_manifest.json").read_bytes()
    conversion = json.loads(conversion_bytes)
    prepared_keys = {(record["capture_index"], record["lens_index"], record["view_name"]): record for record in manifest["images"]}
    converted_keys = {(record["capture_index"], record["lens_index"], record["view_name"]) for record in conversion["images"]}
    if not converted_keys <= set(prepared_keys) or len(converted_keys) != len(conversion["images"]):
        raise ValueError("Converted image identities do not match prepared views")
    _validate_prepared_binding(prepared, manifest, conversion)
    rotation = _fitted_lens_rotation(sfm, conversion)
    captures = sorted({record["capture_index"] for record in conversion["images"]})
    if max_captures and len(captures) > max_captures:
        captures = [captures[index] for index in np.linspace(0, len(captures) - 1, max_captures, dtype=int)]
    records = [record for record in conversion["images"] if record["capture_index"] in captures]
    if len(records) != 10 * len(captures):
        raise ValueError("Sky export requires all ten converted views per selected capture")
    flat_names = [Path(record["image_name"]).stem + ".png" for record in records]
    if len(set(flat_names)) != len(flat_names):
        raise ValueError("Converted image names collide in flat sky-mask output")
    identity_path = output / "sky_conversion_configuration.json"
    sky_root = sfm / "skymasks"
    if not identity_path.is_file() and sky_root.exists() and any(sky_root.iterdir()):
        raise ValueError("Existing sfm/skymasks lacks matching sky conversion provenance; use a new output")
    report = generate_prepared_sky_masks(
        prepared, output, rotation, model_dir=model_dir, da3_source_dir=da3_source_dir, device=device,
        eq_width=eq_width, process_res=process_res, threshold=threshold, capture_indices=captures)
    config = {"native_fingerprint": report["fingerprint"],
              "conversion_manifest_sha256": hashlib.sha256(conversion_bytes).hexdigest()}
    if identity_path.exists() and json.loads(identity_path.read_text()) != config:
        raise ValueError("Sky conversion configuration changed; use a new output_dir")
    _write_json(identity_path, config)
    sky_root.mkdir(parents=True, exist_ok=True)
    native_root = Path(report["view_masks"])
    for record, name in zip(records, flat_names, strict=True):
        prepared_record = prepared_keys[record["capture_index"], record["lens_index"], record["view_name"]]
        source = native_root / _relative_mask_path(prepared_record["image_name"])
        target = sky_root / name
        if target.exists() and _sha256(target) != _sha256(source):
            raise ValueError(f"Existing converted sky mask differs: {target}")
        if not target.exists():
            shutil.copyfile(source, target)
    report = {**report, "native_view_masks": report["view_masks"], "view_masks": str(sky_root),
              "downstream_behavior": "MoGe autodiscovers semantic skymasks; feature/training-valid masks remain separate"}
    _write_json(output / "sky_report.json", report)
    return report
