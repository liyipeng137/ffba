"""Reuse CloudInstaProcess DA3 sky detection with the prepared source geometry.

Sky masks are semantic masks (white means sky). They are deliberately separate
from the white-is-valid feature and training masks.
"""

import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from .geometry import (
    VIEW_NAMES,
    build_projection_maps,
    calibration_from_dict,
    project_lens_rays,
    source_pixels_to_rays,
)

DEFAULT_HELPER = Path(
    "/kiri/CloudInstaProcess/training/thirdparty/pano-capturer-remover/"
    "remove_capturer_dual_fisheye.py"
)
DEFAULT_DA3_SOURCE = DEFAULT_HELPER.parent.parent / "Depth-Anything-3" / "src"
DEFAULT_SKY_MODEL = Path("/data/models/depth-anything/DA3NESTED-GIANT-LARGE-1.1")


def load_cloud_sky_helper(path=DEFAULT_HELPER):
    """Import the existing helpers without running their portrait pipeline."""
    path = Path(path).resolve()
    if not path.is_file():
        raise ValueError(f"CloudInstaProcess sky helper is missing: {path}")
    name = "_ffba_cloud_dualfisheye_sky"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses resolve the defining module here.
    spec.loader.exec_module(module)
    for function in (
        "_load_sky_model", "_detect_sky_mask", "_largest_sky_component",
        "_sky_component_direction", "_rotation_between_vectors",
    ):
        if not callable(getattr(module, function, None)):
            raise TypeError(f"CloudInstaProcess helper lacks {function}: {path}")
    return module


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


def detect_upright_sky(helper, model, image, process_res=960, threshold=0.5):
    """Follow the existing CloudInstaProcess optional second upright pass."""
    rough = helper._detect_sky_mask(model, image, process_res, threshold)
    component, centroid = helper._largest_sky_component(rough)
    already_upright = (
        component is not None
        and np.array_equal(component, rough.astype(bool))
        and centroid[1] < rough.shape[0] / 2
    )
    if component is None or already_upright:
        return rough, {"upright_second_pass": False, "rough_sky_fraction": float((rough > 127).mean())}
    direction = helper._sky_component_direction(component)
    rotation = helper._rotation_between_vectors(direction, np.array([0.0, 1.0, 0.0]))
    upright = rotate_erp(image, rotation, cv2.INTER_LINEAR)
    refined = helper._detect_sky_mask(model, upright, process_res, threshold)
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
            image = reconstruction.images[record["image_id"]]
            centers[record["capture_index"], record["lens_index"]] = image.cam_from_world().rotation.matrix()
    rotations = []
    for capture in sorted({key[0] for key in centers}):
        rotations.append(centers[capture, 1] @ centers[capture, 0].T)
    if not rotations:
        raise ValueError("No synchronized center camera poses found")
    if np.max(np.abs(np.asarray(rotations) - rotations[0])) > 1e-7:
        raise ValueError("Converted model does not have a global shared physical-lens rotation")
    return _back_rotation(1, rotations[0])


def _preview(records, sfm, sky_root, output):
    if not records:
        return None
    capture_ids = sorted({r["capture_index"] for r in records})
    rows = []
    selected_captures = np.linspace(0, len(capture_ids) - 1, min(10, len(capture_ids)), dtype=int)
    for row_index, capture_offset in enumerate(selected_captures):
        capture = capture_ids[capture_offset]
        lens = row_index % 2
        view = VIEW_NAMES[row_index % len(VIEW_NAMES)]
        record = next(r for r in records if (r["capture_index"], r["lens_index"], r["view_name"]) == (capture, lens, view))
        image = cv2.imread(str(sfm / record["image_path"]))
        mask = cv2.imread(str(sky_root / (Path(record["image_name"]).stem + ".png")), 0)
        overlay = image.copy()
        sky = mask > 127
        overlay[sky] = (image[sky] * 0.5 + np.array([255, 100, 0]) * 0.5).astype(np.uint8)
        row = np.concatenate([cv2.resize(image, (384, 384)), cv2.resize(overlay, (384, 384))], axis=1)
        cv2.putText(row, f"capture {capture} / cam {lens + 1} / {view}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
        rows.append(row)
    path = output / "sky_preview.jpg"
    if not cv2.imwrite(str(path), np.concatenate(rows, axis=0)):
        raise ValueError(f"Cannot write preview: {path}")
    return str(path)


def generate_sky_masks(
    prepared_dir, sfm_dir, output_dir, *, helper_path=DEFAULT_HELPER,
    da3_source_dir=DEFAULT_DA3_SOURCE, model_dir=DEFAULT_SKY_MODEL,
    eq_width=2048, process_res=960, threshold=0.5, max_captures=0,
):
    """Create native source masks and flat semantic masks consumed by MoGe.

    The fitted shared relative lens rotation is used for temporary ERP stitching.
    Projection within either physical lens uses its exact prepared calibration.
    Existing feature/training masks and COLMAP geometry are never edited.
    """
    validate_sky_options(eq_width, process_res, threshold, max_captures)
    prepared, sfm, output = (Path(p).resolve() for p in (prepared_dir, sfm_dir, output_dir))
    prepared_bytes = (prepared / "prepared_manifest.json").read_bytes()
    manifest = json.loads(prepared_bytes)
    conversion = json.loads((sfm / "conversion_manifest.json").read_text())
    calibrations = [calibration_from_dict(c) for c in manifest["source_calibrations"]]
    if len(calibrations) != 2:
        raise ValueError("Prepared dataset must contain two physical lenses")
    prepared_keys = {(r["capture_index"], r["lens_index"], r["view_name"]) for r in manifest["images"]}
    converted_keys = {(r["capture_index"], r["lens_index"], r["view_name"]) for r in conversion["images"]}
    if not converted_keys <= prepared_keys or len(converted_keys) != len(conversion["images"]):
        raise ValueError("Converted image identities do not match prepared views")
    _validate_prepared_binding(prepared, manifest, conversion)
    back_rotation = _fitted_lens_rotation(sfm, conversion)
    helper_path, model_dir = Path(helper_path).resolve(), Path(model_dir).resolve()
    helper = load_cloud_sky_helper(helper_path)
    weights = model_dir / "model.safetensors"
    weights_stat = weights.stat()
    config = {
        "adapter_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "prepared_manifest_sha256": hashlib.sha256(prepared_bytes).hexdigest(),
        "conversion_source_identity_sha256": conversion["source_identity_sha256"],
        "helper_path": str(helper_path),
        "helper_sha256": hashlib.sha256(helper_path.read_bytes()).hexdigest(),
        "da3_source_dir": str(Path(da3_source_dir).resolve()),
        "model_dir": str(model_dir),
        "model_config_sha256": hashlib.sha256((model_dir / "config.json").read_bytes()).hexdigest(),
        "weights_size": weights_stat.st_size, "weights_mtime_ns": weights_stat.st_mtime_ns,
        "eq_width": eq_width, "process_res": process_res, "threshold": threshold,
        "fitted_back_from_front_rotation": back_rotation.tolist(),
    }
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    identity_path = output / "sky_configuration.json"
    if identity_path.exists():
        if json.loads(identity_path.read_text())["fingerprint"] != fingerprint:
            raise ValueError("Sky configuration changed; use a new output_dir and empty sfm/skymasks")
    elif (sfm / "skymasks").exists():
        raise ValueError("Existing sfm/skymasks lacks matching sky_configuration.json; use a new output")
    _write_json(identity_path, {"fingerprint": fingerprint, "configuration": config})
    captures = sorted(manifest["captures"], key=lambda c: c["capture_index"])
    if max_captures and len(captures) > max_captures:
        selected = np.linspace(0, len(captures) - 1, max_captures, dtype=int)
        captures = [captures[index] for index in selected]
    selected_ids = {c["capture_index"] for c in captures}
    records = [r for r in conversion["images"] if r["capture_index"] in selected_ids]
    if len(records) != 10 * len(captures):
        raise ValueError("Sky export requires all ten converted views per selected capture")
    print(f"[SKY] {len(captures)} paired captures, {len(records)} views; exact prepared source models", flush=True)
    started = time.monotonic()
    erp_maps = build_erp_maps(calibrations, eq_width, back_rotation)
    source_maps = [build_source_erp_maps(c, lens, eq_width, back_from_front_rotation=back_rotation) for lens, c in enumerate(calibrations)]
    view_maps = [build_projection_maps(c, manifest["work_size"], manifest["work_fov_degrees"]) for c in calibrations]
    sky_root = sfm / "skymasks"
    sky_root.mkdir(parents=True, exist_ok=True)
    model = None
    capture_stats = []
    for index, capture in enumerate(captures):
        capture_id = capture["capture_index"]
        cache = output / f"capture_{capture_id:06d}.json"
        capture_records = [r for r in records if r["capture_index"] == capture_id]
        paths = [output / "source_skymasks" / f"camera{lens + 1}" / f"capture_{capture_id:06d}.png" for lens in (0, 1)]
        targets = [sky_root / (Path(r["image_name"]).stem + ".png") for r in capture_records]
        if cache.exists() and all(p.is_file() for p in (*paths, *targets)):
            stats = json.loads(cache.read_text())
            if stats["fingerprint"] == fingerprint:
                capture_stats.append(stats)
                print(f"[SKY] {index + 1}/{len(captures)} capture {capture_id}: cached", flush=True)
                continue
        images = []
        for source_path, calibration in zip(capture["source_paths"], calibrations, strict=True):
            image = cv2.imread(source_path)
            if image is None or image.shape[:2] != (calibration.height, calibration.width):
                raise ValueError(f"Source image missing or has changed dimensions: {source_path}")
            images.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        if model is None:
            model = helper._load_sky_model(da3_source_dir, model_dir)
        erp = stitch_erp(images, erp_maps)
        mask, detection_stats = detect_upright_sky(helper, model, erp, process_res, threshold)
        if mask.shape != erp.shape[:2] or not np.isin(mask, [0, 255]).all():
            raise ValueError("CloudInstaProcess returned an invalid ERP sky mask")
        stats = {"fingerprint": fingerprint, "capture_index": capture_id, **detection_stats, "final_erp_sky_fraction": float((mask > 127).mean()), "source_sky_fractions": [], "views": []}
        for lens in (0, 1):
            source_mask = erp_mask_to_source(mask, source_maps[lens])
            _write_mask(paths[lens], source_mask)
            stats["source_sky_fractions"].append(float((source_mask > 127).mean()))
            views = source_mask_to_views(source_mask, view_maps[lens])
            for record in capture_records:
                if record["lens_index"] != lens:
                    continue
                sky = views[record["view_name"]]
                name = Path(record["image_name"]).stem + ".png"
                _write_mask(sky_root / name, sky)
                stats["views"].append({"image_name": record["image_name"], "sky_fraction": float((sky > 127).mean())})
        _write_json(cache, stats)
        capture_stats.append(stats)
        print(f"[SKY] {index + 1}/{len(captures)} capture {capture_id}: ERP sky {stats['final_erp_sky_fraction']:.1%}, second pass {stats['upright_second_pass']}", flush=True)
    del model
    validated = 0
    for record in records:
        path = sky_root / (Path(record["image_name"]).stem + ".png")
        mask = cv2.imread(str(path), 0)
        projection_valid = view_maps[record["lens_index"]][record["view_name"]][2]
        if mask is None or mask.shape != projection_valid.shape or not np.isin(mask, [0, 255]).all():
            raise ValueError(f"Invalid sky-mask dimensions or values: {path}")
        if np.any((mask > 127) & ~projection_valid):
            raise ValueError(f"Sky marked outside the source projection support: {path}")
        validated += 1
    preview = _preview(records, sfm, sky_root, output)
    fractions = [v["sky_fraction"] for c in capture_stats for v in c["views"]]
    report = {
        "status": "complete" if len(captures) == len(manifest["captures"]) else "sample_complete",
        "fingerprint": fingerprint, "configuration": config,
        "num_selected_captures": len(captures), "num_total_captures": len(manifest["captures"]),
        "num_source_masks": 2 * len(captures), "num_view_masks_validated": validated,
        "mask_convention": "255 sky; 0 non-sky or outside projection support",
        "source_masks": str(output / "source_skymasks"), "view_masks": str(sky_root),
        "feature_and_training_masks": "Unchanged; semantic sky masks remain separate",
        "downstream_behavior": "MoGe autodiscovers skymasks; sky AND native-MoGe-invalid pixels receive training-only depth 65535",
        "assumptions": ["Temporary ERP uses the final fitted shared lens rotation and ignores lens baseline; both physical lens projections use the exact prepared source calibration", "No world gravity alignment or pose changes are applied"],
        "upright_second_pass_count": sum(c["upright_second_pass"] for c in capture_stats),
        "view_sky_fraction": {"min": float(np.min(fractions)), "median": float(np.median(fractions)), "mean": float(np.mean(fractions)), "max": float(np.max(fractions))},
        "preview": preview, "elapsed_seconds": time.monotonic() - started,
        "captures": capture_stats,
    }
    _write_json(output / "sky_report.json", report)
    return report
