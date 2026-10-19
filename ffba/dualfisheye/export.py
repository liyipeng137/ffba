"""Portable pinhole images, masks and COLMAP poses for downstream consumers."""

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np

from .scene import audit_rig

SKY_MASK_CONVENTION = "255 sky; 0 non-sky or outside projection support"


def _relative_path(value):
    path = Path(value)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"Expected a safe relative dataset path: {value}")
    return path


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _has_symlink_parent(output, relative):
    return any(
        (output / parent).is_symlink()
        for parent in (relative, *relative.parents)
    )


def _camera_intrinsics(camera):
    if camera.model_name == "SIMPLE_PINHOLE":
        focal, cx, cy = camera.params
        fx = fy = focal
    elif camera.model_name == "PINHOLE":
        fx, fy, cx, cy = camera.params
    else:
        raise ValueError(f"Downstream work camera must be pinhole: {camera.model_name}")
    return [[float(fx), 0.0, float(cx)], [0.0, float(fy), float(cy)], [0.0, 0.0, 1.0]]


def _dataset_identity(records, cameras, model_hashes, sky_masks=None):
    content = {
        "images": records, "cameras": cameras, "model_sha256": model_hashes,
    }
    if sky_masks is not None:
        content["sky_masks"] = sky_masks
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()


def _validate_sky_mask(path, shape):
    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if mask is None or mask.shape != shape:
        raise ValueError(f"Unreadable or incorrectly sized downstream sky_mask_path: {path}")
    if mask.dtype != np.uint8 or mask.ndim != 2 or not np.isin(mask, [0, 255]).all():
        raise ValueError(f"Sky mask must be single-channel uint8 binary (0/255): {path}")


def validate_downstream_dataset(output_dir):
    """Read every image and mask and verify their association with the saved poses."""
    import pycolmap

    output = Path(output_dir)
    manifest = json.loads((output / "manifest.json").read_text())
    sky_masks = manifest.get("sky_masks")
    if _dataset_identity(manifest["images"], manifest["cameras"], manifest["model_sha256"], sky_masks) != manifest["identity_sha256"]:
        raise ValueError("Downstream manifest identity checksum disagrees with its metadata")
    for name, digest in manifest["model_sha256"].items():
        relative = _relative_path(manifest["model_path"]) / _relative_path(name)
        model_file = output / relative
        if _has_symlink_parent(output, relative):
            raise ValueError(f"COLMAP model must not depend on a symlink: {model_file}")
        if _sha256(model_file) != digest:
            raise ValueError(f"COLMAP model checksum disagrees with manifest: {model_file}")
    reconstruction = pycolmap.Reconstruction(str(output / manifest["model_path"]))
    rig = audit_rig(reconstruction)
    records = manifest["images"]
    if len(records) != len(reconstruction.images):
        raise ValueError("Downstream manifest does not cover all COLMAP images")
    has_sky = ["sky_mask_path" in record or "sky_mask_path_sha256" in record for record in records]
    if sky_masks is not None:
        if (sky_masks.get("supplied") is not True or sky_masks.get("num_masks") != len(records)
                or sky_masks.get("mask_convention") != SKY_MASK_CONVENTION or not all(has_sky)):
            raise ValueError("Sky mask metadata must cover every exported image with the white-is-sky convention")
    elif any(has_sky):
        raise ValueError("Sky mask files require sky_masks provenance metadata")
    seen = set()
    for record in records:
        image_id = record["image_id"]
        if image_id in seen:
            raise ValueError(f"Duplicate downstream image identity: {image_id}")
        seen.add(image_id)
        image = reconstruction.images[image_id]
        camera = reconstruction.cameras[image.camera_id]
        if (
            image.name != record["image_name"]
            or image.camera_id != record["camera_id"]
            or image.frame_id != record["frame_id"]
            or record["image_path"] != str(Path("images") / image.name)
        ):
            raise ValueError(f"Downstream image identity disagrees with COLMAP: {image_id}")
        np.testing.assert_allclose(
            image.cam_from_world().matrix(), record["cam_from_world"], atol=1e-12
        )
        np.testing.assert_allclose(_camera_intrinsics(camera), record["intrinsics"], atol=1e-12)
        files = [("image_path", cv2.IMREAD_COLOR), ("mask_path", cv2.IMREAD_GRAYSCALE)]
        if sky_masks is not None:
            expected_sky = str(Path("skymasks") / Path(image.name).with_suffix(".png"))
            if record.get("sky_mask_path") != expected_sky or "sky_mask_path_sha256" not in record:
                raise ValueError(f"Sky mask identity disagrees with its COLMAP image: {image.name}")
            files.append(("sky_mask_path", cv2.IMREAD_UNCHANGED))
        for key, flags in files:
            path = output / _relative_path(record[key])
            # Actual files and parent directories must travel with the dataset.
            relative = path.relative_to(output)
            if _has_symlink_parent(output, relative):
                raise ValueError(f"Downstream file must not depend on a symlink: {path}")
            if key == "sky_mask_path":
                _validate_sky_mask(path, (camera.height, camera.width))
            else:
                data = cv2.imread(str(path), flags)
                if data is None or data.shape[:2] != (camera.height, camera.width):
                    raise ValueError(f"Unreadable or incorrectly sized downstream {key}: {path}")
            if _sha256(path) != record[f"{key}_sha256"]:
                raise ValueError(f"Downstream file checksum disagrees with manifest: {path}")
    validation = {
        "num_rigs": rig["num_rigs"],
        "num_frames": rig["num_frames"],
        "num_images": rig["num_images"],
        "num_cameras": rig["num_cameras"],
        "num_images_verified": len(records),
        "num_masks_verified": len(records),
        "all_files_portable": True,
    }
    if sky_masks is not None:
        validation["num_sky_masks_verified"] = len(records)
    return validation


def export_downstream_dataset(
    reconstruction, prepared_dir, output_dir, file_mode="copy", sky_dir=None,
    sky_fingerprint=None,
):
    """Export the exact registered work views and masks with their final pinhole poses.

    Copy is the default. Optional hardlinks are regular files and also survive
    removal of the preparation directory; symlinks are never used.
    Optional sky_dir mirrors image names with a .png suffix and carries separate
    white-is-sky semantics; the feature/training masks remain unchanged.
    """
    if file_mode not in ("copy", "hardlink"):
        raise ValueError("Downstream file_mode must be copy or hardlink")
    if sky_fingerprint is not None and sky_dir is None:
        raise ValueError("sky_fingerprint requires sky_dir")
    prepared, output = Path(prepared_dir), Path(output_dir)
    sky_root = Path(sky_dir) if sky_dir is not None else None
    prepared_manifest = json.loads((prepared / "prepared_manifest.json").read_text())
    prepared_records = {record["image_name"]: record for record in prepared_manifest["images"]}
    if len(prepared_records) != len(prepared_manifest["images"]):
        raise ValueError("Prepared work image names are not unique")
    rig = audit_rig(reconstruction)
    records = []
    for image_id in sorted(reconstruction.images):
        image = reconstruction.images[image_id]
        source = prepared_records.get(image.name)
        if source is None:
            raise ValueError(f"COLMAP image has no prepared work view: {image.name}")
        if image.camera_id != source["sensor_id"] or image.frame_id != source["capture_index"] + 1:
            raise ValueError(f"Prepared view identity disagrees with COLMAP: {image.name}")
        camera = reconstruction.cameras[image.camera_id]
        if (camera.width, camera.height) != (prepared_manifest["work_size"],) * 2:
            raise ValueError(f"COLMAP dimensions disagree with prepared projection: {image.name}")
        intrinsics = _camera_intrinsics(camera)
        if not np.allclose(intrinsics, prepared_manifest["work_intrinsics"], rtol=0, atol=1e-10):
            raise ValueError(f"COLMAP intrinsics disagree with prepared projection: {image.name}")
        image_path = str(Path("images") / _relative_path(image.name))
        if source["path"] != image_path:
            raise ValueError(f"Prepared work path disagrees with COLMAP name: {image.name}")
        mask_path = str(_relative_path(source["mask_path"]))
        if not mask_path.startswith("masks/"):
            raise ValueError(f"Prepared mask must be under masks/: {mask_path}")
        records.append({
            "image_id": image_id,
            "image_name": image.name,
            "image_path": image_path,
            "mask_path": mask_path,
            "image_path_sha256": _sha256(prepared / image_path),
            "mask_path_sha256": _sha256(prepared / mask_path),
            "camera_id": image.camera_id,
            "frame_id": image.frame_id,
            "capture_index": source["capture_index"],
            "lens_index": source["lens_index"],
            "view_name": source["view_name"],
            "width": camera.width,
            "height": camera.height,
            "intrinsics": intrinsics,
            "cam_from_world": image.cam_from_world().matrix().tolist(),
        })
        if sky_root is not None:
            relative = _relative_path(image.name).with_suffix(".png")
            sky_path = sky_root / relative
            _validate_sky_mask(sky_path, (camera.height, camera.width))
            records[-1].update({
                "sky_mask_path": str(Path("skymasks") / relative),
                "sky_mask_path_sha256": _sha256(sky_path),
            })
    sky_masks = None
    if sky_root is not None:
        sky_masks = {"supplied": True, "num_masks": len(records),
                     "mask_convention": SKY_MASK_CONVENTION}
        if sky_fingerprint is not None:
            sky_masks["fingerprint"] = sky_fingerprint
    cameras = [{
        "camera_id": camera.camera_id,
        "model": camera.model_name,
        "width": camera.width,
        "height": camera.height,
        "params": camera.params.tolist(),
        "intrinsics": _camera_intrinsics(camera),
    } for camera in sorted(reconstruction.cameras.values(), key=lambda camera: camera.camera_id)]
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}_", dir=output.parent))
    try:
        model_dir = staging / "sparse" / "0"
        model_dir.mkdir(parents=True)
        reconstruction.write(str(model_dir))
        model_hashes = {path.name: _sha256(path) for path in sorted(model_dir.iterdir())}
        # Bind the cache to poses, K, media and all tracks/points in the model.
        identity = _dataset_identity(records, cameras, model_hashes, sky_masks)
        if output.exists():
            manifest_path = output / "manifest.json"
            if not manifest_path.exists() or json.loads(manifest_path.read_text())["identity_sha256"] != identity:
                raise ValueError("Downstream dataset differs; use another output directory")
            validation = validate_downstream_dataset(output)
            shutil.rmtree(staging)
            return {"output": str(output), **validation}
        for record in records:
            keys = ["image_path", "mask_path"]
            if sky_masks is not None:
                keys.append("sky_mask_path")
            for key in keys:
                source = (sky_root / Path(record["image_name"]).with_suffix(".png")
                          if key == "sky_mask_path" else prepared / record[key])
                target = staging / record[key]
                target.parent.mkdir(parents=True, exist_ok=True)
                if file_mode == "copy":
                    shutil.copy2(source, target)
                else:
                    os.link(source, target)
        capture_ids = {record["capture_index"] for record in records}
        manifest = {
            "schema_version": 1,
            "identity_sha256": identity,
            "prepared_fingerprint": prepared_manifest["fingerprint"],
            "file_mode": file_mode,
            "model_path": "sparse/0",
            "model_sha256": model_hashes,
            "pose_convention": "cam_from_world: X_camera = R @ X_world + t; COLMAP camera axes x right, y down, z forward",
            "mask_convention": "0 excludes features; 255 permits features; masks have the same dimensions as their work images",
            "scale": "arbitrary scene units; no metric calibration",
            "work_fov_degrees": prepared_manifest["work_fov_degrees"],
            "source_calibrations": prepared_manifest["source_calibrations"],
            "rig": rig,
            "captures": [{"capture_index": capture["capture_index"], "source_identity": capture["source_identity"]}
                         for capture in prepared_manifest["captures"] if capture["capture_index"] in capture_ids],
            "cameras": cameras,
            "images": records,
        }
        if sky_masks is not None:
            manifest["sky_masks"] = sky_masks
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2))
        validation = validate_downstream_dataset(staging)
        (staging / "validation.json").write_text(json.dumps(validation, indent=2))
        staging.rename(output)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return {"output": str(output), **validation}
