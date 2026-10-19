"""Adapt a portable FFBA export to the existing MoGe / FastGS dataset layout."""

import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np

from .export import _sha256, _validate_sky_mask, validate_downstream_dataset
from .geometry import VIEW_NAMES


def convert_downstream_for_fastgs(input_dir, output_dir, file_mode="copy"):
    """Flatten media names and update COLMAP without changing the reconstruction.

    MoGe groups the five views by the name suffix, and DiFix recognizes
    ``frame_<capture>_cam[12]_<view>``. FastGS also drops image subdirectories
    and expects masks named ``<image_stem>.png``.
    """
    import pycolmap

    if file_mode not in {"copy", "hardlink"}:
        raise ValueError("file_mode must be copy or hardlink")
    source, output = Path(input_dir).resolve(), Path(output_dir).absolute()
    if output.exists() or output.is_symlink():
        raise ValueError(f"Output already exists; use a new directory: {output}")
    if source in output.resolve().parents:
        raise ValueError("Output must be outside the source downstream dataset")
    validation = validate_downstream_dataset(source)
    manifest = json.loads((source / "manifest.json").read_text())
    reconstruction = pycolmap.Reconstruction(str(source / manifest["model_path"]))
    for camera in reconstruction.cameras.values():
        # FastGS uses focal lengths but assumes the principal point is centered.
        if camera.model_name not in {"PINHOLE", "SIMPLE_PINHOLE"}:
            raise ValueError(f"FastGS requires pinhole cameras: {camera.model_name}")
        K = camera.calibration_matrix()
        if not np.allclose(
            K[:2, 2], [camera.width / 2, camera.height / 2], rtol=0, atol=1e-8
        ):
            raise ValueError(f"FastGS requires a centered principal point: camera {camera.camera_id}")

    records, stems = [], set()
    for record in manifest["images"]:
        capture, lens, view = (
            record["capture_index"], record["lens_index"], record["view_name"]
        )
        if type(capture) is not int or capture < 0 or lens not in (0, 1) or view not in VIEW_NAMES:
            raise ValueError(f"Invalid dual-fisheye view identity: {record['image_name']}")
        stem = f"frame_{capture:06d}_cam{lens + 1}_{view}"
        if stem in stems:
            raise ValueError(f"Duplicate output image identity: {stem}")
        stems.add(stem)
        name = stem + Path(record["image_name"]).suffix.lower()
        records.append({
            **record,
            "source_image_name": record["image_name"],
            "source_image_path": record["image_path"],
            "source_mask_path": record["mask_path"],
            "image_name": name,
            "image_path": f"images/{name}",
            "mask_path": f"masks/{stem}.png",
        })
        if "sky_mask_path" in record:
            records[-1].update({
                "source_sky_mask_path": record["sky_mask_path"],
                "sky_mask_path": f"skymasks/{stem}.png",
            })

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}_", dir=output.parent))
    try:
        (staging / "images").mkdir()
        (staging / "masks").mkdir()
        if "sky_masks" in manifest:
            (staging / "skymasks").mkdir()
        for record in records:
            reconstruction.images[record["image_id"]].name = record["image_name"]
            keys = ["image_path", "mask_path"]
            if "sky_mask_path" in record:
                keys.append("sky_mask_path")
            for key in keys:
                source_file = source / record[f"source_{key}"]
                target = staging / record[key]
                if file_mode == "copy":
                    shutil.copy2(source_file, target)
                else:
                    os.link(source_file, target)
                if key == "sky_mask_path":
                    _validate_sky_mask(target, (record["height"], record["width"]))
                    if _sha256(target) != record["sky_mask_path_sha256"]:
                        raise ValueError(f"Converted sky mask checksum disagrees with source: {target}")
        model_dir = staging / "sparse" / "0"
        model_dir.mkdir(parents=True)
        reconstruction.write_binary(str(model_dir))
        report = {
            "schema_version": 1,
            "source": str(source),
            "source_identity_sha256": manifest["identity_sha256"],
            "prepared_fingerprint": manifest["prepared_fingerprint"],
            "file_mode": file_mode,
            "model_path": "sparse/0",
            "num_images": len(records),
            "num_cameras": validation["num_cameras"],
            "num_captures": validation["num_frames"],
            "num_points3D": reconstruction.num_points3D(),
            "geometry": "Source pixels, masks, K, poses, rig/frames, points and tracks preserved; only image names changed",
            "scale": manifest["scale"],
            "gravity_alignment": "Source world coordinates preserved; no additional gravity alignment",
            "sky_masks": "Not supplied; feature-valid masks do not encode sky semantics",
            "images": records,
        }
        if "sky_masks" in manifest:
            report["sky_masks"] = {**manifest["sky_masks"], "directory": "skymasks"}
        (staging / "conversion_manifest.json").write_text(json.dumps(report, indent=2))
        staging.rename(output)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return {"output": str(output), **{key: report[key] for key in (
        "num_images", "num_cameras", "num_captures", "num_points3D", "file_mode"
    )}}
