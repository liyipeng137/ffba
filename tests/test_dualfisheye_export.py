import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ffba.dualfisheye.export import (
    export_downstream_dataset,
    validate_downstream_dataset,
)
from ffba.dualfisheye.geometry import VIEW_NAMES, pinhole_intrinsics
from ffba.dualfisheye.scene import build_rig_reconstruction


def dataset(tmp_path):
    pytest.importorskip("pycolmap")
    prepared = tmp_path / "prepared"
    records = []
    size = 32
    for capture in (0, 1):
        for lens in (0, 1):
            for view_index, view in enumerate(VIEW_NAMES):
                name = f"camera{lens + 1}/{view}/capture_{capture:06d}.png"
                record = {
                    "image_id": len(records) + 1,
                    "capture_index": capture,
                    "lens_index": lens,
                    "view_name": view,
                    "sensor_id": lens * 5 + view_index + 1,
                    "image_name": name,
                    "path": f"images/{name}",
                    "mask_path": f"masks/{name}.png",
                }
                records.append(record)
                for key, data in (("path", np.full((size, size, 3), len(records), np.uint8)),
                                  ("mask_path", np.full((size, size), 255, np.uint8))):
                    path = prepared / record[key]
                    path.parent.mkdir(parents=True, exist_ok=True)
                    assert cv2.imwrite(str(path), data)
    K = pinhole_intrinsics(size=size)
    manifest = {
        "images": records,
        "fingerprint": "test-preparation",
        "work_size": size,
        "work_intrinsics": K.tolist(),
        "work_fov_degrees": 110,
        "source_calibrations": [],
        "captures": [{"capture_index": i, "source_identity": f"source_{i}"} for i in (0, 1)],
    }
    (prepared / "prepared_manifest.json").write_text(json.dumps(manifest))
    poses = np.repeat(np.eye(4)[None], 2, axis=0)
    poses[1, 0, 3] = 1
    back_from_rig = np.eye(4)
    back_from_rig[2, 3] = 0.02
    reconstruction = build_rig_reconstruction(
        records, [0, 1], poses, back_from_rig, K, size,
        [np.array([[10.0, 10.0]]) for _ in records],
    )
    import pycolmap

    track = pycolmap.Track()
    track.add_element(1, 0)
    track.add_element(11, 0)
    reconstruction.add_point3D(np.array([0.0, 0.0, 5.0]), track)
    return prepared, reconstruction


def test_copy_export_survives_source_removal_and_matches_saved_poses(tmp_path):
    import pycolmap

    prepared, reconstruction = dataset(tmp_path)
    output = tmp_path / "downstream"
    report = export_downstream_dataset(reconstruction, prepared, output)
    assert report["num_images_verified"] == report["num_masks_verified"] == 20
    assert report["num_frames"] == 2
    assert report["num_cameras"] == 10
    assert not any(path.is_symlink() for path in output.rglob("*"))
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["file_mode"] == "copy"
    assert manifest["images"][0]["cam_from_world"] == reconstruction.images[1].cam_from_world().matrix().tolist()
    model = pycolmap.Reconstruction(str(output / "sparse" / "0"))
    # Exporting an equivalent loaded model must recognize the same cached package.
    assert export_downstream_dataset(model, prepared, output) == report
    source_image = prepared / manifest["images"][0]["image_path"]
    copied_image = output / manifest["images"][0]["image_path"]
    assert source_image.stat().st_ino != copied_image.stat().st_ino
    shutil.rmtree(prepared)
    assert validate_downstream_dataset(output)["all_files_portable"]


def test_export_rejects_K_that_disagrees_with_work_images(tmp_path):
    prepared, reconstruction = dataset(tmp_path)
    reconstruction.cameras[1].params[0] += 2
    with pytest.raises(ValueError, match="intrinsics disagree"):
        export_downstream_dataset(reconstruction, prepared, tmp_path / "downstream")


def test_validation_detects_changed_pixels_and_incomplete_copy(tmp_path):
    prepared, reconstruction = dataset(tmp_path)
    output = tmp_path / "downstream"
    export_downstream_dataset(reconstruction, prepared, output)
    manifest = json.loads((output / "manifest.json").read_text())
    mask_path = output / manifest["images"][0]["mask_path"]
    assert cv2.imwrite(str(mask_path), np.zeros((32, 32), np.uint8))
    with pytest.raises(ValueError, match="checksum"):
        validate_downstream_dataset(output)
    mask_path.unlink()
    with pytest.raises(ValueError, match="Unreadable"):
        validate_downstream_dataset(output)


def test_source_dimension_failure_leaves_no_partial_dataset(tmp_path):
    prepared, reconstruction = dataset(tmp_path)
    manifest = json.loads((prepared / "prepared_manifest.json").read_text())
    assert cv2.imwrite(str(prepared / manifest["images"][0]["path"]), np.zeros((16, 32, 3), np.uint8))
    output = tmp_path / "downstream"
    with pytest.raises(ValueError, match="incorrectly sized"):
        export_downstream_dataset(reconstruction, prepared, output)
    assert not output.exists()
    assert not list(tmp_path.glob(".downstream_*"))


def test_cache_rejects_changed_points_even_with_identical_camera_poses(tmp_path):
    prepared, reconstruction = dataset(tmp_path)
    output = tmp_path / "downstream"
    export_downstream_dataset(reconstruction, prepared, output)
    point = next(iter(reconstruction.points3D.values()))
    point.xyz = point.xyz + [0.0, 0.0, 1.0]
    with pytest.raises(ValueError, match="dataset differs"):
        export_downstream_dataset(reconstruction, prepared, output)


@pytest.mark.parametrize("relative", ["images/camera1", "sparse/0"])
def test_validation_rejects_dataset_parent_symlink(tmp_path, relative):
    prepared, reconstruction = dataset(tmp_path)
    output = tmp_path / "downstream"
    export_downstream_dataset(reconstruction, prepared, output)
    media_dir = output / relative
    moved_dir = tmp_path / "external_files"
    media_dir.rename(moved_dir)
    media_dir.symlink_to(moved_dir, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        validate_downstream_dataset(output)


def test_validation_rejects_changed_model_and_manifest_metadata(tmp_path):
    prepared, reconstruction = dataset(tmp_path)
    output = tmp_path / "downstream"
    export_downstream_dataset(reconstruction, prepared, output)
    model_file = output / "sparse" / "0" / "points3D.bin"
    original = model_file.read_bytes()
    model_file.write_bytes(original + b"changed")
    with pytest.raises(ValueError, match="COLMAP model checksum"):
        validate_downstream_dataset(output)
    model_file.write_bytes(original)
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["images"][0]["cam_from_world"][0][3] += 1
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="manifest identity"):
        validate_downstream_dataset(output)
