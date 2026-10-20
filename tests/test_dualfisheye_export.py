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
from ffba.dualfisheye.fastgs import convert_downstream_for_fastgs
from ffba.dualfisheye.geometry import VIEW_NAMES, pinhole_intrinsics
from ffba.dualfisheye.scene import (
    build_rig_reconstruction,
    rigid3d,
    sensor_id,
    update_shared_back_extrinsic,
)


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


def sky_masks(prepared, root):
    records = json.loads((prepared / "prepared_manifest.json").read_text())["images"]
    for index, record in enumerate(records):
        mask = np.zeros((32, 32), np.uint8)
        mask[index:index + 1, :index + 1] = 255
        path = root / Path(record["image_name"]).with_suffix(".png")
        path.parent.mkdir(parents=True, exist_ok=True)
        assert cv2.imwrite(str(path), mask)
    return root


@pytest.mark.parametrize("with_sky", [False, True])
def test_copy_export_survives_source_removal_and_matches_saved_poses(tmp_path, with_sky):
    import pycolmap

    prepared, reconstruction = dataset(tmp_path)
    output = tmp_path / "downstream"
    sky = sky_masks(prepared, tmp_path / "native_sky") if with_sky else None
    options = {"sky_dir": sky, "sky_fingerprint": "sky-model-settings"} if with_sky else {}
    report = export_downstream_dataset(reconstruction, prepared, output, **options)
    assert report["num_images_verified"] == report["num_masks_verified"] == 20
    assert report["num_frames"] == 2
    assert report["num_cameras"] == 10
    assert not any(path.is_symlink() for path in output.rglob("*"))
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["file_mode"] == "copy"
    assert manifest["images"][0]["cam_from_world"] == reconstruction.images[1].cam_from_world().matrix().tolist()
    model = pycolmap.Reconstruction(str(output / "sparse" / "0"))
    # Exporting an equivalent loaded model must recognize the same cached package.
    assert export_downstream_dataset(model, prepared, output, **options) == report
    source_image = prepared / manifest["images"][0]["image_path"]
    copied_image = output / manifest["images"][0]["image_path"]
    assert source_image.stat().st_ino != copied_image.stat().st_ino
    if with_sky:
        assert report["num_sky_masks_verified"] == 20
        assert manifest["sky_masks"]["supplied"]
        assert manifest["sky_masks"]["fingerprint"] == "sky-model-settings"
        shutil.rmtree(sky)
    else:
        assert "sky_masks" not in manifest and "num_sky_masks_verified" not in report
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


@pytest.mark.parametrize("file_mode", ["copy", "hardlink"])
@pytest.mark.parametrize("with_sky", [False, True])
def test_fastgs_conversion_preserves_geometry_tracks_and_media(tmp_path, file_mode, with_sky):
    import pycolmap

    prepared, reconstruction = dataset(tmp_path)
    # Exercise composed rig/sensor rotations and translations, rather than only
    # independent cameras with identity poses.
    angle = 0.3
    c, s = np.cos(angle), np.sin(angle)
    rear = np.array([[c, 0, s, 0.01], [0, 1, 0, -0.02], [-s, 0, c, 0.04], [0, 0, 0, 1]])
    update_shared_back_extrinsic(reconstruction, rear)
    capture_pose = np.array([[c, -s, 0, 1.0], [s, c, 0, 0.2], [0, 0, 1, -0.3], [0, 0, 0, 1]])
    reconstruction.frames[2].rig_from_world = rigid3d(capture_pose)
    prepared_manifest = json.loads((prepared / "prepared_manifest.json").read_text())
    mask = np.full((32, 32), 255, np.uint8)
    mask[3:12, 5:17] = 0
    for record in prepared_manifest["images"]:
        assert cv2.imwrite(str(prepared / record["mask_path"]), mask)

    source, output = tmp_path / "downstream", tmp_path / "fastgs"
    sky = sky_masks(prepared, tmp_path / "native_sky") if with_sky else None
    export_downstream_dataset(reconstruction, prepared, source, sky_dir=sky)
    source_manifest = json.loads((source / "manifest.json").read_text())
    before = pycolmap.Reconstruction(str(source / "sparse" / "0"))
    convert_downstream_for_fastgs(source, output, file_mode=file_mode)
    after = pycolmap.Reconstruction(str(output / "sparse" / "0"))

    conversion = json.loads((output / "conversion_manifest.json").read_text())
    assert conversion["prepared_fingerprint"] == prepared_manifest["fingerprint"]
    if with_sky:
        assert conversion["sky_masks"]["supplied"] is True
        assert conversion["sky_masks"]["num_masks"] == 20
        assert len(list((output / "skymasks").iterdir())) == 20
    else:
        assert conversion["sky_masks"].startswith("Not supplied")
        assert not (output / "skymasks").exists()
    assert len(conversion["images"]) == len(before.images)
    assert not any(path.is_symlink() for path in output.rglob("*"))
    assert set(before.images) == set(after.images)
    assert set(before.cameras) == set(after.cameras)
    assert set(before.frames) == set(after.frames)
    assert set(before.rigs) == set(after.rigs)
    assert set(before.points3D) == set(after.points3D)
    for record in source_manifest["images"]:
        suffix = Path(record["image_name"]).suffix
        stem = f"frame_{record['capture_index']:06d}_cam{record['lens_index'] + 1}_{record['view_name']}"
        expected_name = f"{stem}{suffix}"
        original, converted = before.images[record["image_id"]], after.images[record["image_id"]]
        assert original.name == record["image_name"]
        assert converted.name == expected_name
        assert converted.camera_id == original.camera_id
        assert converted.frame_id == original.frame_id
        np.testing.assert_allclose(
            converted.cam_from_world().matrix(), original.cam_from_world().matrix(), atol=1e-12
        )
        assert len(converted.points2D) == len(original.points2D)
        for old_point, new_point in zip(original.points2D, converted.points2D, strict=True):
            np.testing.assert_array_equal(new_point.xy, old_point.xy)
            assert new_point.point3D_id == old_point.point3D_id
        old_image, new_image = source / record["image_path"], output / "images" / expected_name
        old_mask, new_mask = source / record["mask_path"], output / "masks" / f"{stem}.png"
        assert new_image.read_bytes() == old_image.read_bytes()
        assert new_mask.read_bytes() == old_mask.read_bytes()
        np.testing.assert_array_equal(cv2.imread(str(new_mask), cv2.IMREAD_GRAYSCALE), mask)
        assert (new_image.stat().st_ino == old_image.stat().st_ino) == (file_mode == "hardlink")
        if with_sky:
            converted_record = next(r for r in conversion["images"] if r["image_id"] == record["image_id"])
            assert converted_record["sky_mask_path"] == f"skymasks/{stem}.png"
            assert converted_record["source_sky_mask_path"] == record["sky_mask_path"]
            old_sky, new_sky = source / record["sky_mask_path"], output / converted_record["sky_mask_path"]
            assert old_sky.read_bytes() == new_sky.read_bytes()
            assert converted_record["sky_mask_path_sha256"] == record["sky_mask_path_sha256"]
            assert (new_sky.stat().st_ino == old_sky.stat().st_ino) == (file_mode == "hardlink")
    assert len(list((output / "images").iterdir())) == len(before.images)
    assert len(list((output / "masks").iterdir())) == len(before.images)
    for camera_id, old_camera in before.cameras.items():
        new_camera = after.cameras[camera_id]
        assert new_camera.model_name == old_camera.model_name
        assert (new_camera.width, new_camera.height) == (old_camera.width, old_camera.height)
        np.testing.assert_array_equal(new_camera.params, old_camera.params)
    for frame_id, old_frame in before.frames.items():
        np.testing.assert_allclose(
            after.frames[frame_id].rig_from_world.matrix(), old_frame.rig_from_world.matrix(), atol=1e-12
        )
    for camera_id in range(2, 11):
        np.testing.assert_allclose(
            after.rigs[1].sensor_from_rig(sensor_id(camera_id)).matrix(),
            before.rigs[1].sensor_from_rig(sensor_id(camera_id)).matrix(),
            atol=1e-12,
        )
    for point_id, old_point in before.points3D.items():
        new_point = after.points3D[point_id]
        np.testing.assert_array_equal(new_point.xyz, old_point.xyz)
        np.testing.assert_array_equal(new_point.color, old_point.color)
        assert new_point.error == old_point.error
        assert [(e.image_id, e.point2D_idx) for e in new_point.track.elements] == [
            (e.image_id, e.point2D_idx) for e in old_point.track.elements
        ]
    assert validate_downstream_dataset(source)["num_images_verified"] == 20


def test_fastgs_conversion_rejects_existing_output_without_changing_it(tmp_path):
    prepared, reconstruction = dataset(tmp_path)
    source, output = tmp_path / "downstream", tmp_path / "fastgs"
    export_downstream_dataset(reconstruction, prepared, source)
    output.mkdir()
    marker = output / "keep.txt"
    marker.write_text("existing dataset")
    with pytest.raises(ValueError):
        convert_downstream_for_fastgs(source, output)
    assert marker.read_text() == "existing dataset"
    assert list(output.iterdir()) == [marker]
    assert not list(tmp_path.glob(".fastgs_*"))


def test_fastgs_conversion_rejects_off_center_K_without_partial_output(tmp_path):
    prepared, reconstruction = dataset(tmp_path)
    manifest_path = prepared / "prepared_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["work_intrinsics"][0][2] += 1.0
    manifest_path.write_text(json.dumps(manifest))
    for camera in reconstruction.cameras.values():
        camera.params[1] += 1.0
    source, output = tmp_path / "downstream", tmp_path / "fastgs"
    export_downstream_dataset(reconstruction, prepared, source)
    with pytest.raises(ValueError, match="centered"):
        convert_downstream_for_fastgs(source, output)
    assert not output.exists()
    assert not list(tmp_path.glob(".fastgs_*"))


def test_fastgs_conversion_invalid_media_leaves_no_partial_output(tmp_path):
    prepared, reconstruction = dataset(tmp_path)
    source, output = tmp_path / "downstream", tmp_path / "fastgs"
    export_downstream_dataset(reconstruction, prepared, source)
    manifest = json.loads((source / "manifest.json").read_text())
    (source / manifest["images"][-1]["mask_path"]).unlink()
    with pytest.raises(ValueError):
        convert_downstream_for_fastgs(source, output)
    assert not output.exists()
    assert not list(tmp_path.glob(".fastgs_*"))


def test_fastgs_conversion_copy_failure_cleans_staging(tmp_path, monkeypatch):
    prepared, reconstruction = dataset(tmp_path)
    source, output = tmp_path / "downstream", tmp_path / "fastgs"
    export_downstream_dataset(reconstruction, prepared, source)
    copy2 = shutil.copy2
    copied = []

    def fail_after_first_copy(src, dst):
        if copied:
            raise OSError("copy interrupted")
        copied.append(dst)
        return copy2(src, dst)

    monkeypatch.setattr(shutil, "copy2", fail_after_first_copy)
    with pytest.raises(OSError, match="copy interrupted"):
        convert_downstream_for_fastgs(source, output)
    assert copied
    assert not output.exists()
    assert not list(tmp_path.glob(".fastgs_*"))


@pytest.mark.parametrize("defect", ["missing", "shape", "nonbinary", "color", "uint16"])
def test_sky_export_requires_complete_correct_binary_masks(tmp_path, defect):
    prepared, reconstruction = dataset(tmp_path)
    sky = sky_masks(prepared, tmp_path / "native_sky")
    path = next(sky.rglob("*.png"))
    if defect == "missing":
        path.unlink()
    else:
        data = {
            "shape": np.zeros((16, 32), np.uint8),
            "nonbinary": np.full((32, 32), 127, np.uint8),
            "color": np.zeros((32, 32, 3), np.uint8),
            "uint16": np.full((32, 32), 255, np.uint16),
        }[defect]
        assert cv2.imwrite(str(path), data)
    output = tmp_path / "downstream"
    with pytest.raises(ValueError, match="sky_mask_path|Sky mask"):
        export_downstream_dataset(reconstruction, prepared, output, sky_dir=sky)
    assert not output.exists()
    assert not list(tmp_path.glob(".downstream_*"))


@pytest.mark.parametrize("defect", ["changed", "missing", "nonbinary", "symlink"])
def test_sky_validation_and_conversion_reject_changed_or_nonportable_sky(tmp_path, defect):
    prepared, reconstruction = dataset(tmp_path)
    sky = sky_masks(prepared, tmp_path / "native_sky")
    output = tmp_path / "downstream"
    export_downstream_dataset(reconstruction, prepared, output, sky_dir=sky)
    manifest = json.loads((output / "manifest.json").read_text())
    path = output / manifest["images"][0]["sky_mask_path"]
    if defect == "missing":
        path.unlink()
    elif defect == "symlink":
        parent = output / "skymasks" / "camera1"
        moved = tmp_path / "external_sky"
        parent.rename(moved)
        parent.symlink_to(moved, target_is_directory=True)
    else:
        assert cv2.imwrite(str(path), np.full((32, 32), 127 if defect == "nonbinary" else 0, np.uint8))
    error = {"changed": "checksum", "missing": "Unreadable", "nonbinary": "binary", "symlink": "symlink"}[defect]
    with pytest.raises(ValueError, match=error):
        validate_downstream_dataset(output)
    converted = tmp_path / "fastgs"
    with pytest.raises(ValueError, match=error):
        convert_downstream_for_fastgs(output, converted)
    assert not converted.exists()
    assert not list(tmp_path.glob(".fastgs_*"))


def test_sky_provenance_and_mask_bytes_participate_in_export_cache_identity(tmp_path):
    prepared, reconstruction = dataset(tmp_path)
    sky = sky_masks(prepared, tmp_path / "native_sky")
    output = tmp_path / "downstream"
    export_downstream_dataset(reconstruction, prepared, output, sky_dir=sky, sky_fingerprint="sky-a")
    for options in ({}, {"sky_dir": sky, "sky_fingerprint": "sky-b"}):
        with pytest.raises(ValueError, match="dataset differs"):
            export_downstream_dataset(reconstruction, prepared, output, **options)
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["sky_masks"]["fingerprint"] = "tampered"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="manifest identity"):
        validate_downstream_dataset(output)
    manifest["sky_masks"]["fingerprint"] = "sky-a"
    manifest_path.write_text(json.dumps(manifest))
    path = next(sky.rglob("*.png"))
    assert cv2.imwrite(str(path), np.zeros((32, 32), np.uint8))
    with pytest.raises(ValueError, match="dataset differs"):
        export_downstream_dataset(reconstruction, prepared, output, sky_dir=sky, sky_fingerprint="sky-a")


def test_fastgs_conversion_checks_copied_sky_bytes_and_cleans_partial_output(tmp_path, monkeypatch):
    prepared, reconstruction = dataset(tmp_path)
    sky = sky_masks(prepared, tmp_path / "native_sky")
    source = tmp_path / "downstream"
    export_downstream_dataset(reconstruction, prepared, source, sky_dir=sky)
    copy = shutil.copy2

    def corrupt_sky(src, dst):
        result = copy(src, dst)
        if Path(dst).parent.name == "skymasks":
            assert cv2.imwrite(str(dst), np.zeros((32, 32), np.uint8))
        return result

    monkeypatch.setattr(shutil, "copy2", corrupt_sky)
    output = tmp_path / "fastgs"
    with pytest.raises(ValueError, match="sky mask checksum"):
        convert_downstream_for_fastgs(source, output)
    assert not output.exists()
    assert not list(tmp_path.glob(".fastgs_*"))


@pytest.mark.parametrize("defer_export", [False, True])
def test_cached_refinement_can_defer_export_until_sky_is_ready(tmp_path, monkeypatch, defer_export):
    from ffba.dualfisheye import reconstruction as refinement

    prepared, scene = dataset(tmp_path)
    matching, output = tmp_path / "matching", tmp_path / "reconstruction"
    matching.mkdir()
    (matching / "active_images.json").write_text(
        json.dumps(json.loads((prepared / "prepared_manifest.json").read_text())["images"])
    )
    np.savez(matching / "active_initialization.npz", cached=True)
    (matching / "database_sift.db").write_bytes(b"cached model avoids opening the database")
    model = output / "sparse"
    model.mkdir(parents=True)
    scene.write_binary(str(model))
    (output / "refinement_report.json").write_text(json.dumps({"final_observations": {"count": 2}}))
    monkeypatch.setattr("ffba.runtime._ensure_gluemap_imports", lambda: None)
    monkeypatch.setattr(refinement, "bundle_adjust_rig", lambda *a, **k: pytest.fail("Cached model must skip BAE"))
    options = {"export_downstream": False} if defer_export else {}
    loaded, report = refinement.refine_rig_database(matching, prepared, output, **options)
    assert loaded.num_images() == scene.num_images()
    assert (output / "downstream").exists() is not defer_export
    assert ("downstream_dataset" in report) is not defer_export
    if defer_export:
        sky = sky_masks(prepared, tmp_path / "native_sky")
        exported = export_downstream_dataset(loaded, prepared, output / "downstream", sky_dir=sky)
        assert exported["num_sky_masks_verified"] == 20
