import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ffba.dualfisheye.geometry import FisheyeCalibration, build_projection_maps
from ffba.dualfisheye import sky as sky_module
from ffba.dualfisheye.sky import (
    _fitted_lens_rotation,
    _validate_prepared_binding,
    build_erp_maps,
    build_source_erp_maps,
    detect_upright_sky,
    erp_mask_to_source,
    generate_sky_masks,
    generate_prepared_sky_masks,
    rotate_erp,
    source_mask_to_views,
    stitch_erp,
)


def test_erp_backprojection_preserves_sky_hemisphere_for_both_lenses():
    calibration = FisheyeCalibration(65, 65, 32, 32, 31, 200)
    erp = np.zeros((128, 256), np.uint8)
    erp[:64] = 255  # ERP's upper half is sky.
    for lens in (0, 1):
        mapping = build_source_erp_maps(calibration, lens, 256, row_chunk=7)
        source = erp_mask_to_source(erp, mapping)
        assert source[20, 32] == 255
        assert source[44, 32] == 0
        views = source_mask_to_views(source, build_projection_maps(calibration, 65, 90))
        assert views["center"][20, 32] == 255
        assert views["center"][44, 32] == 0
        assert views["up"].mean() > views["down"].mean()
        assert all(set(np.unique(mask)) <= {0, 255} for mask in views.values())


def test_pinhole_sky_never_escapes_projection_support():
    calibration = FisheyeCalibration(65, 65, 32, 32, 25, 180)
    source = np.full((65, 65), 255, np.uint8)
    maps = build_projection_maps(calibration, 65, 110)
    views = source_mask_to_views(source, maps)
    for name, sky in views.items():
        np.testing.assert_array_equal(sky > 127, maps[name][2])


def test_exact_erp_stitch_places_front_and_back_in_expected_longitudes():
    calibration = FisheyeCalibration(65, 65, 32, 32, 31, 200)
    front = np.full((65, 65, 3), (255, 0, 0), np.uint8)
    back = np.full((65, 65, 3), (0, 255, 0), np.uint8)
    erp = stitch_erp([front, back], build_erp_maps([calibration] * 2, 256))
    np.testing.assert_array_equal(erp[64, 128], (255, 0, 0))
    np.testing.assert_array_equal(erp[64, 0], (0, 255, 0))


def test_sky_options_fail_before_loading_files_or_gpu(tmp_path):
    for kwargs in ({"eq_width": 31}, {"process_res": 0}, {"threshold": 2}, {"max_captures": -1}):
        with pytest.raises(ValueError):
            generate_sky_masks(tmp_path, tmp_path, tmp_path, **kwargs)


def test_empty_sky_skips_second_detection_pass():
    mask, stats = detect_upright_sky(lambda image: np.zeros(image.shape[:2], np.uint8), np.zeros((8, 16, 3), np.uint8))
    assert not stats["upright_second_pass"]
    assert not mask.any()


@pytest.mark.parametrize("interpolation", [cv2.INTER_NEAREST, cv2.INTER_LINEAR])
def test_identity_erp_rotation_preserves_every_pixel(interpolation):
    rng = np.random.default_rng(42)
    image = rng.integers(0, 256, size=(32, 64, 3), dtype=np.uint8)
    np.testing.assert_array_equal(rotate_erp(image, np.eye(3), interpolation), image)


def test_known_erp_rotations_and_mask_roundtrips_preserve_pixel_centers():
    mask = np.zeros((32, 64), np.uint8)
    mask[3:15, 9:22] = 255
    mask[17:29, 47:58] = 255
    yaw_90 = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    pitch_180 = np.diag([1, -1, -1])
    for rotation, expected in (
        (yaw_90, np.roll(mask, 16, axis=1)),
        (pitch_180, np.roll(mask[::-1, ::-1], 32, axis=1)),
    ):
        rotated = rotate_erp(mask, rotation, cv2.INTER_NEAREST)
        np.testing.assert_array_equal(rotated, expected)
        np.testing.assert_array_equal(rotate_erp(rotated, rotation.T, cv2.INTER_NEAREST), mask)


def test_upright_pass_restores_erp_coordinates_without_pixel_shift():
    class Segmenter:
        def __init__(self):
            self.calls = []

        def __call__(self, image):
            self.calls.append(image.copy())
            mask = np.zeros((8, 16), np.uint8)
            mask[4:] = 255 if len(self.calls) == 1 else 0
            mask[:4] = 0 if len(self.calls) == 1 else 255
            return mask

    image = np.arange(8 * 16 * 3, dtype=np.uint16).astype(np.uint8).reshape(8, 16, 3)
    segmenter = Segmenter()
    mask, stats = detect_upright_sky(segmenter, image)
    assert stats["upright_second_pass"]
    assert len(segmenter.calls) == 2
    np.testing.assert_array_equal(segmenter.calls[0], image)
    np.testing.assert_array_equal(segmenter.calls[1], image[::-1, ::-1])
    np.testing.assert_array_equal(mask[:4], 0)
    np.testing.assert_array_equal(mask[4:], 255)


def test_prepared_binding_uses_new_converter_fingerprint(tmp_path):
    manifest = {"fingerprint": "dataset-a"}
    _validate_prepared_binding(tmp_path, manifest, {"prepared_fingerprint": "dataset-a"})
    with pytest.raises(ValueError, match="different prepared dataset"):
        _validate_prepared_binding(tmp_path, manifest, {"prepared_fingerprint": "dataset-b"})


def test_prepared_binding_reads_legacy_export_and_checks_its_identity(tmp_path):
    original = tmp_path / "export"
    original.mkdir()
    source_manifest = original / "manifest.json"
    source_manifest.write_text(json.dumps({"prepared_fingerprint": "dataset-a", "identity_sha256": "export-a"}))
    conversion = {"source": str(original), "source_identity_sha256": "export-a"}
    _validate_prepared_binding(tmp_path, {"fingerprint": "dataset-a"}, conversion)
    with pytest.raises(ValueError, match="different prepared dataset"):
        _validate_prepared_binding(tmp_path, {"fingerprint": "dataset-b"}, conversion)
    conversion["source_identity_sha256"] = "export-b"
    with pytest.raises(ValueError, match="identity has changed"):
        _validate_prepared_binding(tmp_path, {"fingerprint": "dataset-a"}, conversion)


def test_prepared_binding_accepts_portable_legacy_conversion_only_with_matching_media_and_K(tmp_path):
    image = tmp_path / "image.png"
    image.write_bytes(b"prepared view pixel content")
    identity = {"capture_index": 0, "lens_index": 0, "view_name": "center"}
    manifest = {"fingerprint": "dataset-a", "work_size": 32, "work_intrinsics": np.eye(3).tolist(),
                "images": [{**identity, "path": image.name}]}
    record = {**identity, "width": 32, "height": 32, "intrinsics": np.eye(3).tolist(),
              "image_path_sha256": hashlib.sha256(image.read_bytes()).hexdigest()}
    conversion = {"source": str(tmp_path / "removed_original_export"), "images": [record]}
    _validate_prepared_binding(tmp_path, manifest, conversion)
    record["width"] = 64
    with pytest.raises(ValueError, match="dimensions/intrinsics"):
        _validate_prepared_binding(tmp_path, manifest, conversion)
    record["width"] = 32
    image.write_bytes(b"other dataset with identical capture/lens/view ordinals")
    with pytest.raises(ValueError, match="pixels disagree"):
        _validate_prepared_binding(tmp_path, manifest, conversion)


def test_erp_inverse_respects_fitted_relative_roll():
    calibration = FisheyeCalibration(65, 65, 32, 32, 31, 200)
    rotation = np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]])
    erp = np.zeros((128, 256), np.uint8)
    erp[:64] = 255
    mapping = build_source_erp_maps(calibration, 1, 256, back_from_front_rotation=rotation)
    source = erp_mask_to_source(erp, mapping)
    # Relative roll moves world-up from source-image top to source-image right.
    assert source[32, 44] == 255
    assert source[32, 20] == 0


def test_final_rig_rotation_is_read_from_synchronized_center_poses(tmp_path):
    from ffba.dualfisheye.scene import build_rig_reconstruction

    records = []
    for capture in (0, 1):
        for lens in (0, 1):
            for view_index, view in enumerate(("center", "left", "right", "up", "down")):
                records.append({
                    "capture_index": capture, "lens_index": lens, "view_name": view,
                    "sensor_id": lens * 5 + view_index + 1,
                    "image_id": len(records) + 1,
                    "image_name": f"frame_{capture}_cam{lens + 1}_{view}.jpg",
                })
    back = np.eye(4)
    back[:3, :3] = [[0, -1, 0], [-1, 0, 0], [0, 0, -1]]
    back[:3, 3] = [0.02, 0, -0.01]
    rig_poses = np.repeat(np.eye(4)[None], 2, axis=0)
    rig_poses[1, :3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
    scene = build_rig_reconstruction(records, [0, 1], rig_poses, back, [[32, 0, 32], [0, 32, 32], [0, 0, 1]], 64)
    model = tmp_path / "sparse" / "0"
    model.mkdir(parents=True)
    scene.write_binary(str(model))
    actual = _fitted_lens_rotation(tmp_path, {"images": records, "model_path": "sparse/0"})
    np.testing.assert_allclose(actual, back[:3, :3], atol=1e-10)


@pytest.fixture
def prepared_sky_fixture(tmp_path, monkeypatch):
    from ffba.dualfisheye.preparation import prepare_dataset

    raw, prepared, output = tmp_path / "raw", tmp_path / "prepared", tmp_path / "sky"
    for lens, color in ((1, (10, 20, 200)), (2, (50, 210, 90))):
        directory = raw / f"camera{lens}"
        directory.mkdir(parents=True)
        for capture in range(2):
            assert cv2.imwrite(str(directory / f"capture_{capture}.png"), np.full((65, 65, 3), color, np.uint8))
    calibration = FisheyeCalibration(65, 65, 32, 32, 30, 200)
    manifest = prepare_dataset(raw, prepared, size=32, calibrations=[calibration] * 2)

    class FakeSegmenter:
        instances = []

        def __init__(self, model_dir, source_dir="", device="cuda", process_res=960, threshold=0.5):
            self.configuration = {"model_dir": str(model_dir), "source_dir": str(source_dir), "device": device,
                                  "process_res": process_res, "threshold": threshold}
            self.calls, self.closed = [], False
            self.instances.append(self)

        def model_identity(self):
            return {"weights": "fake-version-a"}

        def __call__(self, image):
            self.calls.append(image.copy())
            mask = np.zeros(image.shape[:2], np.uint8)
            mask[:image.shape[0] // 2] = 255
            return mask

        def close(self):
            self.closed = True

    monkeypatch.setattr(sky_module, "DA3SkySegmenter", FakeSegmenter)
    return prepared, output, manifest, FakeSegmenter, calibration


def test_native_sky_preserves_paths_rgb_geometry_and_existing_feature_masks(prepared_sky_fixture):
    prepared, output, manifest, segmenter_class, calibration = prepared_sky_fixture
    original_valid = {record["mask_path"]: (prepared / record["mask_path"]).read_bytes() for record in manifest["images"]}
    report = generate_prepared_sky_masks(prepared, output, np.diag([-1, 1, -1]), eq_width=64, device="cpu")
    assert report["status"] == "complete" and report["num_view_masks_validated"] == 20
    assert report["num_inferred_captures"] == 2 and report["num_cached_captures"] == 0
    segmenter = segmenter_class.instances[0]
    assert len(segmenter.calls) == 2 and segmenter.closed
    np.testing.assert_array_equal(segmenter.calls[0][16, 32], [200, 20, 10])
    root = Path(report["view_masks"])
    assert len(list(root.rglob("*.png"))) == 20
    maps = build_projection_maps(calibration, 32, 110)
    for record in manifest["images"]:
        path = root / Path(record["image_name"]).with_suffix(".png")
        mask = cv2.imread(str(path), 0)
        assert mask.shape == (32, 32) and set(np.unique(mask)) <= {0, 255}
        assert not np.any((mask > 127) & ~maps[record["view_name"]][2])
        assert (prepared / record["mask_path"]).read_bytes() == original_valid[record["mask_path"]]
    assert (root / "camera1/center/capture_000000.png").is_file()
    assert (root / "camera2/center/capture_000000.png").is_file()
    center = cv2.imread(str(root / "camera1/center/capture_000000.png"), 0)
    assert center[8, 16] == 255 and center[24, 16] == 0
    assert Path(report["preview"]).is_file()


def test_native_sky_cache_skips_inference_and_inverse_maps_and_repairs_corrupt_capture(prepared_sky_fixture, monkeypatch):
    prepared, output, _, segmenter_class, _ = prepared_sky_fixture
    rotation = np.diag([-1, 1, -1])
    first = generate_prepared_sky_masks(prepared, output, rotation, eq_width=64)
    mask = Path(first["view_masks"]) / "camera1/center/capture_000000.png"
    original = mask.read_bytes()

    def forbidden(*args, **kwargs):
        raise AssertionError("Fully cached sky masks must not build expensive inverse/ERP maps")

    with monkeypatch.context() as context:
        context.setattr(sky_module, "build_source_erp_maps", forbidden)
        context.setattr(sky_module, "build_erp_maps", forbidden)
        context.setattr(sky_module, "build_projection_maps", forbidden)
        cached = generate_prepared_sky_masks(prepared, output, rotation, eq_width=64)
    assert cached["num_cached_captures"] == 2 and not segmenter_class.instances[-1].calls
    mask.write_bytes(b"truncated output")
    repaired = generate_prepared_sky_masks(prepared, output, rotation, eq_width=64)
    assert repaired["num_cached_captures"] == 1 and repaired["num_inferred_captures"] == 1
    assert len(segmenter_class.instances[-1].calls) == 1 and mask.read_bytes() == original


def test_native_sky_subset_can_extend_without_repeating_captures(prepared_sky_fixture):
    prepared, output, _, segmenter_class, _ = prepared_sky_fixture
    first = generate_prepared_sky_masks(prepared, output, np.diag([-1, 1, -1]), eq_width=64, capture_indices=[1])
    assert first["status"] == "sample_complete" and first["capture_indices"] == [1]
    complete = generate_prepared_sky_masks(prepared, output, np.diag([-1, 1, -1]), eq_width=64)
    assert complete["fingerprint"] == first["fingerprint"]
    assert complete["num_cached_captures"] == complete["num_inferred_captures"] == 1
    assert [len(instance.calls) for instance in segmenter_class.instances] == [1, 1]


@pytest.mark.parametrize("change", ["threshold", "rotation", "prepared", "model"])
def test_native_sky_cache_binds_model_options_rotation_and_preparation(prepared_sky_fixture, change, monkeypatch):
    prepared, output, manifest, segmenter_class, _ = prepared_sky_fixture
    rotation = np.diag([-1, 1, -1])
    generate_prepared_sky_masks(prepared, output, rotation, eq_width=64)
    options = {"eq_width": 64}
    if change == "threshold":
        options["threshold"] = 0.6
    elif change == "rotation":
        rotation = np.diag([1, -1, -1])
    elif change == "prepared":
        manifest["fingerprint"] = "different-source-calibration"
        (prepared / "prepared_manifest.json").write_text(json.dumps(manifest))
    else:
        monkeypatch.setattr(segmenter_class, "model_identity", lambda self: {"weights": "fake-version-b"})
    with pytest.raises(ValueError, match="Sky configuration changed"):
        generate_prepared_sky_masks(prepared, output, rotation, **options)
    assert not segmenter_class.instances[-1].calls


def test_native_sky_checks_changed_source_even_when_masks_are_cached(prepared_sky_fixture):
    prepared, output, manifest, segmenter_class, _ = prepared_sky_fixture
    generate_prepared_sky_masks(prepared, output, np.diag([-1, 1, -1]), eq_width=64)
    source = Path(manifest["captures"][0]["source_paths"][0])
    source.write_bytes(source.read_bytes() + b"changed source")
    with pytest.raises(ValueError, match="Source image changed since preparation"):
        generate_prepared_sky_masks(prepared, output, np.diag([-1, 1, -1]), eq_width=64)
    assert not segmenter_class.instances[-1].calls and segmenter_class.instances[-1].closed


def test_native_sky_closes_backend_on_inference_failure(prepared_sky_fixture, monkeypatch):
    prepared, output, _, segmenter_class, _ = prepared_sky_fixture

    def failed(_self, _image):
        raise RuntimeError("synthetic inference failure")

    monkeypatch.setattr(segmenter_class, "__call__", failed)
    with pytest.raises(RuntimeError, match="synthetic inference failure"):
        generate_prepared_sky_masks(prepared, output, np.diag([-1, 1, -1]), eq_width=64)
    assert segmenter_class.instances[-1].closed


@pytest.mark.parametrize("name", ["../escape.jpg", "/absolute.jpg", "camera1/center/capture_000000.png"])
def test_native_sky_rejects_unsafe_or_colliding_mask_names_before_backend(prepared_sky_fixture, name):
    prepared, output, manifest, segmenter_class, _ = prepared_sky_fixture
    manifest["images"][1]["image_name"] = name
    (prepared / "prepared_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Unsafe|collide"):
        generate_prepared_sky_masks(prepared, output, np.diag([-1, 1, -1]), eq_width=64)
    assert not segmenter_class.instances


def test_native_sky_rejects_unknown_capture_before_constructing_backend(prepared_sky_fixture):
    prepared, output, _, segmenter_class, _ = prepared_sky_fixture
    with pytest.raises(ValueError, match="existing prepared captures"):
        generate_prepared_sky_masks(prepared, output, np.diag([-1, 1, -1]), capture_indices=[9])
    assert segmenter_class.instances == []


def test_converted_sky_wrapper_reuses_native_masks_and_ignores_cloud_helper(prepared_sky_fixture, monkeypatch, tmp_path):
    prepared, output, manifest, segmenter_class, _ = prepared_sky_fixture
    sfm = tmp_path / "converted"
    sfm.mkdir()
    records = [{**record, "image_name": f"frame_{index:06d}.jpg"} for index, record in enumerate(manifest["images"])]
    conversion = {"prepared_fingerprint": manifest["fingerprint"], "source_identity_sha256": "converted-a", "images": records}
    (sfm / "conversion_manifest.json").write_text(json.dumps(conversion))
    monkeypatch.setattr(sky_module, "_fitted_lens_rotation", lambda *_args: np.diag([-1, 1, -1]))
    with pytest.warns(DeprecationWarning, match="ignored"):
        report = generate_sky_masks(prepared, sfm, output, helper_path=tmp_path / "nonexistent_cloud.py", eq_width=64)
    assert len(list((sfm / "skymasks").glob("*.png"))) == 20
    native = Path(report["native_view_masks"])
    for index, record in enumerate(manifest["images"]):
        assert (sfm / f"skymasks/frame_{index:06d}.png").read_bytes() == (native / Path(record["image_name"]).with_suffix(".png")).read_bytes()
    generate_sky_masks(prepared, sfm, output, eq_width=64)
    assert not segmenter_class.instances[-1].calls
