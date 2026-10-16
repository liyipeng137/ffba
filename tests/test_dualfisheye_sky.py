import hashlib
import json
import sys
from pathlib import Path
from typing import ClassVar

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ffba.dualfisheye.geometry import FisheyeCalibration, build_projection_maps
from ffba.dualfisheye.sky import (
    _fitted_lens_rotation,
    _validate_prepared_binding,
    build_erp_maps,
    build_source_erp_maps,
    detect_upright_sky,
    erp_mask_to_source,
    generate_sky_masks,
    load_cloud_sky_helper,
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
    with pytest.raises(ValueError, match="sky helper is missing"):
        load_cloud_sky_helper(tmp_path / "missing.py")


def test_cloud_helper_is_imported_without_loading_models(tmp_path):
    helper = tmp_path / "helper.py"
    helper.write_text("\n".join(f"def {name}(*args): return None" for name in (
        "_load_sky_model", "_detect_sky_mask", "_largest_sky_component",
        "_sky_component_direction", "_rotation_between_vectors", "_rotate_equirect",
    )))
    assert callable(load_cloud_sky_helper(helper)._detect_sky_mask)


def test_empty_sky_skips_second_detection_pass():
    class Helper:
        @staticmethod
        def _detect_sky_mask(*_args):
            return np.zeros((8, 16), np.uint8)

        @staticmethod
        def _largest_sky_component(_mask):
            return None, None

    mask, stats = detect_upright_sky(Helper, None, np.zeros((8, 16, 3), np.uint8))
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
    class Helper:
        calls: ClassVar[list] = []

        @classmethod
        def _detect_sky_mask(cls, _model, image, *_args):
            cls.calls.append(image.copy())
            mask = np.zeros((8, 16), np.uint8)
            mask[4:] = 255 if len(cls.calls) == 1 else 0
            mask[:4] = 0 if len(cls.calls) == 1 else 255
            return mask

        @staticmethod
        def _largest_sky_component(mask):
            return mask.astype(bool), (8, 6)

        @staticmethod
        def _sky_component_direction(_component):
            return np.array([0, -1, 0])

        @staticmethod
        def _rotation_between_vectors(_source, _destination):
            return np.diag([-1, -1, 1])

    image = np.arange(8 * 16 * 3, dtype=np.uint16).astype(np.uint8).reshape(8, 16, 3)
    mask, stats = detect_upright_sky(Helper, None, image)
    assert stats["upright_second_pass"]
    assert len(Helper.calls) == 2
    np.testing.assert_array_equal(Helper.calls[0], image)
    np.testing.assert_array_equal(Helper.calls[1], image[::-1, ::-1])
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
