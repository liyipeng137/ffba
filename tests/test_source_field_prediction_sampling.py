"""Sampling checks preserve integer-centre rays and avoid duplicate confidence."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/calibrate_dualfisheye_fields.py"
spec = importlib.util.spec_from_file_location("source_field_prediction_script", SCRIPT)
sampling = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sampling)


def test_network_resize_matches_half_pixel_resampling():
    K = np.array([[358.5, 0, 512], [0, 358.5, 512], [0, 0, 1]])
    scale = 0.3125
    network_K = sampling.network_intrinsics(K, {"scales": [scale, scale]})
    network_pixel = np.array([23.0, 275.0, 1.0])
    work_pixel = network_pixel.copy()
    work_pixel[:2] = (network_pixel[:2] + 0.5) / scale
    np.testing.assert_allclose(np.linalg.inv(network_K) @ network_pixel,
                               np.linalg.inv(K) @ work_pixel, atol=1e-12)
    assert network_K[0, 2] == 159.5


def test_crop_preprocessing_cannot_silently_reuse_resize_mapping():
    with pytest.raises(ValueError, match="pure-resize"):
        sampling.network_intrinsics(np.eye(3), {"scales": [1, 1], "crop_pad": [3, 0]})


def test_overlap_confidence_is_separate_per_lens_and_time():
    uv = np.array([[100, 100], [101, 101], [100, 100], [100, 100]])
    weights = sampling.overlap_weights(uv, [0, 0, 1, 0], [0, 0, 0, 1], 24)
    np.testing.assert_array_equal(weights, [0.5, 0.5, 1, 1])
    assert weights.sum() == 3


def test_sampling_detects_duplicate_capture_image_records():
    row = {"lens_index": 0, "view_name": "center", "capture_index": 7}
    with pytest.raises(ValueError, match="duplicate"):
        sampling.checked_records({"images": [row, row]}, 0, "center", [7])


def test_uniform_samples_stay_inside_network_grid_and_limit():
    pixels = sampling.uniform_pixels(320, 320, 1024)
    assert pixels.shape == (1024, 2)
    assert np.unique(pixels, axis=0).shape == pixels.shape
    assert pixels.min() == 1
    assert pixels.max() == 318
