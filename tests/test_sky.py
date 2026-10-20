import json
import os
import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from ffba import sky


@pytest.fixture
def local_runtime(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"model_name": "da3nested-giant-large"}))
    header = json.dumps({"__metadata__": {"purpose": "CPU fake-model fixture"}}).encode()
    (model / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header)
    source = tmp_path / "sdk"
    package = source / "depth_anything_3"
    package.mkdir(parents=True)
    (package / "api.py").write_text("# fixture source; never imported\n")
    return model, source


def fake_api(monkeypatch):
    calls = []

    class Runtime:
        def __init__(self):
            self.model = SimpleNamespace(da3_metric=self.metric)

        def to(self, device):
            calls.append(("to", device))
            return self

        def eval(self):
            return self

        def _preprocess_inputs(self, images, **kwargs):
            calls.append(("preprocess", images[0].copy(), kwargs))
            return torch.zeros(1, 3, 14, 28), None, None

        def _prepare_model_inputs(self, images, _extrinsics, _intrinsics):
            return images[None].float(), None, None

        def metric(self, images):
            assert images.shape == (1, 1, 3, 14, 28)
            assert not torch.is_grad_enabled()
            calls.append(("metric",))
            # ReLU-like scores are not probabilities: no additional sigmoid.
            return {"sky": torch.tensor([[[[0., .49], [.5, 1.2]]]])}

    def load(*args, **kwargs):
        calls.append(("load", args, kwargs))
        return Runtime()

    monkeypatch.setattr(sky.DA3SkySegmenter, "_import_da3", lambda _self: SimpleNamespace(from_pretrained=load))
    return calls


def test_backend_is_lazy_preserves_original_size_and_thresholds_native_scores(local_runtime, monkeypatch):
    calls = fake_api(monkeypatch)
    model, source = local_runtime
    segmenter = sky.DA3SkySegmenter(model, source, "cpu", process_res=28, threshold=.5)
    identity = segmenter.model_identity()
    configuration = segmenter.configuration
    assert not calls and identity["sdk_package"] == str(source / "depth_anything_3")
    assert configuration["model_identity"] == identity
    identity["model_name"] = "outside mutation"
    assert segmenter.model_identity()["model_name"] != "outside mutation"
    rgb = np.full((6, 10, 3), (255, 12, 0), np.uint8)
    result = segmenter(rgb)
    expected = cv2.resize(np.array([[0, 0], [255, 255]], np.uint8), (10, 6), interpolation=cv2.INTER_NEAREST)
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(segmenter(rgb), expected)
    assert sum(call[0] == "load" for call in calls) == 1
    preprocess = next(call for call in calls if call[0] == "preprocess")
    np.testing.assert_array_equal(preprocess[1], rgb)
    assert preprocess[2] == {"process_res": 28, "process_res_method": "upper_bound_resize"}
    load = next(call for call in calls if call[0] == "load")
    assert load[2] == {"local_files_only": True}
    segmenter.close()
    assert segmenter._model is None and segmenter._torch is None
    segmenter.close()
    with pytest.raises(RuntimeError, match="closed"):
        segmenter(rgb)


def test_real_da3_preprocessing_with_fake_cpu_metric_network(local_runtime, monkeypatch):
    api = pytest.importorskip("depth_anything_3.api")
    from depth_anything_3.utils.io.input_processor import InputProcessor

    observed = []

    class Metric(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_parameter("marker", torch.nn.Parameter(torch.zeros(1)))

        def forward(self, images):
            observed.append(images.clone())
            return {"sky": torch.full((1, 1, *images.shape[-2:]), .5)}

    runtime = api.DepthAnything3.__new__(api.DepthAnything3)
    torch.nn.Module.__init__(runtime)
    runtime.model = Metric()
    runtime.device = None
    runtime.input_processor = InputProcessor()
    monkeypatch.setattr(sky.DA3SkySegmenter, "_import_da3", lambda _self: SimpleNamespace(from_pretrained=lambda *_a, **_k: runtime))
    model, source = local_runtime
    segmenter = sky.DA3SkySegmenter(model, source, "cpu", process_res=28)
    rgb = np.full((14, 28, 3), (255, 0, 0), np.uint8)
    try:
        mask = segmenter(rgb)
    finally:
        segmenter.close()
    assert mask.shape == (14, 28) and np.all(mask == 255)
    assert observed[0].shape == (1, 1, 3, 14, 28)
    expected = (np.array([1., 0., 0.]) - [.485, .456, .406]) / [.229, .224, .225]
    np.testing.assert_allclose(observed[0][0, 0, :, 4, 8], expected, atol=1e-6)


def test_installed_namespace_sdk_and_preflight_do_not_import_or_load_da3(local_runtime, monkeypatch):
    model, source = local_runtime
    namespace = SimpleNamespace(origin=None, submodule_search_locations=[str(source / "depth_anything_3")])
    monkeypatch.setattr(sky.importlib.util, "find_spec", lambda _name: namespace)
    monkeypatch.setattr(sky.importlib, "import_module", lambda *_a: pytest.fail("Preflight imported a model API"))
    result = sky.validate_sky_runtime(model, device="cpu")
    assert result["sdk_package"] == str(source / "depth_anything_3")
    assert sky.DA3SkySegmenter(model, device="cpu").model_identity()["weights_sha256"]


def test_optional_backend_module_does_not_import_torch_or_da3_when_disabled():
    code = """
import builtins
real = builtins.__import__
def guarded(name, *args, **kwargs):
    if name == 'torch' or name.startswith('torch.') or name == 'depth_anything_3' or name.startswith('depth_anything_3.'):
        raise AssertionError('Optional sky dependency imported while disabled: ' + name)
    return real(name, *args, **kwargs)
builtins.__import__ = guarded
import ffba.sky
"""
    subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1], check=True)


def test_sky_runtime_rejects_missing_sdk_and_invalid_weights(local_runtime, monkeypatch):
    model, source = local_runtime
    monkeypatch.setattr(sky.importlib.util, "find_spec", lambda _name: None)
    with pytest.raises(ModuleNotFoundError, match="requirements-sky.txt"):
        sky.validate_sky_runtime(model, device="cpu")
    (model / "model.safetensors").write_bytes(b"not a checkpoint")
    with pytest.raises(ValueError, match="safetensors header"):
        sky.validate_sky_runtime(model, source, device="cpu")


@pytest.mark.parametrize("kwargs", [{"process_res": 0}, {"process_res": True}, {"threshold": float("nan")}, {"threshold": True}, {"device": "mps"}])
def test_sky_numeric_and_device_validation_precedes_loading(local_runtime, kwargs):
    model, source = local_runtime
    with pytest.raises(ValueError):
        sky.DA3SkySegmenter(model, source, **kwargs)


@pytest.fixture
def fake_image_segmenter(monkeypatch):
    calls, closed = [], []

    class Segmenter:
        def __init__(self, _model, _source, device, process_res, threshold):
            self.configuration = {"device": device, "process_res": process_res, "threshold": threshold}

        def __call__(self, image):
            calls.append(image.copy())
            return np.where(image[..., 0] >= 128, 255, 0).astype(np.uint8)

        def close(self):
            closed.append(True)

    monkeypatch.setattr(sky, "DA3SkySegmenter", Segmenter)
    return calls, closed


def test_image_masks_preserve_names_rgb_polarity_and_cache_exact_source_bytes(tmp_path, fake_image_segmenter):
    calls, closed = fake_image_segmenter
    images, output = tmp_path / "images", tmp_path / "skymasks"
    (images / "nested").mkdir(parents=True)
    source = images / "nested" / "frame.png"
    bgr = np.zeros((14, 20, 3), np.uint8)
    bgr[:, 10:, 2] = 255
    cv2.imwrite(str(source), bgr)
    original_stat = source.stat()
    first = sky.generate_image_sky_masks(images, ["nested/frame.png"], output, model_dir="unused", device="cpu")
    assert first["num_generated"] == 1 and first["mask_dir"] == str(output)
    np.testing.assert_array_equal(calls[0][..., 0], bgr[..., 2])
    mask = cv2.imread(str(output / "nested/frame.png"), 0)
    assert mask.shape == bgr.shape[:2] and not mask[:, :10].any() and np.all(mask[:, 10:] == 255)
    second = sky.generate_image_sky_masks(images, ["nested/frame.png"], output, model_dir="unused", device="cpu")
    assert second["num_cached"] == 1 and len(calls) == 1
    bgr[:, :, 2] = 255
    cv2.imwrite(str(source), bgr)
    os.utime(source, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
    third = sky.generate_image_sky_masks(images, ["nested/frame.png"], output, model_dir="unused", device="cpu")
    assert third["num_generated"] == 1 and len(calls) == 2
    assert third["images"][0]["source_sha256"] != first["images"][0]["source_sha256"]
    assert len(closed) == 3


def test_changed_segmentation_configuration_or_mask_bytes_invalidates_cache(tmp_path, fake_image_segmenter):
    calls, _closed = fake_image_segmenter
    images, output = tmp_path / "images", tmp_path / "sky"
    images.mkdir()
    cv2.imwrite(str(images / "a.jpg"), np.zeros((8, 8, 3), np.uint8))
    args = (images, ["a.jpg"], output)
    sky.generate_image_sky_masks(*args, model_dir="unused", device="cpu")
    cv2.imwrite(str(output / "a.png"), np.full((8, 8), 255, np.uint8))
    sky.generate_image_sky_masks(*args, model_dir="unused", device="cpu")
    sky.generate_image_sky_masks(*args, model_dir="unused", device="cpu", threshold=.7)
    assert len(calls) == 3


def test_image_sky_rejects_name_collisions_and_source_overwrite(tmp_path):
    with pytest.raises(ValueError, match="separate"):
        sky.generate_image_sky_masks(tmp_path, ["a.png"], tmp_path, model_dir="unused")
    for names in (["../a.png"], ["a.jpg", "a.png"], []):
        with pytest.raises(ValueError, match="relative|unique|nonempty"):
            sky.generate_image_sky_masks(tmp_path / "images", names, tmp_path / "sky", model_dir="unused")


def test_image_sky_closes_backend_after_image_failure(tmp_path, fake_image_segmenter):
    _calls, closed = fake_image_segmenter
    images = tmp_path / "images"
    images.mkdir()
    (images / "invalid.png").write_bytes(b"not an image")
    with pytest.raises(ValueError, match="Cannot read"):
        sky.generate_image_sky_masks(images, ["invalid.png"], tmp_path / "sky", model_dir="unused", device="cpu")
    assert len(closed) == 1
