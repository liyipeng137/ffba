from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from ffba import sky


def _session(score):
    class Session:
        def get_inputs(self):
            return [SimpleNamespace(name="input")]

        def get_outputs(self):
            return [SimpleNamespace(name="score")]

        def run(self, _names, feeds):
            assert feeds["input"].shape == (1, 3, sky.INPUT_SIZE, sky.INPUT_SIZE)
            return [score]

    return Session()


def test_segmenter_marks_high_scores_and_keeps_image_size(tmp_path, monkeypatch):
    model = tmp_path / "skyseg.onnx"
    model.write_bytes(b"onnx")
    score = np.zeros((1, 1, sky.INPUT_SIZE, sky.INPUT_SIZE), np.float32)
    score[:, :, : sky.INPUT_SIZE // 2, :] = 1
    monkeypatch.setattr(sky, "_inference_session", lambda *_a, **_k: (_session(score), "CPUExecutionProvider"))
    segmenter = sky.SkySegmenter(model, device="cpu", threshold=0.5)
    mask = segmenter(np.zeros((40, 80, 3), np.uint8))
    assert mask.shape == (40, 80) and set(np.unique(mask)) <= {0, 255}
    assert mask[:15].min() == 255 and mask[-5:].max() == 0
    segmenter.close()
    with pytest.raises(RuntimeError, match="closed"):
        segmenter(np.zeros((4, 4, 3), np.uint8))


def test_flat_score_does_not_become_sky(tmp_path, monkeypatch):
    model = tmp_path / "skyseg.onnx"
    model.write_bytes(b"onnx")
    score = np.zeros((1, 1, sky.INPUT_SIZE, sky.INPUT_SIZE), np.float32)
    monkeypatch.setattr(sky, "_inference_session", lambda *_a, **_k: (_session(score), "CPUExecutionProvider"))
    mask = sky.SkySegmenter(model, device="cpu")(np.zeros((8, 8, 3), np.uint8))
    assert mask.max() == 0


def test_generate_reuses_unchanged_masks(tmp_path, monkeypatch):
    model = tmp_path / "skyseg.onnx"
    model.write_bytes(b"onnx")
    calls = []
    score = np.ones((1, 1, sky.INPUT_SIZE, sky.INPUT_SIZE), np.float32)

    def load(*_a, **_k):
        calls.append(1)
        return _session(score), "CPUExecutionProvider"

    monkeypatch.setattr(sky, "_inference_session", load)
    images = tmp_path / "images"
    images.mkdir()
    Image.fromarray(np.zeros((6, 8, 3), np.uint8)).save(images / "frame.png")
    output = tmp_path / "skymasks"
    first = sky.generate_image_sky_masks(images, ["frame.png"], output, model_dir=model, device="cpu")
    second = sky.generate_image_sky_masks(images, ["frame.png"], output, model_dir=model, device="cpu")
    assert first["num_generated"] == 1 and second["num_cached"] == 1 and len(calls) == 1
    assert np.array(Image.open(output / "frame.png")).min() == 255


@pytest.mark.parametrize("kwargs", [{"threshold": float("nan")}, {"threshold": True}, {"device": "mps"}])
def test_segmenter_rejects_bad_options(tmp_path, kwargs):
    model = tmp_path / "skyseg.onnx"
    model.write_bytes(b"onnx")
    with pytest.raises(ValueError):
        sky.SkySegmenter(model, **kwargs)


def test_missing_model_fails_before_inference(tmp_path):
    with pytest.raises(ValueError, match="existing skyseg ONNX"):
        sky.validate_sky_runtime(tmp_path / "missing.onnx", device="cpu")
    with pytest.raises(ValueError, match="separate from the source"):
        sky.generate_image_sky_masks(tmp_path, ["a.png"], tmp_path, model_dir=tmp_path / "missing.onnx")
