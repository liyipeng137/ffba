"""Semantic masks and feature-valid masks stay separate and content-bound."""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import cv2
import numpy as np
import pytest

from ffba import masks


def image_file(root, name="nested/view.jpg", value=71, shape=(6, 8)):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), np.full((*shape, 3), value, np.uint8))
    return name


def mask_file(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), value)
    return path


@pytest.mark.parametrize("person_enabled,sky_enabled", [(False, False), (True, False), (False, True), (True, True)])
def test_semantic_switch_combinations_preserve_base_mask(tmp_path, monkeypatch, person_enabled, sky_enabled):
    source = tmp_path / "images"
    name = image_file(source)
    base = np.full((6, 8), 255, np.uint8)
    base[:, 0] = 0
    person = np.zeros_like(base)
    person[2:5, 2:4] = 255
    sky = np.zeros_like(base)
    sky[:3, :] = 255
    inputs = [mask_file(tmp_path / f"{label}.png", value) for label, value in
              (("base", base), ("person", person), ("sky", sky))]
    before = {path: path.read_bytes() for path in [source / name, *inputs]}

    def unexpected_decode(_path):
        raise AssertionError("Feature-mask composition needs only image headers")

    monkeypatch.setattr(masks, "_read_image", unexpected_decode)
    report = masks.combine_feature_masks(
        source, [name], tmp_path / "features", base_masks=[inputs[0]],
        person_masks=[inputs[1]] if person_enabled else None,
        sky_masks=[inputs[2]] if sky_enabled else None,
    )
    expected = base > 0
    if person_enabled:
        expected &= person == 0
    if sky_enabled:
        expected &= sky == 0
    output = Path(report["mask_paths"][0])
    assert output == tmp_path / "features" / (name + ".png")
    np.testing.assert_array_equal(masks.load_feature_mask(output, base.shape), expected)
    assert report["valid_pixel_counts"] == [int(expected.sum())]
    assert report["empty_indices"] == []
    assert all(path.read_bytes() == content for path, content in before.items())


def test_empty_masks_and_individual_none_entries_preserve_image_slots(tmp_path):
    source = tmp_path / "images"
    names = [image_file(source, name) for name in ("a.jpg", "b.jpg")]
    full = mask_file(tmp_path / "all_sky.png", np.full((6, 8), 255, np.uint8))
    report = masks.combine_feature_masks(source, names, tmp_path / "features", sky_masks=[full, None])
    assert report["empty_indices"] == [0]
    assert report["valid_pixel_counts"] == [0, 48]
    assert len(report["mask_paths"]) == 2
    assert not masks.load_feature_mask(report["mask_paths"][0], (6, 8)).any()


@pytest.mark.parametrize("bad", [np.zeros((6, 8, 3), np.uint8), np.zeros((6, 8), np.uint16),
                                np.full((6, 8), 1, np.uint8), np.zeros((5, 8), np.uint8)])
def test_masks_require_binary_single_channel_and_matching_shape(tmp_path, bad):
    path = mask_file(tmp_path / "bad.png", bad)
    with pytest.raises(ValueError, match="Mask must"):
        masks.load_feature_mask(path, (6, 8))


def test_points_valid_uses_floor_and_rejects_nonfinite_and_outside():
    valid = np.array([[True, False], [False, True]])
    points = np.array([[0.99, 0.99], [1, 0], [1.99, 1.99], [-0.001, 0], [2, 0],
                       [0, 2], [np.nan, 0], [0, np.inf]])
    np.testing.assert_array_equal(masks.points_valid(points, valid),
                                  [True, False, True, False, False, False, False, False])
    assert masks.points_valid(np.empty((0, 2)), valid).shape == (0,)


@pytest.mark.parametrize("change", ["image", "semantic", "fingerprint", "output"])
def test_feature_cache_checks_actual_contents_and_provenance(tmp_path, change):
    source = tmp_path / "images"
    name = image_file(source, "a.jpg")
    semantic = mask_file(tmp_path / "sky.png", np.zeros((6, 8), np.uint8))
    kwargs = {"sky_masks": [semantic], "source_fingerprints": {"sky": "v1"}}
    report = masks.combine_feature_masks(source, [name], tmp_path / "features", **kwargs)
    again = masks.combine_feature_masks(source, [name], tmp_path / "features", **kwargs)
    assert again["cached"] == 1 and again["generated"] == 0
    assert again["fingerprint"] == report["fingerprint"]
    if change == "image":
        original_stat = (source / name).stat()
        image_file(source, name, value=72)
        import os
        os.utime(source / name, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
    elif change == "semantic":
        mask_file(semantic, np.full((6, 8), 255, np.uint8))
    elif change == "fingerprint":
        kwargs["source_fingerprints"] = {"sky": "v2"}
    else:
        mask_file(Path(report["mask_paths"][0]), np.zeros((6, 8), np.uint8))
    with pytest.raises(ValueError, match="identity changed|content changed"):
        masks.combine_feature_masks(source, [name], tmp_path / "features", **kwargs)


def test_masks_refuse_path_traversal_collisions_and_input_overwrite(tmp_path):
    source = tmp_path / "images"
    name = image_file(source, "a.jpg")
    with pytest.raises(ValueError, match="relative paths"):
        masks.combine_feature_masks(source, ["../a.jpg"], tmp_path / "features")
    with pytest.raises(ValueError, match="unique"):
        masks.combine_feature_masks(source, [name, name], tmp_path / "features")
    with pytest.raises(ValueError, match="one mask path"):
        masks.combine_feature_masks(source, [name], tmp_path / "features", sky_masks=[])
    existing = mask_file(tmp_path / "features" / "a.jpg.png", np.zeros((6, 8), np.uint8))
    before = existing.read_bytes()
    with pytest.raises(ValueError, match="must not overwrite"):
        masks.combine_feature_masks(source, [name], tmp_path / "features", base_masks=[existing])
    assert existing.read_bytes() == before
    (source / "a.jpg.png").symlink_to(source / name)
    with pytest.raises(ValueError, match="must not overwrite"):
        masks.combine_feature_masks(source, [name], source)


def test_cache_metadata_cannot_overwrite_input_masks(tmp_path):
    source = tmp_path / "images"
    name = image_file(source)
    output = tmp_path / "features"
    content = cv2.imencode(".png", np.zeros((6, 8), np.uint8))[1].tobytes()
    output.mkdir()
    input_mask = output / "feature_mask_manifest.json"
    input_mask.write_bytes(content)
    with pytest.raises(ValueError, match="must not overwrite"):
        masks.combine_feature_masks(source, [name], output, sky_masks=[input_mask])
    assert input_mask.read_bytes() == content


class FakePersonSegmenter:
    instances: ClassVar[list] = []
    fail_at = None

    def __init__(self, model=None, device="cuda", threshold=0.25, dilation=10):
        self.closed = False
        self.calls = 0
        self.dilation = dilation
        self.instances.append(self)

    @property
    def configuration(self):
        return {"backend": "fake_person", "dilation": self.dilation}

    def segment(self, image):
        self.calls += 1
        if self.calls == self.fail_at:
            raise RuntimeError("fake inference failure")
        return np.full(image.shape[:2], 255, np.uint8)

    def close(self):
        self.closed = True


def test_person_masks_preserve_names_cache_once_and_close(tmp_path, monkeypatch):
    source = tmp_path / "images"
    names = [image_file(source, name) for name in ("lens/a.jpg", "lens/b.jpeg")]
    monkeypatch.setattr(masks, "PersonSegmenter", FakePersonSegmenter)
    report = masks.generate_person_masks(source, names, tmp_path / "person", device="cpu")
    first = FakePersonSegmenter.instances[-1]
    assert first.calls == 2 and first.closed
    assert report["mask_paths"] == [str(tmp_path / "person" / Path(name).with_suffix(".png")) for name in names]
    assert report["person_pixel_counts"] == [48, 48]

    def unexpected_decode(_path):
        raise AssertionError("Cached person masks need only image headers")

    monkeypatch.setattr(masks, "_read_image", unexpected_decode)
    again = masks.generate_person_masks(source, names, tmp_path / "person", device="cpu")
    second = FakePersonSegmenter.instances[-1]
    assert second.calls == 0 and second.closed and again["cached"] == 2
    with pytest.raises(ValueError, match="identity changed"):
        masks.generate_person_masks(source, names, tmp_path / "person", device="cpu", dilation=2)
    assert FakePersonSegmenter.instances[-1].closed


def test_person_cache_resumes_completed_masks_after_failure(tmp_path, monkeypatch):
    source = tmp_path / "images"
    names = [image_file(source, name) for name in ("a.jpg", "b.jpg", "c.jpg")]
    monkeypatch.setattr(masks, "PersonSegmenter", FakePersonSegmenter)
    monkeypatch.setattr(FakePersonSegmenter, "fail_at", 2)
    with pytest.raises(RuntimeError, match="fake inference"):
        masks.generate_person_masks(source, names, tmp_path / "person", device="cpu")
    assert FakePersonSegmenter.instances[-1].closed
    monkeypatch.setattr(FakePersonSegmenter, "fail_at", None)
    report = masks.generate_person_masks(source, names, tmp_path / "person", device="cpu")
    assert report["cached"] == 1 and report["generated"] == 2
    assert FakePersonSegmenter.instances[-1].closed


def test_missing_person_weight_fails_before_inference(tmp_path):
    with pytest.raises(ValueError, match="existing YOLO26"):
        masks.PersonSegmenter(tmp_path / "missing.pt").configuration


def test_person_rejects_stem_collisions_and_image_overwrite(tmp_path, monkeypatch):
    source = tmp_path / "images"
    monkeypatch.setattr(masks, "PersonSegmenter", FakePersonSegmenter)
    for name in ("a.jpg", "a.png"):
        image_file(source, name)
    with pytest.raises(ValueError, match="filenames collide"):
        masks.generate_person_masks(source, ["a.jpg", "a.png"], tmp_path / "person")
    with pytest.raises(ValueError, match="must not overwrite"):
        masks.generate_person_masks(source, ["a.png"], source)


def test_person_disabled_path_has_no_optional_imports_or_loads():
    code = """
import sys
class RejectOptional:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('torch', 'transformers', 'ultralytics'):
            raise RuntimeError('unexpected optional dependency: ' + fullname)
sys.meta_path.insert(0, RejectOptional())
from ffba.masks import PersonSegmenter
segmenter = PersonSegmenter('missing.pt', device='cpu')
assert segmenter._model is None
segmenter.close()
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_legacy_mask_module_forwards_private_and_public_names():
    from ffba.dualfisheye import masks as old
    assert old is masks
    assert old.PersonSegmenter is masks.PersonSegmenter
    assert old._sha256 is masks._sha256


def test_person_segmenter_unions_every_person_and_fills_small_boxes(monkeypatch):
    segmenter = masks.PersonSegmenter("unused.pt", device="cpu", dilation=0)
    prediction = []

    class Tensor:
        def __init__(self, value):
            self.value = value

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self.value

    class Model:
        def predict(self, _image, **kwargs):
            prediction.append(kwargs)
            polygon = np.array([[0, 0], [2, 0], [2, 2], [0, 2]], np.float32)
            boxes = Tensor(np.array([[0.0, 0, 20, 20], [4, 2, 5, 3]], np.float32))
            return [SimpleNamespace(masks=SimpleNamespace(xy=[polygon]), boxes=SimpleNamespace(xyxy=boxes))]

    def load():
        if segmenter._closed:
            raise RuntimeError("Person segmenter is closed")
        segmenter._model = Model()

    monkeypatch.setattr(segmenter, "_load", load)
    result = segmenter.segment(np.zeros((6, 8, 3), np.uint8))
    assert result[0, 0] == 255 and result[2, 4] == 255
    assert prediction[0]["classes"] == [0] and prediction[0]["conf"] == .25
    segmenter.close()
    segmenter.close()
    assert segmenter._model is None
    with pytest.raises(RuntimeError, match="closed"):
        segmenter.segment(np.zeros((6, 8, 3), np.uint8))


def test_person_closes_after_invalid_image(tmp_path, monkeypatch):
    source = tmp_path / "images"
    source.mkdir()
    (source / "bad.jpg").write_bytes(b"not an image")
    monkeypatch.setattr(masks, "PersonSegmenter", FakePersonSegmenter)
    with pytest.raises(ValueError, match="Cannot read source image"):
        masks.generate_person_masks(source, ["bad.jpg"], tmp_path / "person", device="cpu")
    assert FakePersonSegmenter.instances[-1].closed
