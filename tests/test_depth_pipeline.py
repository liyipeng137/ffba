"""Exercise the monocular CLI with real COLMAP anchors and mocked inference."""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ffba.depth import depth_pro2, pipeline
from run_depth import main


def _scene(root):
    model = root / "refined_gluemap_aba"
    images = root / "images"
    model.mkdir(parents=True)
    images.mkdir()
    (model / "cameras.txt").write_text("1 SIMPLE_PINHOLE 8 6 4 4 3\n")
    xyz = [(x, y, 4) for y in (-1.0, 0.0, 1.0) for x in (-1.0, 0.0, 1.0)]
    names = ["seq/0001.png", "seq/0004.png", "seq/0005.png", "seq/0008.png"]
    image_rows = []
    frame_ids = (90, 10, 30, 60)
    for index, (image_id, name) in enumerate(zip(frame_ids, names, strict=True)):
        center = index * 0.2
        pixels = " ".join(f"{x-center+4} {y+3} {pid}" for pid, (x, y, _) in enumerate(xyz, 1))
        image_rows.append((f"{image_id} 1 0 0 0 {-center} 0 0 1 {name}", pixels if index < 3 else ""))
        path = images / name
        path.parent.mkdir(exist_ok=True)
        Image.new("RGB", (8, 6)).save(path)
    (model / "images.txt").write_text(
        "".join(f"{meta}\n{observations}\n" for meta, observations in reversed(image_rows))
    )
    (model / "points3D.txt").write_text("".join(
        f"{pid} {x} {y} {z} 100 100 100 0 90 {pid-1} 10 {pid-1} 30 {pid-1}\n"
        for pid, (x, y, z) in enumerate(xyz, 1)
    ))
    return model, images, names


def test_cli_predicts_in_name_order_and_applies_one_scale_to_all_frames(tmp_path, monkeypatch):
    sfm = tmp_path / "sfm"
    model, images, names = _scene(sfm)
    output = tmp_path / "depth"
    before = {path.name: path.read_bytes() for path in model.iterdir()}

    def predict(paths, focal, **kwargs):
        assert [path.relative_to(images).as_posix() for path in paths] == names
        assert focal == 4
        assert kwargs == {"model_name": "depthpro2-h", "device": "cuda"}
        for value in (2, 2, 1, 3):
            depth = np.full((6, 8), value, np.float32)
            depth[0, 0] = np.inf
            yield depth

    monkeypatch.setattr(pipeline, "predict_depth_sequence", predict)
    report = main(["--ffba_output", str(sfm), "--output", str(output)])

    assert report["global_scale"] == pytest.approx(2)
    assert report["scale_fit_frames"] == 3
    assert report["model_source"] == str(Path(__file__).resolve().parents[1] / "third_party" / "ml-depth-pro-2")
    assert json.loads((output / "summary.json").read_text()) == report
    assert [row["image_name"] for row in report["frames"]] == names
    rows = {row["image_name"]: row for row in report["frames"]}
    assert rows[names[2]]["candidate_scale"] == pytest.approx(4)
    assert rows[names[2]]["signed_median_rel"] == pytest.approx(-0.5)
    assert rows[names[3]]["candidate_scale"] is None
    for name, z in zip(names, (4, 4, 2, 6), strict=True):
        key = Path(name).with_suffix(".npy")
        raw = np.load(output / "raw_depth" / "depth_npy" / key)
        aligned = np.load(output / "final_depth" / "depth_npy" / key)
        assert np.isinf(raw[0, 0])
        assert aligned[0, 0] == 0
        np.testing.assert_allclose(aligned.ravel()[1:], z)
        for kind in ("depth_u16", "depth_vis"):
            assert (output / "final_depth" / kind / key.with_suffix(".png")).is_file()
    assert {path.name: path.read_bytes() for path in model.iterdir()} == before


def test_truncated_inference_does_not_publish_partial_output(tmp_path, monkeypatch):
    model, images, _ = _scene(tmp_path / "sfm")
    output = tmp_path / "depth"
    output.mkdir()

    monkeypatch.setattr(
        pipeline, "predict_depth_sequence",
        lambda *args, **kwargs: iter([np.ones((6, 8), np.float32)]),
    )
    with pytest.raises(ValueError, match="shorter"):
        main(["--refined", str(model), "--image", str(images), "--output", str(output)])
    assert list(output.iterdir()) == []
    assert list(tmp_path.glob(".depth-*")) == []


def test_cli_rejects_different_work_grid_before_inference(tmp_path, monkeypatch):
    model, images, names = _scene(tmp_path / "sfm")
    Image.new("RGB", (4, 3)).save(images / names[0])
    monkeypatch.setattr(pipeline, "predict_depth_sequence", lambda *a, **k: pytest.fail("Loaded model"))
    with pytest.raises(ValueError, match="Work image"):
        main(["--refined", str(model), "--image", str(images), "--output", str(tmp_path / "depth")])


def test_backend_requires_the_submodule(tmp_path, monkeypatch):
    monkeypatch.setattr(depth_pro2, "DEPTH_PRO2_SOURCE", tmp_path)
    with pytest.raises(FileNotFoundError, match="git submodule update --init third_party/ml-depth-pro-2"):
        depth_pro2._load_backend()
