"""Exercise the monocular CLI with real COLMAP anchors and mocked inference."""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ffba.depth import depth_pro2, layering, pipeline
from run_depth import main


def _scene(root, *, dense=False):
    model = root / "refined_gluemap_aba"
    images = root / "images"
    model.mkdir(parents=True)
    images.mkdir()
    width, height = (14, 10) if dense else (8, 6)
    cx, cy = width // 2, height // 2
    (model / "cameras.txt").write_text(f"1 SIMPLE_PINHOLE {width} {height} 4 {cx} {cy}\n")
    xs, ys = (range(-5, 5), range(-3, 3)) if dense else (range(-1, 2), range(-1, 2))
    xyz = [(x, y, 4) for y in ys for x in xs]
    names = ["seq/0001.png", "seq/0004.png", "seq/0005.png", "seq/0008.png"]
    image_rows = []
    frame_ids = (90, 10, 30, 60)
    for index, (image_id, name) in enumerate(zip(frame_ids, names, strict=True)):
        center = index * 0.2
        pixels = " ".join(f"{x-center+cx} {y+cy} {pid}" for pid, (x, y, _) in enumerate(xyz, 1))
        image_rows.append((f"{image_id} 1 0 0 0 {-center} 0 0 1 {name}", pixels if index < 3 else ""))
        path = images / name
        path.parent.mkdir(exist_ok=True)
        Image.new("RGB", (width, height)).save(path)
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
    monkeypatch.setattr(layering, "detect_layering", lambda *a, **k: pytest.fail("Ran LayerV2"))
    report = main(["--ffba_output", str(sfm), "--output", str(output)])

    assert report["global_scale"] == pytest.approx(2)
    assert report["scale_fit_frames"] == 3
    assert report["alignment_mode"] == "predict_and_align"
    assert report["model_source"] == str(Path(__file__).resolve().parents[1] / "third_party" / "ml-depth-pro-2")
    assert json.loads((output / "summary.json").read_text()) == report
    assert "layering" not in report
    assert not (output / "layering_frames.txt").exists()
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


def test_align_only_reuses_raw_depths_and_replaces_previous_alignment(tmp_path, monkeypatch):
    model, _, names = _scene(tmp_path / "sfm", dense=True)
    output = tmp_path / "depth"
    raw_root = output / "raw_depth" / "depth_npy"
    monkeypatch.setattr(pipeline, "predict_depth_sequence", lambda *a, **k: pytest.fail("Loaded model"))
    monkeypatch.setattr(layering, "detect_layering", lambda *a, **k: pytest.fail("Ran LayerV2"))
    for name, depth in zip(names, (2, 2, 1, 3), strict=True):
        path = raw_root / Path(name).with_suffix(".npy")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, np.full((10, 14), depth, np.float32))
    before = {path: path.read_bytes() for path in raw_root.rglob("*.npy")}
    argv = ["--refined", str(model), "--output", str(output), "--align-only"]

    baseline = main(argv)
    assert baseline["alignment_mode"] == "align_only"
    assert baseline["depth_source"] == "existing_raw_depth"
    assert baseline["global_scale"] == pytest.approx(2)
    exclusion = output / "layering_frames.txt"
    assert not exclusion.exists()
    assert "layering" not in baseline
    exclusion.write_text("seq/old\n")
    mesh = output / "mesh.ply"
    mesh.write_text("unrelated artifact")
    aligned_root = output / "final_depth" / "depth_npy"
    adjusted = aligned_root / Path(names[2]).with_suffix(".npy")
    np.testing.assert_allclose(np.load(adjusted), 2)

    per_frame = main([*argv, "--per-frame-align"])

    assert per_frame["global_scale"] == baseline["global_scale"]
    assert per_frame["per_frame_align"] is True
    rows = {row["image_name"]: row for row in per_frame["frames"]}
    assert rows[names[2]]["n_anchors"] == 60 and rows[names[2]]["scale_status"] == "per_frame"
    assert rows[names[3]]["scale_status"] == "fallback_insufficient_anchors"
    assert json.loads((output / "summary.json").read_text()) == per_frame
    assert "layering" not in per_frame
    assert exclusion.read_text() == "seq/old\n"
    np.testing.assert_allclose(np.load(adjusted), 4)
    np.testing.assert_allclose(np.load(aligned_root / Path(names[3]).with_suffix(".npy")), 6)
    assert {path: path.read_bytes() for path in raw_root.rglob("*.npy")} == before
    assert mesh.read_text() == "unrelated artifact"


def test_align_only_preserves_existing_output_on_missing_raw_frame(tmp_path):
    model, _, names = _scene(tmp_path / "sfm")
    output = tmp_path / "depth"
    (output / "raw_depth" / "depth_npy").mkdir(parents=True)
    final_depth = output / "final_depth"
    final_depth.mkdir()
    original = final_depth / "existing.npy"
    original.write_bytes(b"previous alignment")
    summary = output / "summary.json"
    summary.write_text('{"global_scale": 2.0}')

    with pytest.raises(FileNotFoundError, match=names[0]):
        main(["--refined", str(model), "--output", str(output), "--align-only"])

    assert original.read_bytes() == b"previous alignment"
    assert summary.read_text() == '{"global_scale": 2.0}'
    assert list(output.glob(".depth-*")) == []


def test_publish_restores_old_alignment_if_summary_replace_fails(tmp_path, monkeypatch):
    output, stage = tmp_path / "depth", tmp_path / "staging"
    for directory in (output, stage):
        (directory / "final_depth").mkdir(parents=True)
    previous = output / "final_depth" / "previous.npy"
    previous.write_bytes(b"previous alignment")
    (stage / "final_depth" / "new.npy").write_bytes(b"new alignment")
    summary = output / "summary.json"
    summary.write_text('{"global_scale": 2.0}')
    exclusions = output / "layering_frames.txt"
    exclusions.write_text("seq/old\n")
    (stage / "summary.json").write_text('{"global_scale": 4.0}')

    def fail_replace(self, target):
        assert (self, target) == (stage / "summary.json", summary)
        raise PermissionError("summary is read-only")

    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(PermissionError, match="summary is read-only"):
        pipeline._publish_alignment(stage, output)

    assert list((output / "final_depth").iterdir()) == [previous]
    assert previous.read_bytes() == b"previous alignment"
    assert summary.read_text() == '{"global_scale": 2.0}'
    assert exclusions.read_text() == "seq/old\n"
