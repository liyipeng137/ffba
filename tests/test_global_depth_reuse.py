"""Reuse corrected camera-Z maps without model inference or source mutation."""

import builtins
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import yaml

from ffba.depth.generation import pipeline


def _fixture(tmp_path):
    model, images, corrected = (tmp_path / name for name in ("model", "images", "corrected"))
    model.mkdir()
    (model / "cameras.txt").write_text("17 SIMPLE_PINHOLE 96 80 80 48 40\n")
    image_ids = [2_000_000_007, 19, 781, 4000]
    centers = [-.15, -.05, .05, .15]
    points = np.asarray([[(u - 48) / 80 * 4, (v - 40) / 80 * 4, 4.]
                         for v in np.linspace(12.5, 67.5, 8)
                         for u in np.linspace(16.5, 79.5, 9)])
    image_lines, expected = [], {}
    for index, (image_id, center) in enumerate(zip(image_ids, centers, strict=True)):
        name = f"camera{index}/same frame.png"
        image = images / name
        image.parent.mkdir(parents=True)
        Image.new("RGB", (96, 80), color=(90 + index, 120, 140)).save(image)
        observations = []
        for point_index, point in enumerate(points):
            observations.extend((str(80 * (point[0] - center) / 4 + 48),
                                 str(80 * point[1] / 4 + 40), str(100_000 + point_index)))
        image_lines.extend((f"{image_id} 1 0 0 0 {-center} 0 0 17 {name}\n",
                            " ".join(observations) + "\n"))
        # Similar but distinct depths expose an accidental mesh-raycast export.
        depth = np.full((80, 96), 4 + (index - 1.5) * .02, np.float32)
        key = Path(name).with_suffix("")
        path = corrected / "depth_npy" / key.with_suffix(".npy")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, depth)
        expected[name] = depth
    (model / "images.txt").write_text("".join(image_lines))
    (model / "points3D.txt").write_text("".join(
        f"{100_000 + index} {x} {y} {z} 120 120 120 0 " +
        " ".join(f"{image_id} {index}" for image_id in image_ids) + "\n"
        for index, (x, y, z) in enumerate(points)))
    config = tmp_path / "reuse.yaml"
    config.write_text(yaml.safe_dump(dict(
        runtime=dict(device="cpu"),
        global_depth=dict(checkpoint="/missing/never-resolve-pi3x/model.safetensors",
                          tsdf=dict(enabled=False)),
        depth_postprocess=dict(lingbot=dict(model="/missing/never-load-lingbot/model.pt")),
    )))
    return model, images, corrected, config, expected


def _no_generation_or_repair(monkeypatch):
    from ffba.depth.generation import pi3x

    def forbidden(*args, **kwargs):
        pytest.fail("Reusing corrected depth must not invoke model, calibration, correction or repair")

    for name in ("_infer", "_calibrate", "_correct", "_repair", "_lingbot_checkpoint"):
        monkeypatch.setattr(pipeline, name, forbidden)
    monkeypatch.setattr(pi3x, "load_pi3x", forbidden)
    monkeypatch.setattr(pi3x, "_resolve_checkpoint", forbidden)
    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name.split(".")[0] in ("torch", "huggingface_hub", "pi3x_model", "mdm", "open3d"):
            pytest.fail(f"Optional model dependency was imported while reusing depth: {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)


def _run(model, images, corrected, config, output, *, stage="correct"):
    return pipeline.run(model, images, output, config, stage=stage, from_corrected=corrected)


def test_reuse_corrected_does_not_resolve_weights_import_models_or_recorrect(tmp_path, monkeypatch):
    model, images, corrected, config, _ = _fixture(tmp_path)
    _no_generation_or_repair(monkeypatch)
    before = {str(p.relative_to(corrected)): p.read_bytes() for p in corrected.rglob("*") if p.is_file()}
    output = tmp_path / "new-output"
    result = _run(model, images, corrected, config, output)
    assert isinstance(result, dict)
    assert (output / "manifest.json").is_file()
    assert _run(model, images, corrected, config, output) == result
    assert before == {str(p.relative_to(corrected)): p.read_bytes() for p in corrected.rglob("*") if p.is_file()}


@pytest.mark.parametrize("changed", ["depth", "rgb", "pose"])
def test_reuse_cache_is_bound_to_depth_rgb_and_pose_content(tmp_path, monkeypatch, changed):
    model, images, corrected, config, _ = _fixture(tmp_path)
    _no_generation_or_repair(monkeypatch)
    output = tmp_path / "out"
    _run(model, images, corrected, config, output)
    manifest_before = (output / "manifest.json").read_bytes()
    if changed == "depth":
        path = next((corrected / "depth_npy").rglob("*.npy"))
        depth = np.load(path, allow_pickle=False)
        depth[10, 10] += .125
        np.save(path, depth)
    elif changed == "rgb":
        with next(images.rglob("*.png")).open("ab") as stream:
            stream.write(b"changed bytes; valid original PNG remains readable")
    else:
        path = model / "images.txt"
        lines = path.read_text().splitlines()
        header = lines[0].split(maxsplit=9)
        header[5] = str(float(header[5]) + .001)
        lines[0] = " ".join(header)
        path.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="changed|new output|mismatch"):
        _run(model, images, corrected, config, output)
    assert (output / "manifest.json").read_bytes() == manifest_before


@pytest.mark.parametrize("invalid", ["missing", "wrong_shape"])
def test_reuse_depth_preflight_rejects_missing_or_wrong_grid_before_output(tmp_path, monkeypatch, invalid):
    model, images, corrected, config, _ = _fixture(tmp_path)
    _no_generation_or_repair(monkeypatch)
    path = next((corrected / "depth_npy").rglob("*.npy"))
    if invalid == "missing":
        path.unlink()
    else:
        np.save(path, np.ones((40, 48), np.float32))
    output = tmp_path / "out"
    with pytest.raises((ValueError, FileNotFoundError)):
        _run(model, images, corrected, config, output)
    assert not output.exists()


@pytest.mark.parametrize("nested", [False, True])
def test_reuse_output_cannot_overwrite_or_live_inside_source(tmp_path, monkeypatch, nested):
    model, images, corrected, config, _ = _fixture(tmp_path)
    _no_generation_or_repair(monkeypatch)
    original = {str(p.relative_to(corrected)): p.read_bytes() for p in corrected.rglob("*") if p.is_file()}
    output = corrected / "new-output" if nested else corrected
    with pytest.raises(ValueError, match="source|corrected|outside|separate"):
        _run(model, images, corrected, config, output)
    assert original == {str(p.relative_to(corrected)): p.read_bytes() for p in corrected.rglob("*") if p.is_file()}


def test_cli_forwards_explicit_corrected_source_without_model_setup(tmp_path, monkeypatch):
    from run_depth import main

    model, images, corrected, config, _ = _fixture(tmp_path)
    captured = {}

    def run(refined, image_root, output, config_path, stage="all", from_corrected=None):
        captured.update(refined=refined, images=image_root, output=output,
                        config=config_path, stage=stage, from_corrected=from_corrected)
        return {"fixture": True}

    monkeypatch.setattr(pipeline, "run", run)
    output = tmp_path / "out"
    argv = ["--refined", str(model), "--image", str(images), "--output", str(output),
            "--config", str(config), "--stage", "correct", "--from_corrected", str(corrected)]
    assert main(["global", *argv]) == {"fixture": True}
    assert captured["from_corrected"] == corrected
    assert captured["stage"] == "correct"


def test_reuse_primary_export_preserves_source_depth_and_ignores_directory_labels(tmp_path, monkeypatch):
    import shutil

    model, images, corrected, config, expected = _fixture(tmp_path)
    _no_generation_or_repair(monkeypatch)
    renamed = tmp_path / "old_failed_all_frames_excluded"
    shutil.copytree(corrected, renamed)
    # Unrelated source diagnostics must not become an exclusion policy.
    (renamed / "dropped_frames.txt").write_text("".join(n + "\n" for n in expected))
    (renamed / "manifest.json").write_text(json.dumps({"status": "quality_failed"}))
    outputs = [tmp_path / "export-a", tmp_path / "export-b"]
    results = [_run(model, images, source, config, output, stage="all")
               for source, output in zip((corrected, renamed), outputs, strict=True)]
    for result, output in zip(results, outputs, strict=True):
        assert result["num_final_frames"] == len(expected)
        assert result["num_dropped_frames"] == 0
        assert result["num_repaired_frames"] == 0
        for name, depth in expected.items():
            path = output / "global_depth/depth_npy" / Path(name).with_suffix(".npy")
            np.testing.assert_array_equal(np.load(path, allow_pickle=False), depth)
    assert results[0]["final_frames"] == results[1]["final_frames"]
