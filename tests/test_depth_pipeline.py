"""Depth postprocessing preserves frame identity and repairs only flagged frames."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from ffba.config import parse_args
from ffba.depth.config import flatten, load_config
from ffba.depth.pipeline import align_depth_to_work_image, run_depth_postprocess


def _scene(tmp_path):
    model, images, depth = (tmp_path / name for name in ("model", "images", "depth"))
    model.mkdir()
    images.mkdir()
    (depth / "depth_npy").mkdir(parents=True)
    (model / "cameras.txt").write_text("1 PINHOLE 8 6 4 4 4 3\n")
    xyz = np.array([[x, y, 4.] for y in (-1., -.3, .3, 1.) for x in (-1., -.3, .3, 1.)])
    names = ["nested/first.png", "nested/second.png", "last.png"]
    image_rows = []
    for image_id, center, name in zip((10, 30, 90), (0., .2, .4), names, strict=True):
        xy = (xyz[:, :2] - [center, 0]) + [4, 3]
        image_rows += [f"{image_id} 1 0 0 0 {-center} 0 0 1 {name}",
                       " ".join(f"{u} {v} {pid}" for pid, (u, v) in enumerate(xy, 1))]
        path = images / name
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.full((6, 8, 3), 100, np.uint8)).save(path)
        path = depth / "depth_npy" / Path(name).with_suffix(".npy")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, np.full((6, 8), 2, np.float32))
    (model / "images.txt").write_text("\n".join(image_rows) + "\n")
    (model / "points3D.txt").write_text("\n".join(
        f"{pid} {x} {y} {z} 100 100 100 0 10 {pid-1} 30 {pid-1} 90 {pid-1}"
        for pid, (x, y, z) in enumerate(xyz, 1)) + "\n")
    args = SimpleNamespace(**flatten(load_config()))
    # These fixtures exercise the legacy correction/repair chain with only 16
    # anchors. The separate admission cases below enable the conservative gate.
    args.depth_postprocess_fusion_admission_enabled = False
    return args, model, depth, images, names


def test_depth_grid_mapping_keeps_crop_offset_and_invalid_pixels():
    depth = np.arange(1, 17, dtype=np.float32).reshape(4, 4)
    depth[1, 1] = np.nan
    low = np.array([[2., 0, 1], [0, 2, 1], [0, 0, 1]])
    high = low.copy()
    high[0, 2] += 1
    mapped = align_depth_to_work_image(depth, low, high, (4, 4))
    np.testing.assert_array_equal(mapped[:, 0], 0)
    expected = np.nan_to_num(depth[:, :-1])
    np.testing.assert_array_equal(mapped[:, 1:], expected)


def test_depth_grid_resize_preserves_border_pixels_with_pixel_centre_convention():
    depth = np.array([[1, 2], [3, 4]], np.float32)
    low = np.array([[2., 0, 1], [0, 2, 1], [0, 0, 1]])
    high = low.copy()
    high[:2] *= 2
    mapped = align_depth_to_work_image(depth, low, high, (4, 4))
    np.testing.assert_array_equal(mapped, np.repeat(np.repeat(depth, 2, axis=0), 2, axis=1))


def test_real_scale_correction_zero_bad_frames_and_cache(tmp_path, monkeypatch):
    args, model, depth, images, names = _scene(tmp_path)
    import ffba.depth.fusion as fusion
    import ffba.depth.lingbot as lingbot

    monkeypatch.setattr(fusion, "fuse_depths", lambda *a, **k: pytest.fail("No bad frames: no TSDF"))
    monkeypatch.setattr(lingbot, "refine_projected_depths", lambda *a, **k: pytest.fail("No bad frames: no model"))
    output = tmp_path / "post"
    before = {p.name: p.read_bytes() for p in model.iterdir()}
    report = run_depth_postprocess(args, model, depth, images, output)
    assert report["num_repaired_frames"] == 0
    assert report["correction"]["correction"]["global_scale"] == pytest.approx(2)
    for name in names:
        np.testing.assert_allclose(np.load(output / "final_depth" / "depth_npy" / Path(name).with_suffix(".npy")), 4)
    assert {p.name: p.read_bytes() for p in model.iterdir()} == before
    assert run_depth_postprocess(args, model, depth, images, output)["cached"]
    args.depth_postprocess_clamp = 2.
    with pytest.raises(ValueError, match="changed"):
        run_depth_postprocess(args, model, depth, images, output)


@pytest.mark.parametrize('strict_admission', [False, True])
def test_flagged_frames_excluded_reprojected_refined_and_merged(tmp_path, monkeypatch, strict_admission):
    args, model, depth, images, names = _scene(tmp_path)
    from ffba.depth import correct, fusion, projection, lingbot

    original_correct = correct.run_correction
    events = []
    bad = "last"
    args.depth_postprocess_fusion_admission_enabled = strict_admission
    args.depth_postprocess_fusion_admission_min_anchors = 8
    args.depth_postprocess_fusion_admission_min_shared_anchors = 8
    args.depth_postprocess_fusion_admission_min_grid_coverage = .01

    def correction(*a, **k):
        events.append("correct")
        result = original_correct(*a, **k)
        if strict_admission:
            # A residual error missed by the peer list must independently
            # enter the exact same exclusion, projection and repair chain.
            assert result['untrusted_frames'] == []
            np.save(a[2] / 'depth_scaled' / 'depth_npy' / 'last.npy', np.full((6, 8), 4.8, np.float32))
        else:
            result["untrusted_frames"] = [bad]
        return result

    def fuse(_model, corrected, _images, mesh, **options):
        events.append("fuse")
        assert options["excluded_frames"] == [bad]
        assert (corrected / "depth_npy" / "last.npy").exists()
        mesh.parent.mkdir(parents=True, exist_ok=True)
        mesh.write_text("synthetic mesh placeholder")
        return {"excluded_frames": [bad]}

    def project(_model, _images, output, **options):
        events.append("project")
        assert options["frame_stems"] == [bad] and options["source"] == "mesh"
        (output / "depth_npy").mkdir(parents=True)
        np.save(output / "depth_npy" / "last.npy", np.full((6, 8), 6, np.float32))
        return {"num_frames": 1}

    def refine(_model, _images, projected, output, **options):
        events.append("lingbot")
        assert options["frame_stems"] == [bad]
        assert np.load(projected / "last.npy").mean() == 6
        (output / "depth_npy").mkdir(parents=True)
        np.save(output / "depth_npy" / "last.npy", np.full((6, 8), 8, np.float32))
        return {"num_processed": 1}

    monkeypatch.setattr(correct, "run_correction", correction)
    monkeypatch.setattr(fusion, "fuse_depths", fuse)
    monkeypatch.setattr(projection, "project_depths", project)
    monkeypatch.setattr(lingbot, "refine_projected_depths", refine)
    output = tmp_path / "post"
    report = run_depth_postprocess(args, model, depth, images, output)
    assert events == ["correct", "fuse", "project", "lingbot"]
    assert report["num_frames"] == 3 and report["num_repaired_frames"] == 1
    if strict_admission:
        assert report['admission']['num_rejected'] == 1
        assert report['admission']['num_trusted'] == 2
        assert Path(report['outputs']['fusion_exclude_frames']).read_text().strip() == bad
    for name in names:
        value = 8 if name == "last.png" else 4
        np.testing.assert_allclose(np.load(output / "final_depth" / "depth_npy" / Path(name).with_suffix(".npy")), value)
    provenance = json.loads((output / "provenance.json").read_text())
    assert sum(item["source"] == "lingbot" for item in provenance) == 1
    (output / "final_depth" / "depth_npy" / "last.npy").unlink()
    with pytest.raises(ValueError, match="cache"):
        run_depth_postprocess(args, model, depth, images, output)


def test_depth_grid_requires_geometry_and_failed_run_cannot_be_reused(tmp_path):
    args, model, depth, images, _ = _scene(tmp_path)
    np.save(depth / "depth_npy" / "last.npy", np.full((3, 4), 2, np.float32))
    output = tmp_path / "post"
    with pytest.raises(ValueError, match="grid mismatch"):
        run_depth_postprocess(args, model, depth, images, output)
    assert json.loads((output / "manifest.json").read_text())["status"] == "failed"
    with pytest.raises(ValueError, match="Incomplete"):
        run_depth_postprocess(args, model, depth, images, output)


def test_no_admitted_frames_fails_before_fusion_or_lingbot(tmp_path, monkeypatch):
    args, model, depth, images, _ = _scene(tmp_path)
    args.depth_postprocess_fusion_admission_enabled = True
    from ffba.depth import fusion, lingbot

    monkeypatch.setattr(fusion, 'fuse_depths', lambda *a, **k: pytest.fail('No trusted frames: no fusion'))
    monkeypatch.setattr(lingbot, 'refine_projected_depths', lambda *a, **k: pytest.fail('No trusted frames: no model'))
    output = tmp_path / 'post'
    with pytest.raises(RuntimeError, match='No trusted frames'):
        run_depth_postprocess(args, model, depth, images, output)
    report = json.loads((output / 'admission' / 'summary.json').read_text())
    assert report['num_unknown'] == 3 and report['num_trusted'] == 0
    assert len(report['excluded_frames']) == 3
    assert json.loads((output / 'manifest.json').read_text())['status'] == 'failed'


def test_reconstruction_finishes_at_refinement(tmp_path, monkeypatch):
    from ffba import pipeline

    args = parse_args(["--dataset", "frames", "--output_dir", str(tmp_path)])
    events = []
    state = SimpleNamespace(extrinsic=np.zeros((3, 3, 4)), pairs=np.array([[0, 1]]),
        low_image_size_hw=(3, 4), high_image_size_hw=(6, 8),
        pair_graph_stats=dict(degree_min=1, degree_median=1, degree_mean=1,
            degree_p90=1, degree_max=1, zero_degree_images=[]))
    result = SimpleNamespace(image_names=["a", "b", "c"], refined_dir=tmp_path / "model",
        virtual_refined_dir=None, stats={"frame_filtering": {"dropped_indices": []}, "timing": {"total": 0}})
    monkeypatch.setattr(pipeline, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True)))
    monkeypatch.setattr(pipeline, "write_stage_a_summary", lambda *a: None)
    monkeypatch.setattr(pipeline, "run_merg3r_coarse_stage", lambda *a: (state, {"seconds": 0}))
    monkeypatch.setattr(pipeline, "run_gluemap_spv_refinement", lambda *a: (events.append("BA") or result))
    pipeline.run_pipeline(args)
    assert events == ["BA"]
    summary = json.loads((tmp_path / "pipeline_run_summary.json").read_text())
    assert summary["prior_provider"] == "vggsfm"
    assert "mode" not in summary and "depth_postprocess" not in summary


@pytest.mark.parametrize("legacy", [False, True])
def test_standalone_postprocess_reads_retained_camera_geometry_and_masks_by_name(tmp_path, monkeypatch, legacy):
    from ffba.depth import pipeline
    from ffba.reporting.statistics import save_intrinsics_artifacts
    from run_depth import main

    names = ["nested/b.png", "a.png"]
    low = np.repeat(np.eye(3)[None], 2, axis=0)
    low[:, 0, 0] = [30, 10]
    high = low.copy()
    high[:, :2] *= 2
    save_intrinsics_artifacts(tmp_path, high, high, {0: 0, 1: 0}, names, None if legacy else low)
    (tmp_path / "refine_stats.json").write_text(json.dumps({
        "depth_export": {"enabled": True}, "feature_masks": {"status": "complete"},
        "work_images": {"image_names": ["a.png", "dropped.png", "nested/b.png"],
                        "image_pyramid": {"enabled": True, "stage2_scale_factor": 2},
                        "low_image_size_hw": [3, 4], "high_image_size_hw": [6, 8]},
    }))
    calls = []
    monkeypatch.setattr(pipeline, "validate_depth_postprocess_runtime", lambda args: None)
    monkeypatch.setattr(pipeline, "run_depth_postprocess", lambda args, **kw: calls.append(kw) or {"outputs": {}})
    main(["postprocess", "--ffba_output", str(tmp_path), "--output", str(tmp_path / "post")])
    inputs, = calls
    assert inputs["refined_colmap"] == tmp_path / "refined_gluemap_aba"
    assert inputs["coarse_colmap"] == tmp_path / "coarse"
    assert inputs["depth_dir"] == tmp_path / "pred_depth" and inputs["image_dir"] == tmp_path / "images"
    assert set(inputs["source_geometry"]) == set(names)
    for name, k_low, k_high in zip(names, low, high, strict=True):
        np.testing.assert_array_equal(inputs["source_geometry"][name]["low_intrinsic"], k_low)
        np.testing.assert_array_equal(inputs["source_geometry"][name]["high_intrinsic"], k_high)
        assert inputs["feature_masks"][name] == tmp_path / "feature_masks" / (name + ".png")


def test_standalone_postprocess_rejects_run_without_exported_depth(tmp_path):
    from ffba.depth.pipeline import ffba_depth_inputs

    (tmp_path / "refine_stats.json").write_text('{"depth_export": {"enabled": false}}')
    with pytest.raises(ValueError, match="no exported feedforward depth"):
        ffba_depth_inputs(tmp_path)


def test_model_weight_change_invalidates_completed_depth_cache(tmp_path):
    args, model, depth, images, _ = _scene(tmp_path)
    model_dir = tmp_path / "weights"
    model_dir.mkdir()
    (model_dir / "model.pt").write_bytes(b"first snapshot")
    args.depth_postprocess_lingbot_model = str(model_dir)
    output = tmp_path / "post"
    run_depth_postprocess(args, model, depth, images, output)
    assert run_depth_postprocess(args, model, depth, images, output)["cached"]
    (model_dir / "model.pt").write_bytes(b"replaced snapshot")
    with pytest.raises(ValueError, match="changed"):
        run_depth_postprocess(args, model, depth, images, output)
