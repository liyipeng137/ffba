"""Verify optional sky dispatch without running reconstruction or neural models."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ffba.config import DEFAULT_CONFIG, parse_args


@pytest.mark.parametrize("enabled", [False, True])
def test_pinhole_sky_uses_final_work_images_and_keeps_filtered_names(tmp_path, monkeypatch, enabled):
    from ffba import pipeline

    args = parse_args(["--dataset", "frames", "--output_dir", str(tmp_path)])
    args.sky_enabled = enabled
    events = []
    monkeypatch.setattr(pipeline, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True)))
    state = SimpleNamespace(
        extrinsic=np.zeros((3, 3, 4)), pairs=np.array([[0, 1], [1, 2]]),
        low_image_size_hw=(28, 28), high_image_size_hw=(64, 64),
        pair_graph_stats={"degree_min": 1, "degree_median": 1, "degree_mean": 1,
                          "degree_p90": 1, "degree_max": 2, "zero_degree_images": []},
    )
    kept = ["frame_000000.png", "frame_000002.png"]
    monkeypatch.setattr(pipeline, "run_merg3r_coarse_stage", lambda *a: (state, {"seconds": 0}))
    monkeypatch.setattr(pipeline, "write_stage_a_summary", lambda *a: None)

    def refine(*_args):
        events.append("refinement")
        return SimpleNamespace(image_names=kept, refined_dir=tmp_path / "model", virtual_refined_dir=None,
                               stats={"frame_filtering": {"dropped_indices": [1]}, "timing": {"total": 0}})

    monkeypatch.setattr(pipeline, "run_gluemap_spv_refinement", refine)

    def generate(images, names, output, **options):
        events.append("sky")
        assert images == tmp_path / "images" and output == tmp_path / "skymasks"
        assert names == kept and options["threshold"] == 0.5
        return {"mask_dir": str(output), "num_images": 2}

    monkeypatch.setitem(sys.modules, "ffba.sky", SimpleNamespace(
        validate_sky_runtime=lambda *a: events.append("preflight"),
        generate_image_sky_masks=generate,
    ))
    pipeline.run_pipeline(args)
    summary = json.loads((tmp_path / "pipeline_run_summary.json").read_text())
    assert events == (["preflight", "refinement", "sky"] if enabled else ["refinement"])
    assert bool(summary["sky"]) == enabled
    assert summary["num_output_images"] == 2


@pytest.mark.parametrize("enabled", [False, True])
def test_dualfisheye_sky_uses_final_rig_and_exports_registered_captures(tmp_path, monkeypatch, enabled):
    from ffba.dualfisheye import pipeline

    args = parse_args(["--dataset", str(tmp_path / "frames"), "--output_dir", str(tmp_path / "run"),
                       "--config", str(DEFAULT_CONFIG.parent / "configs/dualfisheye.yaml")])
    args.sky_enabled = enabled
    output = Path(args.output_dir)
    events = []
    monkeypatch.setitem(sys.modules, "ffba.sky", SimpleNamespace(
        validate_sky_runtime=lambda *a: events.append("preflight")))
    monkeypatch.setattr(pipeline, "resolve_input", lambda *a: (tmp_path, None, {}, {}))
    monkeypatch.setattr(pipeline, "PortraitMasker", lambda **k: object())
    monkeypatch.setattr(pipeline, "prepare_dataset", lambda *a, **k: {
        "captures": list(range(3)), "images": list(range(30)), "fingerprint": "prepared"})
    monkeypatch.setattr(pipeline, "initialize_dataset", lambda *a, **k: (None, {}))
    monkeypatch.setattr(pipeline, "match_sift_dataset", lambda *a, **k: (None, {}))
    monkeypatch.setattr(pipeline, "run_loma_and_merge", lambda *a, **k: ("db", {}))
    back = np.eye(4)
    back[:3, :3] = [[0, -1, 0], [-1, 0, 0], [0, 0, -1]]
    reconstruction = SimpleNamespace(images={i: SimpleNamespace(frame_id=i) for i in (1, 3)})

    def refine(*a, **options):
        events.append("refinement")
        assert options["export_downstream"] is not enabled
        (output / "reconstruction").mkdir()
        return reconstruction, {"output": "sparse", "final_rig": {"back_from_rig": back.tolist()}}

    monkeypatch.setattr(pipeline, "refine_rig_database", refine)

    def generate(prepared, destination, rotation, **options):
        events.append("sky")
        np.testing.assert_array_equal(rotation, back[:3, :3])
        assert options["capture_indices"] == [0, 2]
        assert prepared == output / "prepared" and destination == output / "sky"
        return {"view_masks": str(destination / "skymasks"), "fingerprint": "sky"}

    def export(scene, prepared, destination, **options):
        events.append("export")
        assert scene is reconstruction and options == {
            "sky_dir": str(output / "sky" / "skymasks"), "sky_fingerprint": "sky"}
        return {"output": str(destination)}

    monkeypatch.setitem(sys.modules, "ffba.dualfisheye.sky", SimpleNamespace(generate_prepared_sky_masks=generate))
    monkeypatch.setattr("ffba.dualfisheye.export.export_downstream_dataset", export)
    summary = pipeline.run_pipeline(args)
    assert events == (["preflight", "refinement", "sky", "export"] if enabled else ["refinement"])
    assert bool(summary["sky"]) == enabled
