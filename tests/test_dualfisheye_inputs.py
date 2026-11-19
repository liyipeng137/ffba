"""Check the public input policy and its propagation through reconstruction."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from ffba.dualfisheye.config import DEFAULT_CONFIG, parse_args
from ffba.dualfisheye.geometry import MeiCalibration
from ffba.dualfisheye.inputs import resolve_input


def source_pairs(directory, count=3):
    yy, xx = np.mgrid[:64, :64]
    image = np.stack([xx * 3, yy * 3, (xx + yy) * 2], axis=-1).astype(np.uint8)
    for lens in (1, 2):
        path = directory / f"camera{lens}"
        path.mkdir(parents=True)
        for frame in range(count):
            Image.fromarray(image).save(path / f"frame_{frame:06d}.png")
    return directory


def arguments(dataset, output, kind):
    config = "dualfisheye_insv.yaml" if kind == "insv" else "dualfisheye.yaml"
    return parse_args([
        "--dataset", str(dataset), "--output_dir", str(output), "--config",
        str(DEFAULT_CONFIG.with_name(config)),
    ])


def test_images_use_coarse_calibration_without_reading_insv(tmp_path, monkeypatch):
    dataset = source_pairs(tmp_path / "images", 7)
    args = arguments(dataset, tmp_path / "out", "images")
    args.subsample, args.num_images = 2, 3
    def forbidden(*args, **kwargs):
        raise AssertionError("Image input must not read video or factory parameters")
    monkeypatch.setitem(sys.modules, "ffba.dualfisheye.video",
                        SimpleNamespace(prepare_insv_input=forbidden))
    resolved, calibrations, selection, report = resolve_input(args, tmp_path / "out")
    assert resolved == dataset.resolve() and calibrations is None
    assert selection["selected"] == "estimated"
    assert report["available_frame_pairs"] == 7 and report["selected_frame_pairs"] == 3


@pytest.mark.parametrize("subsample,limit", [(2, -1), (1, 2)])
def test_image_reconstruction_rejects_insufficient_selected_pairs_before_calibration(tmp_path, monkeypatch, subsample, limit):
    dataset = source_pairs(tmp_path / "images", 3)
    args = arguments(dataset, tmp_path / "out", "images")
    args.subsample, args.num_images = subsample, limit
    args.dualfish_insv_calibration_path = str(tmp_path / "metadata.insv")
    monkeypatch.setattr("ffba.dualfisheye.calibration_source.select_source_calibration",
                        lambda *a, **k: pytest.fail("Too few selected pairs must fail before calibration or models"))
    with pytest.raises(ValueError, match="at least three"):
        resolve_input(args, tmp_path / "out")


@pytest.mark.parametrize("kind", ["images", "insv", "images_with_insv", "images_with_insv_auto"])
@pytest.mark.parametrize("profile", ["panorama", "drone"])
def test_pipeline_projects_the_resolved_source_and_calibration(tmp_path, monkeypatch, kind, profile):
    from ffba.dualfisheye import pipeline

    dataset = source_pairs(tmp_path / "frames")
    input_type = "insv" if kind == "insv" else "images"
    original = tmp_path / "recording.insv" if kind == "insv" else dataset
    output = tmp_path / "output"
    args = arguments(original, output, input_type)
    # Input routing is independent of optional sky inference and local presets.
    args.sky_enabled = False
    args.dualfish_pinhole_size = 32
    args.dualfish_profile = profile
    args.bae_matrix_free_normal = profile == "drone"
    if profile == "drone":
        args.dualfish_ground_camera = "camera2"
        args.dualfish_initial_rig_path = str(tmp_path / "initial_rig.json")
    if kind.startswith("images_with_insv"):
        args.dualfish_insv_calibration_path = str(tmp_path / "calibration.insv")
        if kind == "images_with_insv":
            args.dualfish_insv_mapping_json = str(tmp_path / "mapping.json")
    factory = [MeiCalibration(64, 64, 31.5, 31.5, 33.3333, 2.0, 80.0)] * 2
    calls = []
    calibration_calls = []

    def image_calibration(source, **options):
        calibration_calls.append((source, options))
        return factory, {"requested": "insv", "selected": "insv"}

    monkeypatch.setattr("ffba.dualfisheye.calibration_source.select_source_calibration",
                        image_calibration)

    def video_input(source, destination, **options):
        calls.append((source, destination, options))
        return dataset, factory, {"selected": "insv"}, {
            "input_type": "insv", "selected_frame_pairs": 3,
            "available_frame_pairs": 100, "selected_source_frame_indices": [0, 50, 99],
        }

    monkeypatch.setitem(sys.modules, "ffba.dualfisheye.video",
                        SimpleNamespace(prepare_insv_input=video_input))

    class Masker:
        def __init__(self, **kwargs):
            pass
        def mask_views(self, views):
            return [np.zeros(view.shape[:2], dtype=np.uint8) for view in views]
        def close(self):
            pass

    # The real preparation consumes the selected source/calibration. Expensive
    # neural prediction and matching are replaced so this is a routing test.
    monkeypatch.setattr(pipeline, "PortraitMasker", Masker)
    initialization_calls = []

    def initialize(*args, **kwargs):
        initialization_calls.append(kwargs)
        return None, {}

    monkeypatch.setattr(pipeline, "initialize_dataset", initialize)
    monkeypatch.setattr(pipeline, "match_sift_dataset", lambda *a, **k: (None, {}))
    monkeypatch.setattr(pipeline, "run_loma_and_merge", lambda *a, **k: ("db", {}))
    refinement_calls = []

    def refine(*args, **kwargs):
        refinement_calls.append(kwargs)
        return None, {"output": str(output / "model")}

    monkeypatch.setattr(pipeline, "refine_rig_database", refine)
    summary = pipeline.run_pipeline(args)
    manifest = json.loads((output / "prepared/prepared_manifest.json").read_text())
    # The actual resolution decision must also be readable as plain YAML,
    # including the coarse model's NumPy-derived focal values.
    import yaml
    resolved = yaml.safe_load((output / "resolved_config.yaml").read_text())
    assert resolved["run"]["projection_resolution"]["size"] == 32
    assert summary["projection_resolution"] == manifest["projection_resolution"]
    assert len(manifest["images"]) == 30
    assert summary["source_dataset"] == str(dataset.resolve())
    assert initialization_calls[0]["profile"] == profile
    assert initialization_calls[0]["ground_camera"] == args.dualfish_ground_camera
    assert refinement_calls[0]["matrix_free_normal"] == args.bae_matrix_free_normal
    assert initialization_calls[0]["initial_rig_path"] == args.dualfish_initial_rig_path
    assert summary["input_type"] == input_type
    uses_insv_calibration = kind != "images"
    expected_model = "mei_brown_v3" if uses_insv_calibration else "equidistant_theta_polynomial"
    assert {c["model"] for c in manifest["source_calibrations"]} == {expected_model}
    assert summary["source_calibration"]["selected"] == ("insv" if uses_insv_calibration else "estimated")
    assert bool(calls) == (kind == "insv")
    assert bool(calibration_calls) == kind.startswith("images_with_insv")
    if calibration_calls:
        assert calibration_calls == [(dataset.resolve(), {
            "mode": "insv",
            "insv_path": args.dualfish_insv_calibration_path,
            "mapping_json": args.dualfish_insv_mapping_json,
            "report_dir": output / "insv_metadata",
            "fov": args.dualfish_source_fov,
            "radius_scale": args.dualfish_radius_scale,
        })]
        assert summary["input"]["selected_frame_pairs"] == 3
        assert summary["input"]["calibration_insv"] == args.dualfish_insv_calibration_path
    if calls:
        assert calls[0][0] == original.resolve()
        assert calls[0][2]["max_frame_pairs"] == 200
        assert calls[0][2]["sampling_fps"] == 0
        assert summary["input"]["selected_source_frame_indices"] == [0, 50, 99]


def test_insv_uncapped_timestamp_options_reach_video_preparation(tmp_path, monkeypatch):
    args = arguments(tmp_path / "source.insv", tmp_path / "out", "insv")
    args.dualfish_max_frame_pairs = -1
    args.dualfish_sampling_fps = 1.0
    calls = []

    def prepare(source, destination, **options):
        calls.append(options)
        return tmp_path, [], {}, {"selected_frame_pairs": 301}

    monkeypatch.setitem(sys.modules, "ffba.dualfisheye.video", SimpleNamespace(prepare_insv_input=prepare))
    assert resolve_input(args, tmp_path / "out")[3]["selected_frame_pairs"] == 301
    assert calls[0]["max_frame_pairs"] == -1
    assert calls[0]["sampling_fps"] == 1.0


def test_insv_reconstruction_rejects_insufficient_pairs(tmp_path, monkeypatch):
    args = arguments(tmp_path / "tiny.insv", tmp_path / "out", "insv")
    monkeypatch.setitem(sys.modules, "ffba.dualfisheye.video", SimpleNamespace(
        prepare_insv_input=lambda *a, **k: (tmp_path, [], {}, {"selected_frame_pairs": 2})
    ))
    with pytest.raises(ValueError, match="at least three"):
        resolve_input(args, tmp_path / "out")


@pytest.mark.parametrize("lens", ["camera1", "camera2"])
def test_output_cannot_add_generated_views_to_the_source_inventory(tmp_path, lens):
    from ffba.dualfisheye import pipeline

    dataset = source_pairs(tmp_path / "frames")
    output = dataset / lens / "reconstruction"
    args = arguments(dataset, output, "images")
    with pytest.raises(ValueError, match="source lens directories"):
        pipeline.run_pipeline(args)
    assert not output.exists()
