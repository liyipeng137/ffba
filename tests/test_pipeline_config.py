import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from ffba.config import DEFAULT_CONFIG, flatten, load_config, parse_args
from ffba.dualfisheye import config as rig
from ffba.matching.scheduling import (
    build_scheduling_order,
    resolve_group_strategy,
    select_sift_first_centers,
)
from ffba.matching.sift import build_sift_candidate_pairs
from ffba.refinement_config import GluemapSpvRefineConfig, _make_refine_args


@pytest.mark.parametrize("provider", ["vggsfm", "loma"])
@pytest.mark.parametrize("input_order", ["ordered", "unordered"])
@pytest.mark.parametrize("prior_pose", [False, True])
def test_eight_workflows_share_one_config(provider, input_order, prior_pose):
    argv = [
        "--dataset",
        "images",
        "--output_dir",
        "out",
        "--prior_provider",
        provider,
        "--input_order",
        input_order,
    ]
    if prior_pose:
        argv += ["--prior_transforms_json", "transforms.json"]
    args = parse_args(argv)
    assert args.prior_provider == provider
    backend = _make_refine_args(GluemapSpvRefineConfig.from_namespace(args))
    assert (backend.s_database_mode, backend.prior_provider) == ("sift", provider)
    assert args.ba_backend == "bae"
    assert args.vggsfm_schedule_mode == "sift_first_sparse"
    assert args.sequence_type == "shortest_path"
    assert args.alignment_type == "weighted_iterative"
    assert args.sift_temporal_window == (2 if input_order == "ordered" else 0)
    assert bool(args.prior_transforms_json) == prior_pose


@pytest.mark.parametrize("yaml_model,ff_provider,multiple", [
    ("solv3r", "pi3x", 14),
    ("pi3x", "solv3r", 14),
    ("solv3r", "vggt_omega", 16),
])
def test_overrides_do_not_mutate_defaults_and_cli_wins(tmp_path, yaml_model, ff_provider, multiple):
    path = tmp_path / "override.yaml"
    path.write_text(yaml.safe_dump({
        "initialization": {"feedforward": {"model": yaml_model}},
        "input": {"stage1_multiple": multiple},
        "prior": {"provider": "vggsfm", "loma": {"match_batch_size": 3, "max_keypoints": 4096}},
        "bae": {"optimize_intrinsics": False},
    }))
    args = parse_args(
        [
            "--dataset",
            "images",
            "--output_dir",
            "out",
            "--config",
            str(path),
            "--ff_provider",
            ff_provider,
            "--prior_provider",
            "loma",
        ]
    )
    assert args.ff_provider == args.feedforward_model == ff_provider
    assert args.resolved_config["initialization"]["feedforward"]["model"] == ff_provider
    assert args.prior_provider == "loma"
    assert args.resolved_config["prior"]["provider"] == "loma"
    assert args.loma_match_batch_size == 3
    assert _make_refine_args(GluemapSpvRefineConfig.from_namespace(args)).loma_max_keypoints == 4096
    assert args.resolved_config["prior"]["loma"]["max_keypoints"] == 4096
    assert not args.bae_optimize_intrinsics
    assert flatten(load_config())["loma_match_batch_size"] == 2
    assert flatten(load_config())["loma_max_keypoints"] == 2048


@pytest.mark.parametrize(
    "text",
    [
        "ba_backend: ceres\n",
        "prior:\n  provider: unsupported\n",
        "pipeline:\n  mode: lite\n",
        "prior:\n  loma:\n    match_batch_size: 0\n",
        "prior:\n  loma:\n    max_keypoints: 0\n",
        "prior:\n  loma:\n    max_keypoints: true\n",
        "prior:\n  vggsfm:\n    group_strategy: pose\n",
        "sift:\n  temporal_window: true\n",
        'bae:\n  optimize_intrinsics: "false"\n',
        'refinement:\n  drop_zero_observation_frames: "true"\n',
        "prior:\n  provider: loma\nbae:\n  max_observations: 100\n",
        "prior:\n  provider: loma\n  provider: vggsfm\n",
    ],
)
def test_invalid_config_fails_early(tmp_path, text):
    path = tmp_path / "invalid.yaml"
    path.write_text(text)
    with pytest.raises(ValueError):
        load_config(path)


@pytest.mark.parametrize("value", [True, False, None, "1.0", float("nan"), float("inf"), -float("inf")])
def test_float_settings_require_finite_numbers(tmp_path, value):
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump({"bae": {"huber_delta": value}}))
    with pytest.raises(ValueError, match=r"bae\.huber_delta"):
        load_config(path)


def test_zero_observation_frame_switch_reaches_refinement(tmp_path):
    assert not flatten(load_config())["drop_zero_observation_frames"]
    path = tmp_path / "drop_zero.yaml"
    path.write_text("refinement:\n  drop_zero_observation_frames: true\n")
    args = parse_args(["--dataset", "images", "--output_dir", "out", "--config", str(path)])
    config = GluemapSpvRefineConfig.from_namespace(args)
    assert config.drop_zero_observation_frames
    assert _make_refine_args(config).drop_zero_observation_frames


def test_nullable_final_delta_and_unknown_repository_field(tmp_path, monkeypatch):
    path = tmp_path / "override.yaml"
    path.write_text("bae:\n  final_huber_delta: null\n")
    assert flatten(load_config(path))["final_bae_huber_delta"] is None
    original = yaml.safe_load(DEFAULT_CONFIG.read_text())
    original["runtime"]["misspelled_workers"] = 3
    path.write_text(yaml.safe_dump(original))
    monkeypatch.setattr("ffba.config.DEFAULT_CONFIG", path)
    with pytest.raises(ValueError, match="schema mismatch"):
        load_config()


def test_reconstruction_entrypoints_load_only_their_own_settings(monkeypatch):
    files_read = []
    read_text = Path.read_text

    def record_read(path, *args, **kwargs):
        files_read.append(path)
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", record_read)
    argv = ["--dataset", "images", "--output_dir", "out"]
    pinhole = parse_args(argv)
    assert files_read == [DEFAULT_CONFIG]
    files_read.clear()
    dual = rig.parse_args(argv)
    assert files_read == [rig.DEFAULT_CONFIG]
    assert pinhole.input_format == "pinhole" and "dualfisheye" not in pinhole.resolved_config
    assert not hasattr(pinhole, "sky_erp_width") and not hasattr(dual, "sky_erp_width")
    assert not hasattr(pinhole, "sky_source_dir") and not hasattr(dual, "sky_process_res")
    assert dual.input_format == "dualfisheye" and dual.person_enabled
    assert not hasattr(dual, "loma_max_keypoints")
    assert (dual.dualfish_loma_center_budget, dual.dualfish_loma_side_budget) == (1024, 512)
    assert (dual.feedforward_model, dual.prior_provider, dual.input_order) == ("pi3x", "loma", "ordered")
    assert dual.bae_huber_delta == 2.0 and not dual.bae_optimize_intrinsics
    assert "retrieval" not in dual.resolved_config and not hasattr(dual, "stage1_multiple")
    with pytest.raises(SystemExit):
        parse_args([*argv, "--config", str(rig.DEFAULT_CONFIG)])
    with pytest.raises(SystemExit):
        rig.parse_args([*argv, "--config", str(DEFAULT_CONFIG)])


def test_dualfisheye_defaults_and_fixed_workflow(tmp_path):
    args = rig.parse_args(["--dataset", "images", "--output_dir", "out"])
    assert args.input_format == "dualfisheye" and args.prior_provider == "loma"
    assert args.dualfish_pinhole_size == 1024 and args.dualfish_bridge_pose_conditioning
    assert args.dualfish_source_max_side == 0
    assert args.dualfish_pinhole_max_size == 2048 and args.dualfish_pinhole_fov == 110
    assert not hasattr(args, "dualfish_work_size")
    assert args.dualfish_sequence_order == "temporal"
    assert args.dualfish_input_type == "images"
    assert args.dualfish_profile == "panorama"
    assert not args.dualfish_ground_camera
    assert not args.bae_matrix_free_normal
    assert not args.dualfish_initial_rig_path
    assert not args.dualfish_insv_calibration_path
    assert not args.dualfish_insv_mapping_json
    for sequence_order in ("temporal", "appearance"):
        path = tmp_path / f"dualfish_{sequence_order}.yaml"
        path.write_text(
            "prior:\n  provider: loma\ninput:\n  format: dualfisheye\n"
            f"dualfisheye:\n  sequence_order: {sequence_order}\n"
            "bae:\n  optimize_intrinsics: false\n"
        )
        assert rig.flatten(rig.load_config(path))["dualfish_sequence_order"] == sequence_order
    path = tmp_path / "bad_dualfish_order.yaml"
    path.write_text("dualfisheye:\n  sequence_order: shuffled\n")
    with pytest.raises(ValueError, match="dualfisheye.sequence_order"):
        rig.load_config(path)
    for text in ("input:\n  format: pinhole\n",
                 "prior:\n  provider: vggsfm\n",
                 "prior:\n  provider: loma\npipeline:\n  input_order: unordered\ninput:\n  format: dualfisheye\n"):
        path = tmp_path / "unsupported.yaml"
        path.write_text(text)
        with pytest.raises(ValueError, match="requires"):
            rig.load_config(path)


def test_insv_config_selects_uniform_video_sampling():
    args = rig.parse_args([
        "--dataset", "capture.insv", "--output_dir", "out", "--config",
        str(rig.DEFAULT_CONFIG.with_name("dualfisheye_insv.yaml")),
    ])
    assert args.input_format == "dualfisheye" and args.dualfish_input_type == "insv"
    assert args.dualfish_max_frame_pairs == 200
    assert args.dualfish_sampling_fps == 0
    assert args.subsample == 1 and args.num_images == -1
    assert not args.dualfish_insv_companion_path
    assert not args.dualfish_insv_calibration_path


def test_dualfisheye_projection_controls_are_explicit_and_strict(tmp_path):
    config = yaml.safe_load((rig.DEFAULT_CONFIG).read_text())
    config["dualfisheye"].update({"source_max_side": 1920, "pinhole_size": 1536,
                                 "pinhole_max_size": 1536, "pinhole_fov": 90.0})
    path = tmp_path / "projection.yaml"
    path.write_text(yaml.safe_dump(config))
    args = rig.parse_args(["--config", str(path), "--dataset", "images", "--output_dir", "out"])
    assert args.dualfish_source_max_side == 1920
    assert args.dualfish_pinhole_size == args.dualfish_pinhole_max_size == 1536
    assert args.dualfish_pinhole_fov == 90.0
    config["dualfisheye"].update({"pinhole_size": 0, "pinhole_max_size": 0, "source_max_side": 0})
    path.write_text(yaml.safe_dump(config))
    assert rig.flatten(rig.load_config(path))["dualfish_pinhole_size"] == 0
    assert rig.flatten(rig.load_config(path))["dualfish_pinhole_max_size"] == 0


@pytest.mark.parametrize("field,value", [
    ("work_size", 1024), ("source_max_side", -1), ("pinhole_size", -1),
    ("pinhole_max_size", -1), ("pinhole_fov", 0), ("pinhole_fov", 180),
    ("pinhole_fov", float("nan")), ("source_max_side", True), ("pinhole_size", 1024.0),
])
def test_dualfisheye_projection_invalid_config_rejected_before_models(tmp_path, field, value):
    config = yaml.safe_load((rig.DEFAULT_CONFIG).read_text())
    config["dualfisheye"][field] = value
    path = tmp_path / "invalid_projection.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError):
        rig.load_config(path)


def test_dualfisheye_manual_size_cannot_silently_exceed_output_cap(tmp_path):
    config = yaml.safe_load((rig.DEFAULT_CONFIG).read_text())
    config["dualfisheye"].update({"pinhole_size": 2049, "pinhole_max_size": 2048})
    path = tmp_path / "capped_projection.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="exceeds pinhole_max_size"):
        rig.load_config(path)


@pytest.mark.parametrize("input_format,provider", [("pinhole", "vggsfm"), ("pinhole", "loma"), ("dualfisheye", "loma")])
@pytest.mark.parametrize("enabled", [False, True])
def test_matrix_free_normal_is_a_shared_bae_option(tmp_path, input_format, provider, enabled):
    from ffba.config import save_resolved_config

    path = tmp_path / "matrix_free.yaml"
    path.write_text(yaml.safe_dump({
        "prior": {"provider": provider}, "input": {"format": input_format},
        "bae": {"matrix_free_normal": enabled, "optimize_intrinsics": False},
    }))
    parse = rig.parse_args if input_format == "dualfisheye" else parse_args
    args = parse(["--dataset", "images", "--output_dir", str(tmp_path), "--config", str(path)])
    assert args.bae_matrix_free_normal == enabled
    assert not hasattr(args, "dualfish_bae_matrix_free_normal")
    if input_format == "pinhole":
        refine_args = _make_refine_args(GluemapSpvRefineConfig.from_namespace(args))
        assert refine_args.bae_matrix_free_normal == enabled
    save_resolved_config(args, tmp_path)
    saved = yaml.safe_load((tmp_path / "resolved_config.yaml").read_text())
    assert saved["bae"]["matrix_free_normal"] == enabled
    assert saved["input"]["format"] == input_format
    assert ("dualfisheye" in saved) == (input_format == "dualfisheye")
    assert ("vggsfm" in saved["prior"]) == (input_format == "pinhole")


def test_matrix_free_preset_and_legacy_config_migration(tmp_path):
    assert not flatten(load_config())["bae_matrix_free_normal"]
    assert rig.flatten(rig.load_config(rig.DEFAULT_CONFIG.with_name("dualfisheye_drone.yaml")))["bae_matrix_free_normal"]
    path = tmp_path / "old.yaml"
    path.write_text("dualfisheye:\n  bae_matrix_free_normal: true\n")
    with pytest.raises(ValueError, match="Unknown configuration field: dualfisheye.bae_matrix_free_normal"):
        rig.load_config(path)
    path.write_text("bae:\n  matrix_free_normal: 'true'\n")
    with pytest.raises(ValueError, match="Invalid type for bae.matrix_free_normal"):
        load_config(path)


def test_sky_is_optional_and_shared_by_both_input_formats(tmp_path):
    assert not flatten(load_config())["sky_enabled"]
    path = tmp_path / "sky.yaml"
    path.write_text(yaml.safe_dump({"sky": {"enabled": True, "model_dir": "/models/skyseg.onnx"}}))
    for parse in (parse_args, rig.parse_args):
        args = parse(["--dataset", "images", "--output_dir", "out", "--config", str(path)])
        assert args.sky_enabled and args.sky_model_dir == "/models/skyseg.onnx"
        assert args.sky_threshold == pytest.approx(32 / 255)


def test_person_switch_is_shared_and_dual_presets_preserve_exclusion(tmp_path):
    defaults = flatten(load_config())
    assert not defaults["person_enabled"] and defaults["person_detector"] == "yolov8n.pt"
    for path in rig.DEFAULT_CONFIG.parent.glob("dualfisheye*.yaml"):
        assert rig.flatten(rig.load_config(path))["person_enabled"]
    for enabled in (False, True):
        path = tmp_path / "person.yaml"
        path.write_text(yaml.safe_dump({"person": {"enabled": enabled, "detector": "custom.pt"}}))
        args = parse_args(["--dataset", "images", "--output_dir", "out", "--config", str(path)])
        assert args.person_enabled == enabled and args.person_detector == "custom.pt"
    path.write_text("person:\n  enabled: true\n  detector: ''\n")
    with pytest.raises(ValueError, match="person.detector"):
        load_config(path)
    path.write_text("dualfisheye:\n  detector: old.pt\n")
    with pytest.raises(ValueError, match="Unknown configuration field"):
        load_config(path)


@pytest.mark.parametrize("field,value,message", [
    ("threshold", 1.1, "threshold must be between"),
    ("threshold", True, "Invalid type"),
    ("model_dir", "", "model_dir must name"),
])
def test_sky_configuration_fails_before_gpu_or_optional_imports(tmp_path, field, value, message):
    path = tmp_path / "sky.yaml"
    path.write_text(yaml.safe_dump({"sky": {"enabled": True, field: value}}))
    with pytest.raises(ValueError, match=message):
        load_config(path)
    with pytest.raises(ValueError, match=message):
        rig.load_config(path)


def test_insv_config_accepts_uncapped_timestamp_sampling(tmp_path):
    config = yaml.safe_load((rig.DEFAULT_CONFIG.with_name("dualfisheye_insv.yaml")).read_text())
    config["dualfisheye"].update({"sampling_fps": 1, "max_frame_pairs": -1})
    path = tmp_path / "uncapped_insv.yaml"
    path.write_text(yaml.safe_dump(config))
    args = rig.parse_args(["--dataset", "capture.insv", "--output_dir", "out", "--config", str(path)])
    assert args.dualfish_sampling_fps == 1
    assert args.dualfish_max_frame_pairs == -1
    assert args.subsample == 1 and args.num_images == -1


@pytest.mark.parametrize("mapping", ["", "existing_frames_mapping.json"])
def test_existing_fisheye_frames_accept_insv_calibration_with_optional_mapping(tmp_path, mapping):
    config = yaml.safe_load((rig.DEFAULT_CONFIG).read_text())
    config.setdefault("dualfisheye", {}).update({
        "insv_calibration_path": "calibration.insv",
        "insv_mapping_json": mapping,
    })
    path = tmp_path / "images_with_insv.yaml"
    path.write_text(yaml.safe_dump(config))
    args = rig.parse_args(["--dataset", "images", "--output_dir", "out", "--config", str(path)])
    assert args.dualfish_input_type == "images"
    assert args.dualfish_insv_calibration_path == "calibration.insv"
    assert args.dualfish_insv_mapping_json == mapping
    assert not args.dualfish_insv_companion_path


@pytest.mark.parametrize("ground_camera", ["camera1", "camera2"])
@pytest.mark.parametrize("rig_path", ["", "rig.json"])
def test_drone_configuration_selects_ground_lens_with_optional_shared_rig(tmp_path, ground_camera, rig_path):
    config = yaml.safe_load((rig.DEFAULT_CONFIG).read_text())
    config.setdefault("dualfisheye", {}).update({
        "profile": "drone", "ground_camera": ground_camera, "initial_rig_path": rig_path,
    })
    path = tmp_path / "drone.yaml"
    path.write_text(yaml.safe_dump(config))
    args = rig.parse_args(["--dataset", "images", "--output_dir", "out", "--config", str(path)])
    assert args.dualfish_profile == "drone"
    assert args.dualfish_ground_camera == ground_camera
    assert args.dualfish_initial_rig_path == rig_path


def test_insv_cli_preserves_the_sibling_directory_of_a_symlink(tmp_path):
    source = tmp_path / "original.insv"
    source.touch()
    folder = tmp_path / "paired"
    folder.mkdir()
    link = folder / "VID_sample_00_001.insv"
    link.symlink_to(source)
    args = rig.parse_args([
        "--dataset", str(link), "--output_dir", str(tmp_path / "out"), "--config",
        str(rig.DEFAULT_CONFIG.with_name("dualfisheye_insv.yaml")),
    ])
    assert args.dataset == str(link.absolute())


@pytest.mark.parametrize("override,message", [
    ("dualfisheye:\n  input_type: video\n", "input_type"),
    ("dualfisheye:\n  input_type: insv\n  max_frame_pairs: 2\n", "at least 3"),
    ("dualfisheye:\n  input_type: insv\n  max_frame_pairs: true\n", "max_frame_pairs"),
    ("dualfisheye:\n  input_type: insv\n  max_frame_pairs: -1\n", "positive.*sampling_fps"),
    ("dualfisheye:\n  input_type: insv\n  sampling_fps: -1\n", "sampling_fps must be nonnegative"),
    ("dualfisheye:\n  input_type: insv\n  sampling_fps: true\n", "sampling_fps"),
    ("dualfisheye:\n  input_type: insv\n  sampling_fps: .nan\n", "finite float"),
    ("dualfisheye:\n  sampling_fps: 1\n", "sampling_fps requires"),
    ("dualfisheye:\n  profile: drone\n", "requires explicit ground_camera"),
    ("dualfisheye:\n  ground_camera: camera1\n", "require.*profile=drone"),
    ("dualfisheye:\n  initial_rig_path: rig.json\n", "require.*profile=drone"),
    ("dualfisheye:\n  profile: guess\n", "profile must be one of"),
    ("dualfisheye:\n  profile: drone\n  ground_camera: auto\n", "ground_camera must be one of"),
    ("dualfisheye:\n  initialization_strategy: front_only\n", "Unknown configuration field"),
    ("dualfisheye:\n  initialization_projection: estimated\n", "Unknown configuration field"),
    ("dualfisheye:\n  input_type: insv\ninput:\n  subsample: 2\n", "uniform sampling"),
    ("dualfisheye:\n  input_type: insv\ninput:\n  num_images: 50\n", "uniform sampling"),
    ("dualfisheye:\n  insv_companion_path: other.insv\n", "require"),
    ("dualfisheye:\n  insv_mapping_json: mapping.json\n", "requires insv_calibration_path"),
    (("dualfisheye:\n  input_type: insv\n  insv_calibration_path: calibration.insv\n"
      "  insv_mapping_json: mapping.json\n"), "reads calibration from dataset"),
    ("dualfisheye:\n  calibration_source: auto\n", "Unknown configuration field"),
])
def test_dualfisheye_input_policy_rejects_ambiguous_settings(tmp_path, override, message):
    config = yaml.safe_load((rig.DEFAULT_CONFIG).read_text())
    supplied = yaml.safe_load(override)
    for key, value in supplied.items():
        config.setdefault(key, {}).update(value)
    path = tmp_path / "dualfisheye.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match=message):
        rig.load_config(path)


def test_dino_order_keeps_image_identity_and_valid_owners():
    similarity = np.array(
        [
            [0.0, 0.1, 0.9, 0.2],
            [0.1, 0, 0.2, 0.8],
            [0.9, 0.2, 0, 0.7],
            [0.2, 0.8, 0.7, 0],
        ]
    )
    original = similarity.copy()
    order = build_scheduling_order(similarity, "unordered")
    assert sorted(order) == list(range(4))
    assert order != list(range(4))
    assert order == build_scheduling_order(similarity, "unordered")
    np.testing.assert_array_equal(similarity, original)
    edges = [[order[i], order[i + 1]] for i in range(3)]
    selected = select_sift_first_centers(4, edges, 2, order=order)
    assert selected["selected_centers"] == order[::2]
    assert selected["owner"][order[1]] == order[0]
    assert selected["owner"][order[3]] == order[2]
    for record in selected["frames"]:
        assert record["owner"] == selected["owner"][record["image_index"]]
    ordered = select_sift_first_centers(4, [[0, 1], [1, 2], [2, 3]], 2)
    assert ordered == select_sift_first_centers(
        4, [[0, 1], [1, 2], [2, 3]], 2, order=[0, 1, 2, 3]
    )
    with pytest.raises(ValueError, match="permutation"):
        select_sift_first_centers(4, [], 2, order=[0, 0, 2, 3])


def test_unordered_never_promotes_dino_neighbors_to_temporal_pairs():
    args = parse_args(
        ["--dataset", "images", "--output_dir", "out", "--input_order", "unordered"]
    )
    pairs, stats = build_sift_candidate_pairs([[0, 3]], 4, args.sift_temporal_window)
    np.testing.assert_array_equal(pairs, [[0, 3]])
    assert stats["temporal_pair_count"] == 0


@pytest.mark.parametrize(
    "requested,has_depth,effective",
    [
        ("projected_overlap", True, "projected_overlap"),
        ("projected_overlap", False, "sift_pose_dino"),
        ("sift_pose_dino", True, "sift_pose_dino"),
        ("sift_pose_dino", False, "sift_pose_dino"),
    ],
)
def test_depth_fallback_is_explicit(requested, has_depth, effective):
    result = resolve_group_strategy(requested, has_depth)
    assert result["requested_strategy"] == requested
    assert result["effective_strategy"] == effective
    assert bool(result["fallback_reason"]) == (requested != effective)


@pytest.mark.parametrize("entry", ["run.py", "run_dualfisheye.py"])
def test_help_does_not_require_torch(entry):
    root = Path(__file__).resolve().parents[1]
    code = ("import sys,runpy; sys.modules['torch']=None; sys.argv=sys.argv[1:]; "
            "runpy.run_path(sys.argv[0],run_name='__main__')")
    result = subprocess.run(
        [sys.executable, "-c", code, entry, "--help"], cwd=root, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    for flag in ("--ff_provider {pi3x,solv3r,vggt_omega}", "--prior_provider", "--input_order", "--prior_transforms_json"):
        assert (flag in result.stdout) == (entry == "run.py")
    assert "--mode" not in result.stdout
    assert "--ba_backend" not in result.stdout
