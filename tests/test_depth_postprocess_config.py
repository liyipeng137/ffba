import pytest
import yaml

from ffba.config import flatten, load_config, parse_args


def test_depth_postprocess_is_opt_in_and_roundtrips_nested_settings(tmp_path):
    assert not flatten(load_config())["depth_postprocess_enabled"]
    path = tmp_path / "depth.yaml"
    path.write_text(yaml.safe_dump({"depth_postprocess": {"enabled": True, "mode": "affine",
        "detector": {"max_frac": .2}, "lingbot": {"use_fp16": False}}}))
    args = parse_args(["--config", str(path), "--dataset", "frames", "--output_dir", "out"])
    assert args.depth_postprocess_mode == "affine"
    assert args.depth_postprocess_detector_max_frac == .2
    assert not args.depth_postprocess_lingbot_use_fp16
    assert args.depth_postprocess_fusion_admission_enabled
    assert args.depth_postprocess_fusion_admission_max_median_rel == .03
    assert args.depth_postprocess_fusion_admission_grid_size == 8
    assert args.depth_postprocess_fusion_admission_min_grid_coverage == .125
    with pytest.raises(SystemExit):
        parse_args(["--config", str(path), "--dataset", "frames", "--output_dir", "out",
                    "--prior_transforms_json", "poses.json"])


@pytest.mark.parametrize("setting,value", [("min_anchors", 0), ("clamp", .5),
    ("depth_min", -1), ("depth_max", .01), ("mode", "unknown"),
    ("tsdf.voxel_length", 0), ("detector.max_frac", 1.2),
    ("projection.sparsify_stride", 0), ("detector.min_obs", 1), ("detector.sep_ratio", .5),
    ("fusion_admission.min_anchors", 0), ("fusion_admission.min_shared_anchors", 0),
    ("fusion_admission.min_track_views", 1), ("fusion_admission.grid_size", 0),
    ("fusion_admission.min_grid_coverage", 1.1),
    ("fusion_admission.max_median_rel", -.01), ("fusion_admission.max_p90_rel", .01)])
def test_depth_postprocess_rejects_invalid_parameters(tmp_path, setting, value):
    options = {}
    cursor = options
    parts = setting.split(".")
    for part in parts[:-1]:
        cursor[part] = {}
        cursor = cursor[part]
    cursor[parts[-1]] = value
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump({"depth_postprocess": options}))
    with pytest.raises(ValueError):
        load_config(path)


def test_depth_postprocess_rejects_dualfisheye_input(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump({"input": {"format": "dualfisheye"},
        "pipeline": {"mode": "lite"}, "depth_postprocess": {"enabled": True}}))
    with pytest.raises(ValueError, match="pinhole"):
        load_config(path)
