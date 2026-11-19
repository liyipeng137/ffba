"""Standalone depth settings and their separation from reconstruction."""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from ffba.config import load_config as load_reconstruction_config
from ffba.depth.config import flatten, load_config


def _override(tmp_path, section, field, value):
    options = {}
    cursor = options
    parts = field.split(".")
    for name in parts[:-1]:
        cursor[name] = {}
        cursor = cursor[name]
    cursor[parts[-1]] = value
    path = tmp_path / "depth.yaml"
    path.write_text(yaml.safe_dump({section: options}))
    return path


@pytest.mark.parametrize("section,field,value", [
    ("depth_postprocess", "mode", "scalar"), ("global_depth", "long_side", 560),
])
def test_reconstruction_rejects_depth_sections(tmp_path, section, field, value):
    assert section not in load_reconstruction_config()
    with pytest.raises(ValueError, match=f"Unknown configuration field: {section}"):
        load_reconstruction_config(_override(tmp_path, section, field, value))


def test_standalone_depth_roundtrips_nested_settings(tmp_path):
    assert load_config()["depth_postprocess"]["mode"] == "scalar"
    path = tmp_path / "depth.yaml"
    path.write_text(yaml.safe_dump({"depth_postprocess": {"mode": "affine",
        "detector": {"max_frac": .2}, "lingbot": {"use_fp16": False}}}))
    values = flatten(load_config(path))
    assert values["depth_postprocess_mode"] == "affine"
    assert values["depth_postprocess_detector_max_frac"] == .2
    assert not values["depth_postprocess_lingbot_use_fp16"]
    assert values["depth_postprocess_fusion_admission_enabled"]
    assert values["depth_postprocess_fusion_admission_max_median_rel"] == .03
    assert values["depth_postprocess_fusion_admission_grid_size"] == 8
    assert values["depth_postprocess_fusion_admission_min_grid_coverage"] == .125


@pytest.mark.parametrize("setting,value", [("min_anchors", 0), ("clamp", .5),
    ("depth_min", -1), ("depth_max", .01), ("mode", "unknown"),
    ("tsdf.voxel_length", 0), ("detector.max_frac", 1.2),
    ("projection.sparsify_stride", 0), ("detector.min_obs", 1), ("detector.sep_ratio", .5),
    ("fusion_admission.min_anchors", 0), ("fusion_admission.min_shared_anchors", 0),
    ("fusion_admission.min_track_views", 1), ("fusion_admission.grid_size", 0),
    ("fusion_admission.min_grid_coverage", 1.1),
    ("fusion_admission.max_median_rel", -.01), ("fusion_admission.max_p90_rel", .01)])
def test_depth_postprocess_rejects_invalid_parameters(tmp_path, setting, value):
    with pytest.raises(ValueError):
        load_config(_override(tmp_path, "depth_postprocess", setting, value))


@pytest.mark.parametrize("settings", [
    "prior:\n  provider: loma\n",
    "depth_postprocess:\n  enabled: true\n",
    "depth_postprocess:\n  mode: affine\n  mode: scalar\n",
])
def test_depth_schema_rejects_reconstruction_fields_obsolete_switch_and_duplicates(tmp_path, settings):
    path = tmp_path / "bad.yaml"
    path.write_text(settings)
    with pytest.raises(ValueError):
        load_config(path)


def test_global_depth_defaults_are_manual_and_mesh_is_optional():
    values = flatten(load_config())
    assert values["global_depth_checkpoint"] == "yyfz233/Pi3X"
    assert (values["global_depth_block_size"], values["global_depth_context"],
            values["global_depth_long_side"], values["global_depth_seed"]) == (64, 16, 504, 42)
    assert not values["global_depth_repair_enabled"]
    assert values["global_depth_quality_max_drop_ratio"] == .05
    assert values["global_depth_quality_gross_rel_threshold"] == .20
    assert values["global_depth_quality_gross_bad_ratio"] == .60
    assert values["global_depth_quality_min_gross_coverage"] == .50
    assert "global_depth_quality_max_fusion_rounds" not in values
    assert values["global_depth_quality_min_anchors"] == 50
    assert values["global_depth_quality_grid_size"] == 8
    assert values["global_depth_quality_min_grid_coverage"] == .125
    assert values["global_depth_tsdf_voxel_length"] == .02
    assert values["global_depth_tsdf_sdf_trunc"] == .06
    assert values["global_depth_tsdf_enabled"]
    assert (values["global_depth_tsdf_depth_min"], values["global_depth_tsdf_depth_max"]) == (.05, 20.)
    assert "global_depth_enabled" not in values
    assert "global_depth_quality_enabled" not in values
    assert "global_depth_export_validmask" not in values
    assert "depth_postprocess_enabled" not in values
    assert "prior_provider" not in values


def test_global_depth_partial_override_flattens_and_reuses_runtime_and_depth_options(tmp_path):
    path = tmp_path / "global.yaml"
    path.write_text(yaml.safe_dump({
        "runtime": {"device": "cpu"},
        "global_depth": {"checkpoint": "/missing/offline/model.safetensors", "block_size": 32, "long_side": 560,
                         "context": 8, "quality": {"max_drop_ratio": .02, "neighbors": 4},
                         "tsdf": {"enabled": False}},
        "depth_postprocess": {"min_anchors": 12, "clamp": 1.2},
    }))
    args = SimpleNamespace(**flatten(load_config(path)))
    assert args.global_depth_checkpoint == "/missing/offline/model.safetensors"
    assert (args.global_depth_block_size, args.global_depth_context) == (32, 8)
    assert args.global_depth_long_side == 560
    assert not args.global_depth_tsdf_enabled and args.global_depth_tsdf_depth_max == 20.
    assert args.global_depth_quality_max_drop_ratio == .02
    assert args.global_depth_quality_neighbors == 4
    assert args.global_depth_quality_min_support_views == 2
    assert args.device == "cpu"
    assert args.depth_postprocess_min_anchors == 12 and args.depth_postprocess_clamp == 1.2
    assert flatten(load_config())["global_depth_block_size"] == 64


@pytest.mark.parametrize("field,value", [
    ("checkpoint", " "), ("block_size", 1), ("block_size", True), ("context", -1),
    ("context", 64), ("long_side", 500), ("long_side", 0), ("seed", -1), ("seed", 2**32),
    ("quality.max_drop_ratio", -.01), ("quality.max_drop_ratio", 1.1),
    ("quality.max_fusion_rounds", 3),
    ("quality.min_anchors", 0), ("quality.grid_size", 0),
    ("quality.min_grid_coverage", 0), ("quality.min_grid_coverage", 1.1), ("quality.max_median_rel", .2),
    ("quality.max_p90_rel", .01), ("quality.sample_long_side", 0),
    ("quality.neighbors", 1), ("quality.min_support_views", 0), ("quality.min_support_views", 1),
    ("quality.min_valid_ratio", -1), ("quality.min_valid_ratio", 0),
    ("quality.min_evaluated_ratio", 0), ("quality.min_evaluated_ratio", 1.1),
    ("quality.rel_threshold", 0), ("quality.rel_threshold", 1), ("quality.pixel_threshold", 0),
    ("quality.min_overlap_pixels", 0), ("quality.max_inconsistent_ratio", 1.1),
    ("quality.rel_threshold", float("nan")), ("tsdf.voxel_length", 0),
    ("tsdf.sdf_trunc", -.1), ("tsdf.depth_min", -1), ("tsdf.depth_max", .01),
    ("tsdf.min_valid_pixels", 0), ("repair.enabled", "false"),
    ("quality.enabled", False), ("tsdf.enabled", "false"), ("export_validmask", False),
])
def test_global_depth_invalid_values_fail_before_runtime(tmp_path, field, value):
    with pytest.raises(ValueError):
        load_config(_override(tmp_path, "global_depth", field, value))


def test_global_depth_allows_zero_context_zero_drop_and_uint32_seed(tmp_path):
    path = tmp_path / "edge.yaml"
    path.write_text(yaml.safe_dump({"global_depth": {
        "context": 0, "seed": 2**32 - 1, "quality": {"max_drop_ratio": 0},
        "tsdf": {"depth_min": 0},
    }}))
    values = flatten(load_config(path))
    assert values["global_depth_context"] == 0
    assert values["global_depth_quality_max_drop_ratio"] == 0
    assert values["global_depth_seed"] == 2**32 - 1
    assert values["global_depth_tsdf_depth_min"] == 0


@pytest.mark.parametrize("field", ["gross_rel_threshold", "gross_bad_ratio", "min_gross_coverage"])
@pytest.mark.parametrize("value", [-.01, 1.01])
def test_gross_thresholds_reject_out_of_range_values(tmp_path, field, value):
    with pytest.raises(ValueError, match=field):
        load_config(_override(tmp_path, "global_depth", "quality." + field, value))


@pytest.mark.parametrize("value", [0, 1])
def test_gross_thresholds_allow_closed_interval_boundaries(tmp_path, value):
    quality = dict.fromkeys(("gross_rel_threshold", "gross_bad_ratio", "min_gross_coverage"), value)
    path = tmp_path / "depth.yaml"
    path.write_text(yaml.safe_dump({"global_depth": {"quality": quality}}))
    values = flatten(load_config(path))
    assert all(values["global_depth_quality_" + field] == value for field in quality)


def test_global_depth_repair_uses_existing_lingbot_configuration_only_when_enabled(tmp_path):
    path = tmp_path / "repair.yaml"
    path.write_text(yaml.safe_dump({"depth_postprocess": {"lingbot": {"model": ""}}}))
    values = flatten(load_config(path))
    assert not values["global_depth_repair_enabled"]
    assert values["depth_postprocess_lingbot_model"] == ""
    path.write_text(yaml.safe_dump({"global_depth": {"repair": {"enabled": True}},
                                   "depth_postprocess": {"lingbot": {"model": ""}}}))
    with pytest.raises(ValueError, match="global_depth.repair.enabled"):
        load_config(path)
    path.write_text(yaml.safe_dump({"global_depth": {"repair": {"enabled": True}},
                                   "depth_postprocess": {"lingbot": {"model": "/not/installed/model.pt"}}}))
    assert flatten(load_config(path))["global_depth_repair_enabled"]


def test_global_depth_configuration_does_not_import_optional_models():
    code = """
import builtins
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in {'torch', 'huggingface_hub', 'mdm', 'open3d'}:
        raise RuntimeError('Unexpected optional model import: ' + name)
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
from ffba.depth.config import flatten, load_config
assert not flatten(load_config())['global_depth_repair_enabled']
from ffba.config import parse_args
args = parse_args(['--dataset', 'images', '--output_dir', 'out',
                   '--prior_transforms_json', 'transforms.json'])
assert not hasattr(args, "depth_postprocess_enabled")
"""
    result = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
