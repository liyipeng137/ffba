"""Selection and early validation for the pose/K-only SOLV3R provider."""

import os
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from ffba.config import flatten, load_config, parse_args, save_resolved_config


ROOT = Path(__file__).resolve().parents[1]


def override(tmp_path, values):
    path = tmp_path / "solv3r.yaml"
    path.write_text(yaml.safe_dump(values))
    return path


def test_default_provider_and_solv3r_budget_are_from_yaml():
    args = parse_args(["--dataset", "images", "--output_dir", "out"])
    assert args.feedforward_model == "pi3x"
    assert args.solv3r_calls == 64 and not hasattr(args, "solv3r_long_side")
    assert args.solv3r_checkpoint == "jgkwak/solv3r"


def test_solv3r_override_reaches_runtime_and_metadata(tmp_path):
    path = override(tmp_path, {"initialization": {"feedforward": {
        "model": "solv3r", "solv3r": {"checkpoint": "/missing/model.safetensors", "calls": 32},
    }}})
    args = parse_args(["--config", str(path), "--dataset", "images", "--output_dir", str(tmp_path)])
    assert args.feedforward_model == "solv3r"
    assert args.solv3r_calls == 32 and not hasattr(args, "solv3r_long_side")
    assert args.solv3r_checkpoint == "/missing/model.safetensors"
    save_resolved_config(args, tmp_path)
    saved = yaml.safe_load((tmp_path / "resolved_config.yaml").read_text())
    assert saved["run"]["feedforward_model"] == "solv3r"
    assert saved["initialization"]["feedforward"]["solv3r"]["calls"] == 32
    assert flatten(load_config())["solv3r_calls"] == 64


@pytest.mark.parametrize("field,value", [
    ("calls", 0), ("calls", -1), ("calls", True), ("calls", "64"),
    ("long_side", 504),
    ("checkpoint", ""), ("checkpoint", "  "), ("checkpoint", False),
    ("call", 64),
])
def test_invalid_solv3r_config_fails_before_loading_models(tmp_path, field, value):
    path = override(tmp_path, {"initialization": {"feedforward": {
        "model": "solv3r", "solv3r": {field: value},
    }}})
    with pytest.raises(ValueError):
        load_config(path)


def test_unknown_provider_rejected(tmp_path):
    path = override(tmp_path, {"initialization": {"feedforward": {"model": "unknown"}}})
    with pytest.raises(ValueError, match="initialization.feedforward.model"):
        load_config(path)


@pytest.mark.parametrize("multiple,valid", [(14, True), (28, True), (16, False), (7, False)])
def test_solv3r_uses_a_patch_compatible_ffba_low_grid(tmp_path, multiple, valid):
    path = override(tmp_path, {"initialization": {"feedforward": {"model": "solv3r"}},
                               "input": {"stage1_multiple": multiple, "stage1_downscale_n": 3}})
    if valid:
        args = parse_args(["--config", str(path), "--dataset", "images", "--output_dir", "out"])
        assert args.stage1_multiple == multiple and args.stage1_downscale_n == 3
        assert not hasattr(args, "solv3r_long_side")
    else:
        with pytest.raises(ValueError, match="input.stage1_multiple divisible by 14"):
            load_config(path)


def test_removed_long_side_does_not_change_manual_global_depth_config(tmp_path):
    path = override(tmp_path, {"initialization": {"feedforward": {"model": "solv3r"}},
                               "global_depth": {"long_side": 560}})
    args = parse_args(["--config", str(path), "--dataset", "images", "--output_dir", "out"])
    assert args.global_depth_long_side == 560


def test_diagnostic_depth_cannot_enable_ba_depth_postprocess(tmp_path):
    path = override(tmp_path, {"initialization": {"feedforward": {"model": "solv3r"}},
                               "depth_postprocess": {"enabled": True}})
    with pytest.raises(ValueError, match="SOLV3R depth is diagnostic-only"):
        load_config(path)


@pytest.mark.parametrize("model", ["solv3r", "vggt_omega"])
def test_dualfisheye_keeps_pi3x_initialization(tmp_path, model):
    path = override(tmp_path, {"initialization": {"feedforward": {"model": model}},
        "input": {"format": "dualfisheye", "stage1_multiple": 16 if model == "vggt_omega" else 14},
        "pipeline": {"mode": "lite"}, "bae": {"optimize_intrinsics": False}})
    with pytest.raises(ValueError, match="Dual-fisheye requires initialization.feedforward.model=pi3x"):
        load_config(path)


def test_omega_requires_explicit_sixteen_pixel_grid(tmp_path):
    values = {"initialization": {"feedforward": {"model": "vggt_omega"}}}
    path = override(tmp_path, values)
    with pytest.raises(ValueError, match="input.stage1_multiple=16"):
        load_config(path)
    values["input"] = {"stage1_multiple": 16}
    path = override(tmp_path, values)
    args = parse_args(["--config", str(path), "--dataset", "images", "--output_dir", "out"])
    assert args.feedforward_model == "vggt_omega" and args.stage1_multiple == 16


@pytest.mark.parametrize("prior", [False, True])
def test_solv3r_configuration_does_not_import_or_validate_model_dependencies(tmp_path, prior):
    path = override(tmp_path, {"initialization": {"feedforward": {
        "model": "solv3r", "solv3r": {"checkpoint": "/does/not/exist/model.safetensors"},
    }}})
    argv = ["--config", str(path), "--dataset", "images", "--output_dir", str(tmp_path)]
    if prior:
        argv += ["--prior_transforms_json", "transforms.json"]
    script = """
import importlib.abc, json, sys
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] in {'torch', 'solv3r', 'huggingface_hub', 'safetensors'}:
            raise AssertionError('Unexpected model dependency import: ' + name)
sys.meta_path.insert(0, Guard())
from ffba.config import parse_args, save_resolved_config
args = parse_args(json.loads(sys.argv[1]))
assert args.feedforward_model == 'solv3r'
save_resolved_config(args, args.output_dir)
"""
    import json

    result = subprocess.run([sys.executable, "-c", script, json.dumps(argv)], cwd=ROOT,
                            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    saved = yaml.safe_load((tmp_path / "resolved_config.yaml").read_text())
    assert saved["run"]["feedforward_model"] == (None if prior else "solv3r")
    assert saved["run"]["initial_geometry_source"] == ("prior_pose" if prior else "feedforward")
