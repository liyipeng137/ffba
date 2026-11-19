"""Process-entry contracts for the Pi3X CUDA allocator policy, without CUDA."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
ALLOCATOR_NAMES = ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF")
DEFAULT = {"PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:1024"}
MARKER = "ALLOCATOR_ENTRY_RESULT="

# Exercise the real run.py/parser/runtime in a fresh interpreter. Only the heavy
# GPU pipeline module is replaced. Its loader observes the environment at the
# import boundary, so setting the default inside run_pipeline would be too late.
ENTRY_PROBE = r'''
import importlib.abc
import importlib.util
import json
import os
from pathlib import Path
import runpy
import sys

payload = json.loads(sys.argv[1])
names = ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF")
snapshot = lambda: {name: os.environ[name] for name in names if name in os.environ}
initial = snapshot()
assert "torch" not in sys.modules
observed = {}

class PipelineLoader(importlib.abc.Loader):
    def create_module(self, spec):
        return None

    def exec_module(self, module):
        assert not payload["help"], "--help imported a GPU pipeline"
        assert "torch" not in sys.modules, "torch was imported before GPU pipeline"
        observed["at_pipeline_import"] = snapshot()
        observed["pipeline_module"] = module.__name__

        def run_pipeline(args):
            assert "torch" not in sys.modules
            observed["report"] = args.pi3x_cuda_allocator
            observed["device"] = args.device
            observed["prior"] = args.prior_transforms_json
            if payload["save_metadata"]:
                from ffba.config import save_resolved_config
                import yaml
                Path(args.output_dir).mkdir(parents=True, exist_ok=True)
                save_resolved_config(args, args.output_dir)
                saved = yaml.safe_load(Path(args.output_dir, "resolved_config.yaml").read_text())
                observed["saved_report"] = saved["run"]["pi3x_cuda_allocator"]
        module.run_pipeline = run_pipeline

class ImportGuard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "torch" or fullname.startswith("torch."):
            raise AssertionError("Entry/allocator policy must not import torch")
        if fullname in ("ffba.pipeline", "ffba.dualfisheye.pipeline"):
            return importlib.util.spec_from_loader(fullname, PipelineLoader())

sys.meta_path.insert(0, ImportGuard())
sys.argv = ["run.py", *payload["argv"]]
try:
    runpy.run_path(str(Path.cwd() / "run.py"), run_name="__main__")
except SystemExit as exc:
    assert payload["help"] and exc.code == 0, f"Unexpected SystemExit: {exc}"
else:
    assert not payload["help"]
    assert "at_pipeline_import" in observed
assert "torch" not in sys.modules
observed.update(initial_env=initial, final_env=snapshot())
print("ALLOCATOR_ENTRY_RESULT=" + json.dumps(observed, sort_keys=True))
'''


def invoke_entry(tmp_path, *, environment=None, device="cuda", prior=False,
                 dual=False, help_only=False, save_metadata=False, model="pi3x"):
    config = tmp_path / "entry_config.yaml"
    config.write_text(
        f"runtime:\n  device: {device}\n"
        + ("prior:\n  provider: loma\ninput:\n  format: dualfisheye\nbae:\n  optimize_intrinsics: false\n" if dual else "")
        + f"initialization:\n  feedforward:\n    model: {model}\n"
        + ("input:\n  stage1_multiple: 16\n" if model == "vggt_omega" else "")
    )
    argv = ["--help"] if help_only else [
        "--config", str(config), "--dataset", str(tmp_path / "images"),
        "--output_dir", str(tmp_path / "output"),
    ]
    if prior and not help_only:
        argv += ["--prior_transforms_json", str(tmp_path / "transforms.json")]
    env = os.environ.copy()
    # A developer's CUDA allocator settings must never leak into these probes.
    for name in ALLOCATOR_NAMES:
        env.pop(name, None)
    env.update(environment or {})
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    payload = {"argv": argv, "help": help_only, "save_metadata": save_metadata}
    result = subprocess.run(
        [sys.executable, "-c", ENTRY_PROBE, json.dumps(payload)], cwd=ROOT,
        env=env, capture_output=True, text=True, check=False, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    lines = [line for line in result.stdout.splitlines() if line.startswith(MARKER)]
    assert len(lines) == 1, result.stdout
    observed = json.loads(lines[0][len(MARKER):])
    assert observed["initial_env"] == (environment or {})
    return observed, result.stdout


@pytest.mark.parametrize("dual", [False, True], ids=["pinhole", "dualfisheye"])
@pytest.mark.parametrize("device", ["cuda", "cuda:2"])
def test_default_is_applied_before_real_entry_imports_gpu_pipeline(tmp_path, dual, device):
    observed, _ = invoke_entry(tmp_path, device=device, dual=dual)
    assert observed["at_pipeline_import"] == observed["final_env"] == DEFAULT
    assert observed["pipeline_module"] == (
        "ffba.dualfisheye.pipeline" if dual else "ffba.pipeline"
    )
    assert observed["report"] == {
        "env_var": "PYTORCH_CUDA_ALLOC_CONF", "value": "max_split_size_mb:1024",
        "source": "default", "scope": "process", "environment": DEFAULT,
    }


@pytest.mark.parametrize("environment", [
    {"PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:512"},
    {"PYTORCH_ALLOC_CONF": "garbage_collection_threshold:0.8"},
    {"PYTORCH_CUDA_ALLOC_CONF": "backend:cudaMallocAsync"},
    {"PYTORCH_ALLOC_CONF": "backend:cudaMallocAsync"},
    {"PYTORCH_CUDA_ALLOC_CONF": ""},
    {"PYTORCH_ALLOC_CONF": ""},
    {"PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:128", "PYTORCH_ALLOC_CONF": "backend:cudaMallocAsync"},
    {"PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:128", "PYTORCH_ALLOC_CONF": ""},
    {"PYTORCH_CUDA_ALLOC_CONF": "", "PYTORCH_ALLOC_CONF": "backend:cudaMallocAsync"},
])
def test_explicit_environment_is_preserved_or_bridged_without_merging(tmp_path, environment):
    observed, _ = invoke_entry(tmp_path, environment=environment)
    expected = environment.copy()
    alias_only = "PYTORCH_CUDA_ALLOC_CONF" not in expected
    if alias_only:
        expected["PYTORCH_CUDA_ALLOC_CONF"] = environment["PYTORCH_ALLOC_CONF"]
    assert observed["at_pipeline_import"] == observed["final_env"] == expected
    report = observed["report"]
    assert report["source"] == "environment" and report["scope"] == "process"
    assert report["env_var"] == "PYTORCH_CUDA_ALLOC_CONF"
    assert report["value"] == expected["PYTORCH_CUDA_ALLOC_CONF"]
    assert report["environment"] == expected
    if alias_only:
        assert report["inherited_from"] == "PYTORCH_ALLOC_CONF"
    else:
        assert "inherited_from" not in report


@pytest.mark.parametrize("device,prior", [("cpu", False), ("cuda", True), ("cpu", True)])
@pytest.mark.parametrize("environment", [{}, {"PYTORCH_ALLOC_CONF": ""}])
def test_cpu_and_prior_pose_paths_leave_environment_untouched(tmp_path, device, prior, environment):
    observed, _ = invoke_entry(tmp_path, device=device, prior=prior, environment=environment)
    assert observed["at_pipeline_import"] == observed["final_env"] == environment
    assert observed["report"] is None


@pytest.mark.parametrize("model", ["solv3r", "vggt_omega"])
@pytest.mark.parametrize("environment", [{}, {"PYTORCH_ALLOC_CONF": ""},
                                         {"PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:512"}])
def test_other_feedforward_models_leave_allocator_environment_untouched(tmp_path, model, environment):
    observed, _ = invoke_entry(tmp_path, model=model, environment=environment, save_metadata=True)
    assert observed["at_pipeline_import"] == observed["final_env"] == environment
    assert observed["report"] is observed["saved_report"] is None


@pytest.mark.parametrize("environment", [{}, {"PYTORCH_CUDA_ALLOC_CONF": "backend:cudaMallocAsync"},
                                         {"PYTORCH_ALLOC_CONF": ""}])
def test_help_imports_no_torch_or_gpu_pipeline_and_changes_no_environment(tmp_path, environment):
    observed, stdout = invoke_entry(tmp_path, environment=environment, help_only=True)
    assert "--dataset" in stdout and "--config" in stdout
    assert observed["final_env"] == environment
    assert "at_pipeline_import" not in observed


@pytest.mark.parametrize("environment", [{}, {"PYTORCH_ALLOC_CONF": "max_split_size_mb:256"}])
def test_process_allocator_choice_is_recorded_in_resolved_run_metadata(tmp_path, environment):
    observed, _ = invoke_entry(tmp_path, environment=environment, save_metadata=True)
    assert observed["saved_report"] == observed["report"]
    assert observed["report"]["source"] == ("environment" if environment else "default")


def test_subprocess_clears_parent_allocator_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "parent-only-legacy")
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "parent-only-generic")
    observed, _ = invoke_entry(tmp_path)
    assert observed["initial_env"] == {}
    assert observed["at_pipeline_import"] == DEFAULT
