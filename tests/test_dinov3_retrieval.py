import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import yaml

from ffba.config import flatten, load_config, parse_args
from ffba.initialization import partition, retrieval, stage


@pytest.fixture
def auto_model(monkeypatch):
    class TinyDino(torch.nn.Module):
        config = SimpleNamespace(num_register_tokens=0)

        def forward(self, images):
            return SimpleNamespace(last_hidden_state=images.new_ones((len(images), 2, 2)))

    transformers = ModuleType("transformers")
    transformers.AutoModel = Mock()
    transformers.AutoModel.from_pretrained.return_value = TinyDino()
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    return transformers.AutoModel.from_pretrained


def test_local_dinov3_loads_offline_and_takes_priority(tmp_path, monkeypatch, auto_model):
    model_dir = tmp_path / "local DINOv3"
    model_dir.mkdir()
    monkeypatch.setenv("MERG3R_DINOV3_MODEL_ID", "example/online-dino")

    retrieval.get_sim_matrix(torch.ones(1, 3, 16, 16), device="cpu", dinov3_model_dir=str(model_dir))

    auto_model.assert_called_once_with(str(model_dir.resolve()), local_files_only=True)


@pytest.mark.parametrize("model_id", [None, "example/online-dino"])
def test_unspecified_dinov3_directory_keeps_hub_loading(monkeypatch, auto_model, model_id):
    if model_id is None:
        monkeypatch.delenv("MERG3R_DINOV3_MODEL_ID", raising=False)
    else:
        monkeypatch.setenv("MERG3R_DINOV3_MODEL_ID", model_id)

    retrieval.get_sim_matrix(torch.ones(1, 3, 16, 16), device="cpu")

    auto_model.assert_called_once_with(model_id or "facebook/dinov3-vitb16-pretrain-lvd1689m")


def test_missing_dinov3_directory_does_not_attempt_hub_loading(tmp_path, auto_model):
    model_dir = tmp_path / "missing-dinov3"
    with pytest.raises(FileNotFoundError, match="missing-dinov3"):
        retrieval.get_sim_matrix(torch.ones(1, 3, 16, 16), device="cpu", dinov3_model_dir=str(model_dir))
    auto_model.assert_not_called()


def test_invalid_local_model_does_not_fall_back_to_hub(tmp_path, auto_model):
    auto_model.side_effect = OSError("missing model files")
    with pytest.raises(OSError, match="missing model files"):
        retrieval.get_sim_matrix(torch.ones(1, 3, 16, 16), device="cpu", dinov3_model_dir=str(tmp_path))
    auto_model.assert_called_once_with(str(tmp_path.resolve()), local_files_only=True)


@pytest.mark.parametrize("value", [True, "", "  "])
def test_invalid_dinov3_directory_config_is_rejected(tmp_path, value):
    override = tmp_path / "override.yaml"
    override.write_text(yaml.safe_dump({"retrieval": {"dinov3_model_dir": value}}))
    with pytest.raises(ValueError, match=r"retrieval\.dinov3_model_dir"):
        load_config(override)


def test_dinov3_directory_can_be_unset(tmp_path):
    assert flatten(load_config())["dinov3_model_dir"] is None
    override = tmp_path / "override.yaml"
    override.write_text("retrieval:\n  dinov3_model_dir: null\n")
    assert flatten(load_config(override))["dinov3_model_dir"] is None


@pytest.mark.parametrize("route", ["partition", "single_subset", "prior_pose"])
def test_local_dinov3_config_reaches_pinhole_initialization(tmp_path, monkeypatch, route):
    class ReachedRetrieval(Exception):
        pass

    model_dir = tmp_path / "local"
    model_dir.mkdir()
    override = tmp_path / "override.yaml"
    override.write_text(yaml.safe_dump({
        "retrieval": {"dinov3_model_dir": str(model_dir)},
        "runtime": {"device": "cpu"},
        "initialization": {"feedforward": {"subset_size": 2 if route == "partition" else 3, "overlap": 1}},
    }))
    args = parse_args(["--dataset", str(tmp_path), "--output_dir", str(tmp_path), "--config", str(override)])
    assert args.dinov3_model_dir == str(model_dir)
    assert args.resolved_config["retrieval"]["dinov3_model_dir"] == str(model_dir)

    images = torch.ones(3, 3, 16, 16)
    pyramid = SimpleNamespace(low_images=images, high_images=images, image_names=["a", "b", "c"], manifest_path=None)
    monkeypatch.setattr(stage, "build_two_resolution_image_tensors", Mock(return_value=pyramid))
    monkeypatch.setattr(stage, "load_nerfstudio_prior", Mock(return_value=SimpleNamespace(retrieval_images=images)))

    init_sequence = partition.Sequence.__init__

    def init_cpu_sequence(self, image_list, image_names):
        init_sequence(self, image_list, image_names, device="cpu")

    monkeypatch.setattr(partition.Sequence, "__init__", init_cpu_sequence)
    stage_retrieval = Mock(side_effect=ReachedRetrieval)
    partition_retrieval = Mock(side_effect=ReachedRetrieval)
    monkeypatch.setattr(stage, "get_sim_matrix", stage_retrieval)
    monkeypatch.setattr(partition, "get_sim_matrix", partition_retrieval)

    run_stage = stage.run_prior_pose_initial_stage if route == "prior_pose" else stage.run_merg3r_coarse_stage
    with pytest.raises(ReachedRetrieval):
        run_stage(args, tmp_path)

    if route == "partition":
        stage_retrieval.assert_not_called()
        actual_retrieval = partition_retrieval
    else:
        partition_retrieval.assert_not_called()
        actual_retrieval = stage_retrieval
    assert actual_retrieval.call_count == 1
    assert actual_retrieval.call_args.kwargs["dinov3_model_dir"] == str(model_dir)
