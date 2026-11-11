import gc
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import weakref

import numpy as np
from PIL import Image
import pytest
import torch

from ffba.initialization import solv3r as adapter
from ffba.initialization.images import ImagePyramidRecord


def test_intrinsics_follow_full_image_resize_and_work_crop():
    K = np.array([[[394.33, 0, 189], [0, 394.33, 252], [0, 0, 1]]], np.float32)
    record = ImagePyramidRecord(
        source_path="frame.jpg", relative_path="frame.jpg", low_path=None, high_path=None,
        source_size_wh=(1440, 1920), low_base_size_wh=(360, 480), low_size_wh=(350, 476),
        low_crop_box=(5, 2, 355, 478), high_base_size_wh=(1440, 1920), high_size_wh=(1400, 1904),
        high_crop_box=(20, 8, 1420, 1912), low_to_high_scale_xy=(4, 4),
    )
    mapped, audit = adapter.map_solv3r_intrinsics_to_work(K, (504, 378), [(1440, 1920)], [record])
    np.testing.assert_allclose(mapped[0], [[394.33 * 1440 / 378, 0, 700],
                                         [0, 394.33 * 1920 / 504, 952], [0, 0, 1]], rtol=1e-6)
    assert audit[0]["source_to_work"] == [[1, 0, -20], [0, 1, -8], [0, 0, 1]]
    # A point projected in the model grid follows exactly the recorded affine chain.
    pixel = K[0] @ np.array([0.2, -0.1, 1.0])
    expected = np.array(audit[0]["source_to_work"]) @ np.array(audit[0]["model_to_source"]) @ pixel
    np.testing.assert_allclose(mapped[0] @ np.array([0.2, -0.1, 1.0]), expected, rtol=1e-6)


def test_intrinsics_uncropped_work_grid_and_mismatched_records():
    K = np.array([[[100, 0, 21], [0, 100, 28], [0, 0, 1]]], np.float32)
    mapped, _ = adapter.map_solv3r_intrinsics_to_work(K, (56, 42), [(120, 160)])
    np.testing.assert_allclose(mapped[0], [[100 / .35, 0, 60], [0, 100 / .35, 80], [0, 0, 1]])
    with pytest.raises(ValueError, match="records"):
        adapter.map_solv3r_intrinsics_to_work(K, (56, 42), [(120, 160)], [])


def test_odd_source_and_nondefault_work_scale_keep_asymmetric_crop_offset():
    record = ImagePyramidRecord(
        source_path="odd.png", relative_path="odd.png", low_path=None, high_path=None,
        source_size_wh=(101, 151), low_base_size_wh=(25, 37), low_size_wh=(14, 28),
        low_crop_box=(5, 4, 19, 32), high_base_size_wh=(50, 74), high_size_wh=(28, 56),
        high_crop_box=(10, 8, 38, 64), low_to_high_scale_xy=(2, 2),
    )
    K = np.array([[[80, 0, 21], [0, 80, 35], [0, 0, 1]]], np.float32)
    mapped, _ = adapter.map_solv3r_intrinsics_to_work(K, (70, 42), [(101, 151)], [record])
    np.testing.assert_allclose(mapped[0], [[80 * 50 / 42, 0, 15], [0, 80 * 74 / 70, 29], [0, 0, 1]], rtol=1e-6)
    # The existing asymmetric crop need not put the principal point at the work-image center.
    assert mapped[0, 0, 2] != 28 / 2 and mapped[0, 1, 2] != 56 / 2


def test_exif_orientation_matches_work_pyramid_geometry(tmp_path):
    image = Image.new("RGB", (120, 160), (100, 0, 0))
    exif = Image.Exif()
    exif[274] = 6
    path = tmp_path / "image" / "rotated.jpg"
    path.parent.mkdir()
    image.save(path, exif=exif)
    pyramid = adapter.build_two_resolution_image_tensors(path.parent, tmp_path / "pyramid", num_workers=1)
    loaded, source_sizes = adapter.load_solv3r_images(pyramid.image_names, 56)
    assert loaded.shape == (1, 3, 42, 56)
    assert source_sizes == [(160, 120)]
    assert pyramid.records[0].source_size_wh == (160, 120)
    K = np.array([[[100, 0, 28], [0, 100, 21], [0, 0, 1]]], np.float32)
    mapped, _ = adapter.map_solv3r_intrinsics_to_work(K, (42, 56), source_sizes, pyramid.records)
    np.testing.assert_allclose(mapped[0, :2, 2], [56, 56])


def test_loader_preserves_caller_order_and_full_image_grid(tmp_path):
    paths = []
    for name, color in [("frame_2.png", (255, 0, 0)), ("frame_10.png", (0, 0, 255))]:
        path = tmp_path / name
        Image.new("RGB", (120, 160), color).save(path)
        paths.append(str(path))
    images, sizes = adapter.load_solv3r_images(paths, 56)
    assert images.shape == (2, 3, 56, 42)
    assert sizes == [(120, 160), (120, 160)]
    torch.testing.assert_close(images[0, :, 0, 0], torch.tensor([1., 0., 0.]))
    torch.testing.assert_close(images[1, :, 0, 0], torch.tensor([0., 0., 1.]))


def test_checkpoint_resolution_is_local_or_offline_only(tmp_path, monkeypatch):
    checkpoint = tmp_path / "solv3r.safetensors"
    checkpoint.write_bytes(b"test")
    assert adapter.resolve_solv3r_checkpoint(checkpoint) == checkpoint
    assert adapter.resolve_solv3r_checkpoint(tmp_path) == checkpoint
    seen = []
    def download(repo, filename, **kwargs):
        seen.append((repo, filename, kwargs))
        return str(checkpoint)
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=download))
    assert adapter.resolve_solv3r_checkpoint("jgkwak/solv3r") == checkpoint
    assert seen == [("jgkwak/solv3r", "solv3r.safetensors", {"local_files_only": True})]
    with pytest.raises(FileNotFoundError):
        adapter.resolve_solv3r_checkpoint(tmp_path / "missing.safetensors")
    assert len(seen) == 1


def test_checkpoint_cache_miss_does_not_fall_back_to_download(monkeypatch):
    def missing(*args, **kwargs):
        assert kwargs["local_files_only"] is True
        raise OSError("not cached")
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=missing))
    with pytest.raises(FileNotFoundError, match="not cached offline"):
        adapter.resolve_solv3r_checkpoint("jgkwak/solv3r")


def test_module_import_does_not_load_solv3r_or_huggingface_models():
    root = Path(__file__).resolve().parents[1]
    code = """
import importlib.abc, sys
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'solv3r' or fullname.startswith('solv3r.'):
            raise AssertionError('SOLV3R was imported before choosing its provider')
sys.meta_path.insert(0, Guard())
import ffba.initialization.solv3r
assert 'solv3r' not in sys.modules
"""
    result = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def _stage_args(tmp_path):
    images = tmp_path / "images"
    for index, name in enumerate(["nested/frame_10.jpg", "nested/frame_10.png", "nested/frame_2.png"]):
        path = images / name
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (120, 160), (40 + index * 60, 0, 0)).save(path)
    checkpoint = tmp_path / "solv3r.safetensors"
    checkpoint.write_bytes(b"mock weights")
    return SimpleNamespace(
        dataset=str(images), image_pyramid=True, stage1_downscale_n=4, stage1_multiple=14,
        stage2_scale_factor=0, multi_dirs=True, image_pyramid_workers=1, subsample=1, num_images=-1,
        device="cpu", alpha=.7, feedforward_model="solv3r", solv3r_checkpoint=str(checkpoint),
        solv3r_calls=64, solv3r_long_side=56, pair_k_pose=2, pair_pose_rotation_threshold=30,
        input_order="ordered", prior_transforms_json=None, vggsfm_group_strategy="projected_overlap",
    )


def _mock_inference(monkeypatch, events, *, fail_cameras=False):
    class Context:
        pass
    class Model:
        @classmethod
        def from_pretrained(cls, checkpoint, device):
            events["checkpoint"] = checkpoint
            events["device"] = device
            model = cls()
            events["model_ref"] = weakref.ref(model)
            return model
        def encode(self, images):
            events["inference_shape"] = tuple(images.shape)
            events["inference_colors"] = images[:, 0, 0, 0].tolist()
            context = Context()
            context.N, _, context.H, context.W = images.shape
            events["context_ref"] = weakref.ref(context)
            return context
        def solve(self, context, calls):
            events["calls"] = calls
            tokens = torch.zeros(context.N, 1)
            events["tokens_ref"] = weakref.ref(tokens)
            return tokens
        def decode(self, tokens, context):
            depth = torch.ones(context.N, context.H, context.W, 1) * 2
            events["depth_ref"] = weakref.ref(depth)
            return {"depth": depth, "depth_conf": torch.ones(context.N, context.H, context.W) * 123}
    def recover(prediction, *, shared_intrinsics):
        assert shared_intrinsics
        if fail_cameras:
            raise ValueError("camera recovery failed")
        n, h, w, _ = prediction["depth"].shape
        poses = torch.eye(4).repeat(n, 1, 1)
        poses[:, 0, 3] = torch.arange(n)
        K = torch.tensor([[100., 0., w / 2], [0., 100., h / 2], [0., 0., 1.]]).repeat(n, 1, 1)
        return poses, K, {"shared_intrinsics": True, "focal_pixels": 100.}
    def dino(images, *, alpha, device):
        events["retrieval_shape"] = tuple(images.shape)
        events["retrieval_colors"] = images[:, 0, 0, 0].tolist()
        return torch.eye(len(images))
    monkeypatch.setattr(adapter, "_load_solv3r_api", lambda: (Model, recover))
    monkeypatch.setattr(adapter, "_checkpoint_identity", lambda p: {"path": str(p), "sha256": "mock"})
    monkeypatch.setattr(adapter, "get_sim_matrix", dino)


def test_stage_keeps_work_images_order_and_diagnostics_out_of_backend(tmp_path, monkeypatch):
    args = _stage_args(tmp_path)
    events = {}
    _mock_inference(monkeypatch, events)
    from ffba.initialization import stage
    monkeypatch.setattr(stage, "create_sequence", lambda *a, **k: pytest.fail("SOLV3R must not partition images"))
    monkeypatch.setattr(stage, "align_extrinsics", lambda *a, **k: pytest.fail("SOLV3R must not run Sim3 alignment"))
    output = tmp_path / "output"
    state, timing = stage.run_merg3r_coarse_stage(args, output)
    assert events["calls"] == 64
    assert events["checkpoint"] == str(Path(args.solv3r_checkpoint).resolve())
    assert events["retrieval_shape"] == (3, 3, 28, 28)
    assert events["inference_shape"] == (3, 3, 56, 42)
    assert state.high_images.shape == (3, 3, 112, 112)
    np.testing.assert_allclose(events["retrieval_colors"], events["inference_colors"], atol=1e-6)
    assert state.low_image_size_hw == (56, 42) and state.high_image_size_hw == (112, 112)
    assert state.raw_depth is None and state.raw_depth_conf is None
    assert set(state.final_predictions) == {"extrinsic", "intrinsic", "image_ids"}
    np.testing.assert_array_equal(state.image_ids, [0, 1, 2])
    np.testing.assert_allclose(state.extrinsic[:, 0, 3], [0, -1, -2])
    np.testing.assert_allclose(state.intrinsic_high[:, 0, 0], 100 / .35, rtol=1e-6)
    np.testing.assert_allclose(state.intrinsic_high[:, :2, 2], [[56, 56]] * 3)
    folder = output / "solv3r_initialization"
    manifest = json.loads((folder / "manifest.json").read_text())
    names = ["nested/frame_10.jpg", "nested/frame_10.png", "nested/frame_2.png"]
    assert manifest["image_names"] == names
    assert manifest["diagnostic_only"] and not manifest["downstream_depth_enabled"]
    assert manifest["implementation"]["vendor_revision"] == adapter.SOLV3R_VENDOR_REVISION
    assert len(manifest["implementation"]["sha256"]) == 64
    for name in names:
        saved = np.load(folder / "depth_npy" / (name + ".npy"))
        confidence = np.load(folder / "confidence_npy" / (name + ".npy"))
        assert saved.shape == (56, 42) and saved.dtype == np.float32 and np.all(saved == 2)
        assert confidence.dtype == np.float32 and np.all(confidence == 123)
    json.dumps(state.source_metadata)
    stage.write_stage_a_summary(output, args, state, timing)
    summary = json.loads((output / "pipeline_stage_a_summary.json").read_text())
    assert summary["pipeline_defaults"]["model"] == "solv3r"
    assert summary["stage"] == "solv3r_initial"
    assert not summary["raw_geometry"]["has_depth"]
    gc.collect()
    for key in ["model_ref", "context_ref", "tokens_ref", "depth_ref"]:
        assert events[key]() is None


def test_bad_checkpoint_fails_before_retrieval_or_model_creation(tmp_path, monkeypatch):
    args = _stage_args(tmp_path)
    args.solv3r_checkpoint = str(tmp_path / "not_found.safetensors")
    monkeypatch.setattr(adapter, "get_sim_matrix", lambda *a, **k: pytest.fail("DINO ran for a missing checkpoint"))
    monkeypatch.setattr(adapter, "_load_solv3r_api", lambda: pytest.fail("SOLV3R loaded for a missing checkpoint"))
    with pytest.raises(FileNotFoundError):
        adapter.run_solv3r_initial_stage(args, tmp_path / "output")


def test_failed_camera_recovery_preserves_failure_manifest(tmp_path, monkeypatch):
    args = _stage_args(tmp_path)
    events = {}
    _mock_inference(monkeypatch, events, fail_cameras=True)
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="camera recovery failed"):
        adapter.run_solv3r_initial_stage(args, output)
    report = json.loads((output / "solv3r_initialization" / "manifest.json").read_text())
    assert report["status"] == "failed"
    assert report["diagnostic_only"]
