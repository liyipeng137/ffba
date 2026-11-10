"""Pi3X depth geometry, offline checkpoint and resource-lifetime contracts."""

import gc
from pathlib import Path
import subprocess
import sys
import types
import weakref

import numpy as np
import pytest

from ffba.depth.generation import pi3x


def _inputs():
    h, w, n = 28, 42, 3
    images = [np.full((h, w, 3), 128, dtype=np.uint8) for _ in range(n)]
    k = np.broadcast_to([[30, 0, 21], [0, 32, 14], [0, 0, 1]], (n, 3, 3)).copy()
    poses = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
    poses[:, 0, 3] = [1, 2, 4]
    return images, k, poses


def test_import_does_not_load_torch_or_models():
    code = ("import sys; import ffba.depth.generation.pi3x; "
            "assert not any(m in sys.modules for m in ('torch','pi3x_model','huggingface_hub'))")
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True,
                   cwd=Path(__file__).resolve().parents[1])


def test_local_weights_resolve_without_huggingface(tmp_path, monkeypatch):
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"local")
    # A local path must not even import the cache resolver.
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    assert pi3x._resolve_checkpoint(str(tmp_path)) == (weights.resolve(), None)
    assert pi3x._resolve_checkpoint(str(weights)) == (weights.resolve(), None)
    with pytest.raises(FileNotFoundError, match="does not exist"):
        pi3x._resolve_checkpoint(str(tmp_path / "absent"))


def test_official_id_uses_only_existing_snapshot_and_records_revision(tmp_path, monkeypatch):
    snapshot = tmp_path / "snapshots" / "abc123"
    snapshot.mkdir(parents=True)
    blob = tmp_path / "blobs" / "weight_hash_without_extension"
    blob.parent.mkdir()
    blob.write_bytes(b"cached")
    weights = snapshot / "model.safetensors"
    weights.symlink_to(blob)
    calls = []

    def cached_snapshot(**kwargs):
        calls.append(kwargs)
        return str(snapshot)

    hub = types.ModuleType("huggingface_hub")
    hub.snapshot_download = cached_snapshot
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    resolved, revision = pi3x._resolve_checkpoint("yyfz233/Pi3X")
    assert (resolved, revision) == (weights.absolute(), "abc123")
    assert resolved.suffix == ".safetensors"
    assert calls == [{"repo_id": "yyfz233/Pi3X", "local_files_only": True}]

    def absent_snapshot(**kwargs):
        raise FileNotFoundError("not cached")

    hub.snapshot_download = absent_snapshot
    with pytest.raises(FileNotFoundError, match="never downloads weights"):
        pi3x._resolve_checkpoint("yyfz233/Pi3X")


def test_inputs_preserve_geometry_and_reject_changed_grid():
    images, k, poses = _inputs()
    rgb, got_k, got_pose = pi3x._validate_inputs(images, k, poses[:, :3])
    np.testing.assert_allclose(rgb, 128 / 255)
    np.testing.assert_array_equal(got_k, k)
    np.testing.assert_array_equal(got_pose, poses)
    with pytest.raises(ValueError, match="at least two"):
        pi3x._validate_inputs(images[:1], k[:1], poses[:1])
    with pytest.raises(ValueError, match="divisible by 14"):
        pi3x._validate_inputs([image[:-1] for image in images], k, poses)
    with pytest.raises(ValueError, match="changed the input grid"):
        pi3x._pixel_maps(np.ones((3, 14, 42)), 3, 28, 42, "depth")


def test_vendored_loading_requires_complete_local_weights(tmp_path, monkeypatch):
    source = Path(pi3x.__file__).resolve().parents[3] / "feedforward"
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"stub")
    captured = {}

    class Model:
        def __init__(self, **kwargs):
            captured["constructor"] = kwargs

        def load_state_dict(self, state, strict):
            captured.update(state=state, strict=strict)

    model_module = types.ModuleType("pi3x_model.models.pi3x")
    model_module.__file__ = str(source / "pi3x_model/models/pi3x.py")
    model_module.Pi3X = Model
    geometry = types.ModuleType("pi3x_model.utils.geometry")
    geometry.get_pixel = lambda h, w: np.array([[.5], [.5], [1.]])
    monkeypatch.setitem(sys.modules, model_module.__name__, model_module)
    monkeypatch.setitem(sys.modules, geometry.__name__, geometry)

    def load(path, **kwargs):
        captured.update(path=path, loader=kwargs)
        return {"state_dict": {"sentinel": "all pretrained tensors"}}

    model, offset, _ = pi3x._load_pi3x_model(checkpoint, types.SimpleNamespace(load=load))
    assert isinstance(model, Model) and offset == .5
    assert captured["constructor"] == {"use_multimodal": True}
    assert captured["state"] == {"sentinel": "all pretrained tensors"}
    assert captured["strict"] is True
    assert captured["loader"] == {"map_location": "cpu", "weights_only": True}


def test_diagnostic_intrinsics_fit_respects_half_pixel_centers():
    h, w = 28, 42
    yy, xx = np.meshgrid(np.arange(h) + .5, np.arange(w) + .5, indexing="ij")
    z = 2 + xx * .01
    points = np.stack([(xx - 21) / 30 * z, (yy - 14) / 32 * z, z], axis=-1)
    k = pi3x._recover_intrinsics(points[None], h, w, .5, 1)
    np.testing.assert_allclose(k[0], [[30, 0, 21], [0, 32, 14], [0, 0, 1]], atol=1e-5)


@pytest.mark.parametrize("native_offset", [.5, 0.])
def test_all_pose_conditions_camera_z_raw_confidence_and_close(tmp_path, monkeypatch, native_offset):
    torch = pytest.importorskip("torch")
    images, k, poses = _inputs()
    captured, refs = {}, []
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"stub")

    class Model:
        def to(self, device):
            return self

        def eval(self):
            return self

        def __call__(self, **kwargs):
            captured.update(kwargs)
            n, h, w = kwargs["imgs"].shape[1], 28, 42
            yy, xx = torch.meshgrid(torch.arange(h) + native_offset,
                                    torch.arange(w) + native_offset, indexing="ij")
            model_k = kwargs["intrinsics"][0, 0]
            z = torch.full((h, w), 2.)
            local = torch.stack([(xx - model_k[0, 2]) / 30 * z,
                                 (yy - model_k[1, 2]) / 32 * z, z], dim=-1)
            return {"local_points": local[None, None].repeat(1, n, 1, 1, 1),
                    "conf": torch.full((1, n, h, w, 1), -7.),
                    "camera_poses": torch.eye(4)[None, None].repeat(1, n, 1, 1),
                    "metric": torch.tensor([1.])}

    def load_model(checkpoint, torch_module):
        assert checkpoint == weights.resolve()
        assert torch_module is torch
        model = Model()
        refs.append(weakref.ref(model))
        return model, native_offset, "/repo/feedforward/pi3x_model/models/pi3x.py"

    monkeypatch.setattr(pi3x, "_load_pi3x_model", load_model)
    predictor = pi3x.load_pi3x({"checkpoint": str(weights), "seed": 42}, device="cpu")
    output = predictor.predict(images, k, poses)
    np.testing.assert_allclose(output["depth"], 2.)
    np.testing.assert_allclose(output["confidence"], -7.)
    np.testing.assert_allclose(captured["imgs"], 128 / 255)
    np.testing.assert_allclose(captured["poses"][0], np.linalg.inv(poses))
    expected_k = k.astype(np.float32, copy=True)
    expected_k[..., :2, 2] += native_offset - .5
    np.testing.assert_allclose(captured["intrinsics"][0], expected_k)
    assert captured["with_prior"] and captured["mask_add_pose"].all()
    assert captured["mask_add_ray"].all()
    np.testing.assert_allclose(output["predicted_intrinsics"], k, atol=1e-5)
    assert output["metadata"]["checkpoint_download"] is False
    assert output["metadata"]["confidence_filter_applied"] is False
    predictor.close()
    gc.collect()
    assert refs[0]() is None
    with pytest.raises(RuntimeError, match="closed"):
        predictor.predict(images, k, poses)
