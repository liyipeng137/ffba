"""LingBot contracts use a CPU stub; no real weights are loaded or downloaded."""
import gc
from pathlib import Path
import weakref
import types
import sys

import numpy as np
from PIL import Image
import pytest

from ffba.depth import lingbot


def _depths(tmp_path, names, shapes):
    paths = tmp_path / 'inputs'
    for name, shape in zip(names, shapes):
        path = paths / (name.rsplit('.', 1)[0] + '.npy')
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, np.full(shape, 2., np.float32))
    return paths


def test_batched_per_camera_intrinsics_and_model_release(tmp_path, monkeypatch):
    torch = pytest.importorskip('torch')
    names = ['camera1/frame.jpg', 'camera2/frame.jpg']
    inputs = _depths(tmp_path, names, [(12, 16), (12, 16)])
    calls, refs = [], []
    class Model:
        def infer(self, images, *, depth_in, intrinsics, use_fp16, enable_depth_mask):
            calls.append((tuple(images.shape), intrinsics.cpu().numpy(), use_fp16, enable_depth_mask))
            return {'depth': depth_in + torch.ones_like(depth_in) * .25}
    def factory(name, device):
        assert name == 'stub' and str(device) == 'cpu'
        model = Model()
        refs.append(weakref.ref(model))
        return model
    monkeypatch.setattr(lingbot, '_load_lingbot_model', factory)
    matrices = np.array([[[8., 0, 8], [0, 6, 6], [0, 0, 1]],
                         [[12., 0, 7], [0, 9, 5], [0, 0, 1]]], np.float32)
    output = tmp_path / 'out'
    result = lingbot.run_lingbot_depth_refinement(
        [np.full((12, 16, 3), 127, np.uint8)] * 2, names, inputs, output,
        matrices, model_name='stub', device='cpu', use_fp16=False,
        enable_depth_mask=False, batch_size=2)
    assert result['num_processed'] == 2 and result['num_skipped'] == 0
    assert len(calls) == 1 and calls[0][0] == (2, 3, 12, 16)
    expected = matrices.copy()
    expected[:, 0, :] /= 16
    expected[:, 1, :] /= 12
    np.testing.assert_allclose(calls[0][1], expected)
    assert calls[0][2:] == (False, False)
    for name in names:
        key = name.rsplit('.', 1)[0]
        np.testing.assert_allclose(np.load(output / 'depth_npy' / (key + '.npy')), 2.25)
        assert (output / 'depth_u16' / (key + '.png')).is_file()
        assert (output / 'depth_png' / (key + '.png')).is_file()
        assert (output / 'depth_vis' / (key + '.png')).is_file()
    gc.collect()
    assert refs[0]() is None


def test_variable_size_images_split_batches_without_skipping(tmp_path, monkeypatch):
    pytest.importorskip('torch')
    names = ['a.png', 'b.png', 'c.png']
    shapes = [(12, 16), (10, 14), (10, 14)]
    inputs = _depths(tmp_path, names, shapes)
    seen = []
    class Model:
        def infer(self, images, **kwargs):
            seen.append(tuple(images.shape))
            return {'depth': kwargs['depth_in']}
    monkeypatch.setattr(lingbot, '_load_lingbot_model', lambda *a: Model())
    result = lingbot.run_lingbot_depth_refinement(
        [np.zeros((*shape, 3), np.uint8) for shape in shapes], names, inputs, tmp_path / 'out',
        np.diag([10., 10., 1.]), device='cpu', batch_size=3)
    assert result['num_processed'] == 3
    assert seen == [(1, 3, 12, 16), (2, 3, 10, 14)]


def test_missing_depth_is_strict_and_never_uses_frame_index_fallback(tmp_path, monkeypatch):
    inputs = _depths(tmp_path, ['frame_0000.jpg'], [(12, 16)])
    calls = []
    monkeypatch.setattr(lingbot, '_load_lingbot_model', lambda *a: calls.append(a))
    with pytest.raises(FileNotFoundError, match='Missing projected depth'):
        lingbot.run_lingbot_depth_refinement([np.zeros((12, 16, 3))], ['actual.jpg'],
                                             inputs, tmp_path / 'out', np.eye(3))
    assert calls == []
    with pytest.raises(ValueError, match='equal lengths'):
        lingbot.run_lingbot_depth_refinement([], ['a.jpg'], inputs, tmp_path / 'out', np.eye(3))


@pytest.mark.parametrize('bad', ['shape', 'empty', 'missing_depth'])
def test_invalid_model_output_fails_and_releases_model(tmp_path, monkeypatch, bad):
    torch = pytest.importorskip('torch')
    inputs = _depths(tmp_path, ['a.png'], [(12, 16)])
    refs = []
    class Model:
        def infer(self, image, **kwargs):
            if bad == 'shape':
                return {'depth': torch.ones((1, 5, 5))}
            if bad == 'empty':
                return {'depth': torch.zeros((1, 12, 16))}
            return {}
    def factory(*args):
        model = Model()
        refs.append(weakref.ref(model))
        return model
    monkeypatch.setattr(lingbot, '_load_lingbot_model', factory)
    with pytest.raises((ValueError, RuntimeError)):
        lingbot.run_lingbot_depth_refinement([np.zeros((12, 16, 3))], ['a.png'], inputs,
                                             tmp_path / 'out', np.eye(3), device='cpu')
    gc.collect()
    assert refs[0]() is None


def test_empty_selection_skips_without_torch_or_colmap(tmp_path, monkeypatch):
    monkeypatch.setattr(lingbot, '_load_lingbot_model', lambda *a: pytest.fail('model loaded for zero frames'))
    result = lingbot.refine_projected_depths('/missing/model', '/missing/rgb', '/missing/depth',
                                             tmp_path / 'out', frame_stems=[])
    assert result['status'] == 'skipped' and result['num_processed'] == 0


def test_high_level_uses_final_camera_grid_and_explicit_bad_frames(tmp_path, monkeypatch):
    pytest.importorskip('torch')
    model = tmp_path / 'model'
    model.mkdir()
    (model / 'cameras.txt').write_text('9 PINHOLE 16 12 8 6 8 6\n')
    (model / 'images.txt').write_text('1 1 0 0 0 0 0 0 9 good.jpg\n\n'
                                     '7 1 0 0 0 0 0 0 9 camera1/bad.jpg\n\n')
    images = tmp_path / 'rgb'
    (images / 'camera1').mkdir(parents=True)
    Image.fromarray(np.zeros((24, 32, 3), np.uint8)).save(images / 'camera1/bad.jpg')
    inputs = _depths(tmp_path, ['camera1/bad.jpg'], [(12, 16)])
    seen = []
    class Model:
        def infer(self, image, **kwargs):
            seen.append((tuple(image.shape), kwargs['intrinsics'].cpu().numpy()))
            return {'depth': kwargs['depth_in']}
    monkeypatch.setattr(lingbot, '_load_lingbot_model', lambda *a: Model())
    result = lingbot.refine_projected_depths(model, images, inputs, tmp_path / 'out',
                                            frame_stems=['camera1/bad'], device='cpu')
    assert result['num_processed'] == 1
    assert result['frame_keys'] == ['camera1/bad']
    assert seen[0][0] == (1, 3, 12, 16)
    np.testing.assert_allclose(seen[0][1][0], [[.5, 0, .5], [0, .5, .5], [0, 0, 1]])


def test_algos_compatibility_imports_public_functions():
    from algos import lingbot_depth_refine as compat
    assert compat.run_lingbot_depth_refinement is lingbot.run_lingbot_depth_refinement
    assert compat.run_lingbot_depth_refinement_from_dirs is lingbot.run_lingbot_depth_refinement_from_dirs


def test_directory_api_missing_inputs_fail_but_explicit_empty_selection_skips(tmp_path):
    with pytest.raises(FileNotFoundError, match='RGB directory is missing'):
        lingbot.run_lingbot_depth_refinement_from_dirs(tmp_path / 'missing', '/missing/depth',
                                                       tmp_path / 'out', np.eye(3))
    empty = tmp_path / 'empty'
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match='No RGB images'):
        lingbot.run_lingbot_depth_refinement_from_dirs(empty, '/missing/depth', tmp_path / 'out', np.eye(3))
    result = lingbot.run_lingbot_depth_refinement_from_dirs('/missing/rgb', '/missing/depth',
                                                          tmp_path / 'out', np.eye(3), frame_stems=[])
    assert result['status'] == 'skipped'


@pytest.mark.parametrize('use_directory', [False, True])
def test_loader_resolves_local_directory_or_checkpoint(tmp_path, monkeypatch, use_directory):
    checkpoint = tmp_path / 'weights' / 'model.pt'
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b'stub checkpoint, not actual weights')
    seen = []
    class Model:
        @classmethod
        def from_pretrained(cls, name):
            seen.append(name)
            return cls()
        def to(self, device):
            seen.append(device)
            return self
        def eval(self):
            seen.append('eval')
            return self
    module = types.ModuleType('mdm.model.v2')
    module.MDMModel = Model
    monkeypatch.setitem(sys.modules, 'mdm.model.v2', module)
    monkeypatch.setattr(lingbot, '_ensure_lingbot_import_path', lambda: None)
    model = lingbot._load_lingbot_model(checkpoint.parent if use_directory else checkpoint, 'cpu')
    assert isinstance(model, Model)
    assert seen == [str(checkpoint), 'cpu', 'eval']
    with pytest.raises(FileNotFoundError, match='has no model.pt'):
        lingbot._load_lingbot_model(tmp_path, 'cpu')
