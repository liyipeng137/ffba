"""MoGe-3 adapter contracts use CPU stubs; no model downloads or GPU work."""
import gc
import math
from pathlib import Path
import subprocess
import sys
import types
import weakref

import numpy as np
import pytest

from ffba.depth import moge_inference as moge


def _k(width, height, focal):
    return np.array([[focal, 0., width / 2.], [0., focal, height / 2.], [0., 0., 1.]])


def test_import_does_not_load_optional_gpu_or_model_modules():
    code = ('import sys; import ffba.depth.moge_inference; '
            'assert not any(x in sys.modules for x in '
            '("torch", "moge", "flex_gemm", "huggingface_hub"))')
    subprocess.run([sys.executable, '-c', code], cwd=Path(__file__).resolve().parents[1],
                   check=True, capture_output=True, text=True)


def test_fov_matches_colmap_centers_without_half_pixel_shift():
    matrix = _k(1400, 1904, 1452.)
    fov = moge._intrinsic_fov_x(matrix, 1400, 1904)
    assert math.isclose(1400 / (2 * math.tan(math.radians(fov) / 2)), 1452.)
    for row, col, delta in [(0, 2, -.5), (1, 1, 1.), (0, 1, .5)]:
        bad = matrix.copy()
        bad[row, col] += delta
        with pytest.raises(ValueError, match='centered intrinsics'):
            moge._intrinsic_fov_x(bad, 1400, 1904)


def test_single_image_grid_mask_camera_z_and_per_frame_k(monkeypatch):
    torch = pytest.importorskip('torch')
    calls, loaded, refs = [], [], []

    class Model:
        def infer(self, image, **kwargs):
            calls.append((image.cpu().numpy().copy(), kwargs))
            _, height, width = image.shape
            focal = width / (2 * math.tan(math.radians(kwargs['fov_x']) / 2))
            matrix = _k(width, height, focal)
            matrix[0] /= width
            matrix[1] /= height
            depth = torch.full((height, width), 2.)
            depth[0, 0], depth[0, 1], depth[0, 2] = float('inf'), -1., float('nan')
            mask = torch.ones((height, width), dtype=torch.bool)
            mask[1, 1] = False
            return {'depth': depth, 'mask': mask, 'intrinsics': torch.tensor(matrix)}

    def factory(*args):
        loaded.append(args)
        model = Model()
        refs.append(weakref.ref(model))
        return model

    monkeypatch.setattr(moge, '_load_moge3_model', factory)
    rgb = np.full((12, 16, 3), 128, np.uint8)
    with moge.Moge3DepthPredictor(device='cpu', num_tokens=1200, use_fp16=False) as predictor:
        assert loaded == []
        first = predictor.predict(rgb, intrinsic=_k(16, 12, 10.))
        second = predictor.predict(rgb, intrinsic=_k(16, 12, 20.))
        assert len(loaded) == 1 and len(calls) == 2
        assert loaded[0][2] == moge.DEFAULT_MOGE3_REVISION
        assert calls[0][0].shape == (3, 12, 16)
        np.testing.assert_allclose(calls[0][0], 128 / 255.)
        assert calls[0][1]['refine_steps'] == 3
        assert calls[0][1]['num_tokens'] == 1200
        assert calls[0][1]['force_projection'] is True
        assert calls[0][1]['apply_mask'] is True
        assert calls[0][1]['use_fp16'] is False
        assert calls[0][1]['return_per_step'] is False
        assert calls[0][1]['fov_x'] > calls[1][1]['fov_x']
        assert first['depth'].shape == rgb.shape[:2]
        assert first['depth'].dtype == np.float32 and first['mask'].dtype == np.bool_
        np.testing.assert_array_equal(first['depth'][0, :3], 0.)
        assert first['depth'][1, 1] == 0
        # Z remains constant away from the optical axis; no ray-length conversion.
        assert first['depth'][-1, -1] == first['depth'][6, 8] == 2.
        np.testing.assert_allclose(first['intrinsics'], _k(16, 12, 10.))
        np.testing.assert_allclose(second['intrinsics'], _k(16, 12, 20.))
        assert first['metadata']['valid_pixels'] == 12 * 16 - 4
        assert first['metadata']['depth_convention'] == 'camera_Z'
    gc.collect()
    assert refs[0]() is None


def test_bad_rgb_or_unsupported_k_rejected_before_model_load(monkeypatch):
    monkeypatch.setattr(moge, '_load_moge3_model', lambda *args: pytest.fail('model must not load'))
    predictor = moge.Moge3DepthPredictor(device='cpu')
    for image in [np.zeros((3, 12, 16), np.uint8), np.full((12, 16, 3), 255., np.float32),
                  np.full((12, 16, 3), np.nan, np.float32)]:
        with pytest.raises(ValueError):
            predictor.predict(image)
    bad_k = _k(16, 12, 10.)
    bad_k[0, 2] -= .5
    with pytest.raises(ValueError, match='centered intrinsics'):
        predictor.predict(np.zeros((12, 16, 3), np.uint8), intrinsic=bad_k)


@pytest.mark.parametrize('bad', ['shape', 'numeric_mask', 'empty', 'wrong_k', 'missing_k'])
def test_invalid_predictions_fail_and_context_releases_model(monkeypatch, bad):
    torch = pytest.importorskip('torch')
    refs = []

    class Model:
        def infer(self, image, **kwargs):
            matrix = _k(16, 12, 10.)
            matrix[0] /= 16
            matrix[1] /= 12
            result = {'depth': torch.full((12, 16), 2.), 'intrinsics': matrix,
                      'mask': torch.ones((12, 16), dtype=torch.bool)}
            if bad == 'shape':
                result['depth'] = torch.ones((1, 12, 16))
            elif bad == 'numeric_mask':
                result['mask'] = torch.ones((12, 16))
            elif bad == 'empty':
                result['mask'][:] = False
            elif bad == 'wrong_k':
                result['intrinsics'][0, 0] *= 1.1
                result['intrinsics'][1, 1] *= 1.1
            else:
                result.pop('intrinsics')
            return result

    def factory(*args):
        model = Model()
        refs.append(weakref.ref(model))
        return model

    monkeypatch.setattr(moge, '_load_moge3_model', factory)
    with pytest.raises(ValueError):
        with moge.Moge3DepthPredictor(device='cpu') as predictor:
            predictor.predict(np.zeros((12, 16, 3), np.uint8), intrinsic=_k(16, 12, 10.))
    gc.collect()
    assert refs[0]() is None


def test_missing_model_mask_uses_finite_positive_depth(monkeypatch):
    pytest.importorskip('torch')

    class Model:
        def infer(self, image, **kwargs):
            assert kwargs['fov_x'] is None
            matrix = _k(16, 12, 10.)
            matrix[0] /= 16
            matrix[1] /= 12
            return {'depth': np.full((12, 16), 2., np.float32), 'intrinsics': matrix}

    monkeypatch.setattr(moge, '_load_moge3_model', lambda *args: Model())
    with moge.Moge3DepthPredictor(device='cpu') as predictor:
        result = predictor.predict(np.zeros((12, 16, 3), np.float32))
    assert result['mask'].all()
    assert result['metadata']['model_mask_present'] is False


def test_loader_passes_pinned_hub_revision_and_supports_local_checkpoint(tmp_path, monkeypatch):
    calls = []

    class Model:
        @classmethod
        def from_pretrained(cls, name, **kwargs):
            calls.append((name, kwargs))
            return cls()

        def to(self, device):
            assert device == 'cpu'
            return self

        def eval(self):
            return self

    module = types.SimpleNamespace(MoGeModel=Model)
    monkeypatch.setattr(moge.importlib, 'import_module', lambda name: module)
    moge._load_moge3_model(moge.DEFAULT_MOGE3_MODEL, 'cpu', moge.DEFAULT_MOGE3_REVISION, None)
    assert calls == [(moge.DEFAULT_MOGE3_MODEL, {'revision': moge.DEFAULT_MOGE3_REVISION})]
    checkpoint = tmp_path / 'checkpoint'
    checkpoint.mkdir()
    (checkpoint / 'model.pt').write_bytes(b'stub')
    moge._load_moge3_model(str(checkpoint), 'cpu', None, None)
    assert calls[-1] == (str(checkpoint / 'model.pt'), {})


def test_explicit_source_rejects_shadowed_moge_import(tmp_path, monkeypatch):
    source = tmp_path / 'checkout'
    (source / 'moge/model').mkdir(parents=True)
    (source / 'moge/model/v3.py').write_text('')
    module = types.SimpleNamespace(__file__=str(tmp_path / 'other/moge/model/v3.py'))
    monkeypatch.setattr(moge.importlib, 'import_module', lambda name: module)
    monkeypatch.setattr(sys, 'path', list(sys.path))
    with pytest.raises(RuntimeError, match='another checkout'):
        moge._load_moge3_model(moge.DEFAULT_MOGE3_MODEL, 'cpu', None, source)
