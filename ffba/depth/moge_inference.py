"""Single-image MoGe-3 inference for standalone depth experiments.

This adapter does not run alignment, write caches, or join the reconstruction
pipeline. Optional torch/MoGe imports happen only on the first valid prediction.
MoGe-3 returns camera Z, rather than Euclidean distance along a pixel ray.
"""
from __future__ import annotations

import gc
import importlib
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image


DEFAULT_MOGE3_MODEL = 'Ruicheng/moge-3-vitl'
DEFAULT_MOGE3_REVISION = '184008f877d7ad1ad4c2cd2182a9bd1f63d0e5be'
MOGE3_SOURCE_REVISION = '74fbce054ebed49800de42d0ad0e83495065719a'


def _rgb_array(image):
    if isinstance(image, (str, Path)):
        with Image.open(image) as handle:
            image = np.asarray(handle.convert('RGB'))
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[-1] != 3 or min(image.shape[:2]) < 1:
        raise ValueError(f'Expected nonempty HxWx3 RGB image, got {image.shape}')
    if image.dtype == np.uint8:
        return np.ascontiguousarray(image, dtype=np.float32) / 255.
    if not np.issubdtype(image.dtype, np.floating):
        raise ValueError('RGB image must be uint8 or floating point in [0, 1]')
    if not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
        raise ValueError('Floating point RGB image must be finite and in [0, 1]')
    return np.ascontiguousarray(image, dtype=np.float32)


def _intrinsic_fov_x(intrinsic, width, height):
    """Convert the supported centered, square-pixel K to horizontal degrees.

    Official MoGe-3 accepts FOV, not a general K. Its pixel convention has the
    principal point at (W/2, H/2), matching the existing SIMPLE_PINHOLE model.
    Reject incompatible K instead of silently discarding calibration terms.
    """
    matrix = np.asarray(intrinsic, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError('Expected finite 3x3 pinhole intrinsics')
    focal = float(matrix[0, 0])
    if focal <= 0 or matrix[1, 1] <= 0:
        raise ValueError('Pinhole focal length must be positive')
    expected = np.array([[focal, 0., width / 2.],
                         [0., focal, height / 2.], [0., 0., 1.]])
    if not np.allclose(matrix, expected, rtol=1e-6, atol=1e-4):
        raise ValueError('MoGe-3 fov_x supports only centered intrinsics with fx=fy and zero skew')
    return math.degrees(2. * math.atan(width / (2. * focal)))


def _load_moge3_model(model_name, device, revision, source_dir):
    if source_dir is not None:
        source = Path(source_dir).expanduser().resolve()
        if not (source / 'moge' / 'model' / 'v3.py').is_file():
            raise FileNotFoundError(f'MoGe-3 source checkout not found: {source}')
        if str(source) not in sys.path:
            sys.path.insert(0, str(source))
    try:
        module = importlib.import_module('moge.model.v3')
    except ImportError as exc:
        raise ImportError('MoGe-3 inference needs the official MoGe v3 package and its '
                          'inference dependencies, including FlexGEMM; see the standalone '
                          'experiment instructions') from exc
    if source_dir is not None and not Path(module.__file__).resolve().is_relative_to(source):
        raise RuntimeError(f'MoGe was already imported from another checkout: {module.__file__}')
    model_path = Path(model_name).expanduser()
    if model_path.is_dir():
        model_path = model_path / 'model.pt'
        if not model_path.is_file():
            raise FileNotFoundError(f'MoGe model directory has no model.pt: {model_path.parent}')
        model_name = str(model_path)
    elif model_path.is_file():
        model_name = str(model_path)
    kwargs = {'revision': revision} if revision is not None else {}
    return module.MoGeModel.from_pretrained(model_name, **kwargs).to(device).eval()


def _numpy(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


class Moge3DepthPredictor:
    """Reuse one lazily loaded MoGe-3 model for sequential single-image calls.

    Input and output retain the exact caller-provided grid. ``num_tokens`` and
    ``resolution_level`` control the network's internal budget, not output size.
    For an alternative Hugging Face model, pass its corresponding ``revision``;
    local checkpoints ignore the Hugging Face revision, as in the official API.
    Call ``close`` or use a context manager to release the model before TSDF.
    """

    def __init__(self, model_name=DEFAULT_MOGE3_MODEL, *,
                 revision=DEFAULT_MOGE3_REVISION, device='cuda',
                 resolution_level=9, num_tokens=None, refine_steps=3,
                 use_fp16=True, source_dir=None):
        if not isinstance(model_name, (str, Path)) or not str(model_name):
            raise ValueError('model_name must be a nonempty model ID or checkpoint path')
        if isinstance(resolution_level, bool) or not isinstance(resolution_level, int) or not 0 <= resolution_level <= 9:
            raise ValueError('resolution_level must be an integer in [0, 9]')
        if num_tokens is not None and (isinstance(num_tokens, bool) or not isinstance(num_tokens, int) or num_tokens < 1):
            raise ValueError('num_tokens must be a positive integer or None')
        if isinstance(refine_steps, bool) or not isinstance(refine_steps, int) or refine_steps < 0:
            raise ValueError('refine_steps must be a nonnegative integer')
        if not isinstance(use_fp16, bool):
            raise ValueError('use_fp16 must be boolean')
        if revision is not None and (not isinstance(revision, str) or not revision):
            raise ValueError('revision must be a nonempty string or None')
        self.model_name = str(model_name)
        self.revision = revision
        self.device = str(device)
        self.resolution_level = resolution_level
        self.num_tokens = num_tokens
        self.refine_steps = refine_steps
        self.use_fp16 = use_fp16
        self.source_dir = str(Path(source_dir).expanduser().resolve()) if source_dir is not None else None
        self._model = None
        self._torch = None
        self._target = None

    @property
    def metadata(self):
        return {'model_name': self.model_name, 'model_revision': self.revision,
                'model_api': 'moge.model.v3.MoGeModel', 'source_dir': self.source_dir,
                'device': self.device, 'resolution_level': self.resolution_level,
                'num_tokens': self.num_tokens, 'refine_steps': self.refine_steps,
                'use_fp16': self.use_fp16, 'depth_convention': 'camera_Z',
                'depth_scale': 'MoGe predicted metric scale; not aligned to reconstruction',
                'intrinsics_policy': 'known centered fx=fy via fov_x, otherwise predicted',
                'invalid_depth_value': 0., 'hidden_image_resize': False}

    def _ensure_model(self):
        if self._model is None:
            import torch
            target = torch.device(self.device)
            if target.type == 'cuda' and not torch.cuda.is_available():
                raise RuntimeError('MoGe requested CUDA but CUDA is unavailable; select device=cpu explicitly')
            model = _load_moge3_model(self.model_name, target, self.revision, self.source_dir)
            self._torch, self._target, self._model = torch, target, model

    def predict(self, image, *, intrinsic=None):
        """Return ``depth``, ``mask``, pixel ``intrinsics``, and frame metadata.

        Invalid pixels become zero. The boolean mask combines the model mask
        with finite, positive Z; it is not a calibrated confidence score.
        ``intrinsic`` is the final K on this exact input grid, not the raw K
        from transforms.json before refinement/cropping.
        """
        rgb = _rgb_array(image)
        height, width = rgb.shape[:2]
        fov_x = None if intrinsic is None else _intrinsic_fov_x(intrinsic, width, height)
        self._ensure_model()
        torch = self._torch
        tensor = torch.as_tensor(rgb, device=self._target).permute(2, 0, 1)
        with torch.inference_mode():
            output = self._model.infer(tensor, num_tokens=self.num_tokens,
                                      resolution_level=self.resolution_level,
                                      refine_steps=self.refine_steps, use_fp16=self.use_fp16,
                                      fov_x=fov_x, force_projection=True, apply_mask=True,
                                      return_per_step=False)
        if not isinstance(output, dict) or 'depth' not in output or 'intrinsics' not in output:
            raise ValueError('MoGe-3 infer must return depth and normalized intrinsics')
        depth = _numpy(output['depth'])
        if depth.shape != (height, width):
            raise ValueError(f'MoGe-3 depth shape {depth.shape} does not match input {(height, width)}')
        if not np.issubdtype(depth.dtype, np.number):
            raise ValueError('MoGe-3 depth must be numeric')
        valid = np.isfinite(depth) & (depth > 0)
        if 'mask' in output:
            mask = _numpy(output['mask'])
            if mask.shape != depth.shape or mask.dtype != np.bool_:
                raise ValueError('MoGe-3 mask must be a boolean array on the input grid')
            valid &= mask
        if not np.any(valid):
            raise ValueError('MoGe-3 prediction has no finite positive masked depth')
        matrix = _numpy(output['intrinsics']).astype(np.float64, copy=True)
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
            raise ValueError('MoGe-3 returned invalid normalized intrinsics')
        matrix[0] *= width
        matrix[1] *= height
        _intrinsic_fov_x(matrix, width, height)
        if intrinsic is not None and not np.allclose(matrix, intrinsic, rtol=1e-4, atol=1e-3):
            raise ValueError('MoGe-3 returned intrinsics inconsistent with the supplied final K/FOV')
        depth = np.where(valid, depth, 0.).astype(np.float32)
        if not np.isfinite(depth).all():
            raise ValueError('MoGe-3 depth is outside finite float32 range')
        metadata = {**self.metadata, 'width': width, 'height': height,
                    'fov_x_degrees': fov_x, 'valid_pixels': int(np.count_nonzero(valid)),
                    'valid_fraction': float(np.mean(valid)), 'model_mask_present': 'mask' in output}
        return {'depth': depth, 'mask': valid.copy(), 'intrinsics': matrix,
                'metadata': metadata}

    def close(self):
        self._model = None
        gc.collect()
        if self._torch is not None and self._target is not None and self._target.type == 'cuda':
            self._torch.cuda.empty_cache()
        self._target = None
        self._torch = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
