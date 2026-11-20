"""Run Depth Pro 2 on ordered FFBA work images with a fixed focal length."""
from dataclasses import replace
from importlib import import_module
from math import isfinite
from pathlib import Path
import sys

import numpy as np
from PIL import Image


DEFAULT_DEPTH_PRO2_MODEL = 'depthpro2-h'
DEPTH_PRO2_WINDOW = 16
DEPTH_PRO2_OVERLAP = 4
DEPTH_PRO2_SOURCE = Path(__file__).resolve().parents[2] / 'third_party' / 'ml-depth-pro-2'


def _load_backend():
    package_dir = DEPTH_PRO2_SOURCE / 'src' / 'depth_pro_2'
    if not (package_dir / '__init__.py').is_file():
        raise FileNotFoundError('Depth Pro 2 submodule is missing. From the FFBA repository, run '
                                'git submodule update --init third_party/ml-depth-pro-2')
    source_path = str(package_dir.parent)
    sys.path.insert(0, source_path)
    try:
        backend = import_module('depth_pro_2')
    except ImportError as exc:
        raise ImportError('Depth Pro 2 dependencies are unavailable. From the FFBA repository, run '
                          f'pip install ./third_party/ml-depth-pro-2. {exc}') from exc
    finally:
        sys.path.remove(source_path)
    if not Path(backend.__file__).resolve().is_relative_to(package_dir.resolve()):
        raise RuntimeError(f'Depth Pro 2 was already imported from another checkout: {backend.__file__}')
    return backend


def predict_depth_sequence(image_paths, focal_length_px, *, model_name=DEFAULT_DEPTH_PRO2_MODEL,
                           device='cuda'):
    """Yield float32 camera-Z in meters on each original work-image grid."""
    paths = tuple(image_paths)
    focal = float(focal_length_px)
    if not paths:
        raise ValueError('Depth Pro 2 requires at least one work image')
    if not isfinite(focal) or focal <= 0:
        raise ValueError('Depth Pro 2 requires a finite positive focal length in work-image pixels')
    with Image.open(paths[0]) as image:
        width, height = image.size

    backend = _load_backend()
    if model_name not in backend.PRESETS:
        raise ValueError(f'Unknown Depth Pro 2 model {model_name!r}; choose from {sorted(backend.PRESETS)}')
    config = replace(backend.PRESETS[model_name], fov_checkpoint_uri=None)
    if config.checkpoint_uri is not None:
        local_checkpoint = DEPTH_PRO2_SOURCE / 'checkpoints' / Path(config.checkpoint_uri).name
        if local_checkpoint.is_file():
            config = replace(config, checkpoint_uri=local_checkpoint)
    model, transform = backend.create_model_and_transforms(config, device=device)

    def frames():
        for path in paths:
            with Image.open(path) as image:
                if image.size != (width, height):
                    raise ValueError(f'Depth Pro 2 work image {path} has size {image.size}; '
                                     f'expected {(width, height)}')
                rgb = np.array(image.convert('RGB'))
            yield transform(rgb)

    predictions = model.infer_video(frames(), window=DEPTH_PRO2_WINDOW, overlap=DEPTH_PRO2_OVERLAP,
                                    f_px=focal, mode='buffered')
    for path, prediction in zip(paths, predictions, strict=True):
        depth = prediction['depth']
        if depth is None or tuple(depth.shape) != (height, width):
            shape = None if depth is None else tuple(depth.shape)
            raise RuntimeError(f'Depth Pro 2 returned depth grid {shape} for {path}; '
                               f'expected {(height, width)}')
        yield depth.detach().cpu().numpy().astype(np.float32, copy=False)
