"""Bounded-batch LingBot refinement with explicit frame/depth identities.

Torch and the optional model are imported only for a nonempty inference request.
Depth input and output use camera Z in the COLMAP reconstruction's units.
"""
from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

DEFAULT_LINGBOT_MODEL = 'robbyant/lingbot-depth-pretrain-vitl-14-v0.5'


def _ensure_lingbot_import_path():
    root = Path(__file__).resolve().parents[2] / 'third_party' / 'lingbot-depth'
    if not (root / 'mdm' / 'model' / 'v2.py').is_file():
        raise FileNotFoundError(f'LingBot-Depth checkout not found: {root}')
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def _load_lingbot_model(model_name, device):
    model_path = Path(model_name).expanduser()
    if model_path.is_dir():
        model_path = model_path / 'model.pt'
        if not model_path.is_file():
            raise FileNotFoundError(f'LingBot model directory has no model.pt: {model_path.parent}')
        model_name = str(model_path)
    elif model_path.is_file():
        model_name = str(model_path)
    _ensure_lingbot_import_path()
    from mdm.model.v2 import MDMModel
    return MDMModel.from_pretrained(model_name).to(device).eval()


def _image_to_numpy_rgb(image):
    if isinstance(image, (str, Path)):
        with Image.open(image) as handle:
            return np.asarray(handle.convert('RGB'))
    if hasattr(image, 'detach'):
        image = image.detach().cpu().numpy()
    image = np.asarray(image)
    if image.ndim == 3 and image.shape[0] == 3 and image.shape[-1] != 3:
        image = np.transpose(image, (1, 2, 0))
    if image.ndim != 3 or image.shape[-1] != 3 or not image.size:
        raise ValueError(f'RGB image must be HxWx3 or 3xHxW, got {image.shape}')
    image = np.nan_to_num(image, nan=0., posinf=1., neginf=0.)
    if image.dtype != np.uint8:
        if float(image.max()) <= 1.5:
            image = image * 255.
        image = np.clip(image, 0, 255).astype(np.uint8)
    return image


def _normalize_intrinsic(intrinsic, width, height):
    matrix = np.asarray(intrinsic, dtype=np.float32).copy()
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or min(matrix[0, 0], matrix[1, 1]) <= 0:
        raise ValueError('Expected finite 3x3 pinhole intrinsics with positive focal length')
    matrix[0, :] /= width
    matrix[1, :] /= height
    return matrix


def _save_refined_depth(depth, key, output_dir):
    from .correction import save_depth_three_formats
    save_depth_three_formats(depth, key, output_dir)
    # Preserve the original algos API's PNG directory alongside shared depth_u16.
    path = Path(output_dir) / 'depth_png' / (key + '.png')
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(depth * 1000., 0, 65535).astype(np.uint16)).save(path)


def _write_summary(output_dir, summary):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'lingbot_summary.json').write_text(json.dumps(summary, indent=2))
    return summary


def run_lingbot_depth_refinement(images, image_names, depth_npy_dir, output_dir,
                                 intrinsic, model_name=DEFAULT_LINGBOT_MODEL,
                                 device='cuda', use_fp16=True, enable_depth_mask=True,
                                 depth_image_names=None, *, batch_size=1):
    """Refine all requested frames, failing on any missing input.

    RGB arrays/tensors remain supported; paths load only for the current batch.
    Relative directories are retained, without index-based frame fallback.
    Consecutive equally sized images batch; models release on success or error.
    """
    from .colmap import depth_key
    count = len(images)
    names = list(image_names)
    depth_names = names if depth_image_names is None else list(depth_image_names)
    if len(names) != count or len(depth_names) != count:
        raise ValueError('images, image_names and depth_image_names must have equal lengths')
    if int(batch_size) != batch_size or batch_size < 1:
        raise ValueError('batch_size must be a positive integer')
    keys = [depth_key(name) for name in names]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate LingBot output depth keys')
    summary = {'status': 'complete' if count else 'skipped', 'model': model_name,
               'output_dir': str(output_dir), 'num_processed': 0, 'num_skipped': 0,
               'frame_keys': keys, 'batch_size': int(batch_size),
               'depth_convention': 'camera_Z', 'reason': None if count else 'no_bad_frames'}
    if not count:
        return _write_summary(output_dir, summary)
    matrices = np.asarray(intrinsic, dtype=np.float32)
    if matrices.shape == (3, 3):
        matrices = np.broadcast_to(matrices, (count, 3, 3))
    if matrices.shape != (count, 3, 3):
        raise ValueError(f'Expected intrinsic shape (3,3) or ({count},3,3), got {matrices.shape}')
    paths = [Path(depth_npy_dir) / (depth_key(name) + '.npy') for name in depth_names]
    # Preflight every requested identity before allocating a model.
    for index, path in enumerate(paths):
        if not path.is_file():
            raise FileNotFoundError(f'Missing projected depth for {names[index]}: {path}')
        probe = np.load(path, mmap_mode='r', allow_pickle=False)
        if probe.ndim != 2 or not np.issubdtype(probe.dtype, np.number):
            raise ValueError(f'Projected depth must be a numeric HxW array: {path}')
        if not np.any(np.isfinite(probe) & (probe > 0)):
            raise ValueError(f'Projected depth has no positive anchors: {path}')
        _normalize_intrinsic(matrices[index], 1, 1)
        if isinstance(images[index], (str, Path)) and not Path(images[index]).is_file():
            raise FileNotFoundError(f'Missing RGB image: {images[index]}')
    import torch
    target = torch.device(device)
    if target.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('LingBot requested CUDA but CUDA is unavailable; select device=cpu explicitly')
    summary['device'] = str(target)
    summary['use_fp16'] = bool(use_fp16)
    model = None
    pending = None
    try:
        model = _load_lingbot_model(model_name, target)
        start = 0
        with torch.inference_mode():
            while start < count:
                image = pending if pending is not None else _image_to_numpy_rgb(images[start])
                pending = None
                batch = [image]
                while len(batch) < batch_size and start + len(batch) < count:
                    candidate = _image_to_numpy_rgb(images[start + len(batch)])
                    if candidate.shape != image.shape:
                        pending = candidate
                        break
                    batch.append(candidate)
                height, width = image.shape[:2]
                depths, norm_k = [], []
                for offset in range(len(batch)):
                    index = start + offset
                    depth = np.asarray(np.load(paths[index], allow_pickle=False), dtype=np.float32)
                    depth = np.where(np.isfinite(depth) & (depth > 0), depth, 0).astype(np.float32)
                    if depth.shape != (height, width):
                        depth = np.asarray(Image.fromarray(depth).resize((width, height), Image.Resampling.NEAREST))
                    if not np.any(depth > 0):
                        raise ValueError(f'Projected anchors vanish after resizing: {names[index]}')
                    depths.append(depth)
                    norm_k.append(_normalize_intrinsic(matrices[index], width, height))
                image_t = torch.as_tensor(np.stack(batch).astype(np.float32) / 255., device=target).permute(0, 3, 1, 2)
                depth_t = torch.as_tensor(np.stack(depths), device=target)
                k_t = torch.as_tensor(np.stack(norm_k), device=target)
                output = model.infer(image_t, depth_in=depth_t, intrinsics=k_t,
                                     use_fp16=use_fp16, enable_depth_mask=enable_depth_mask)
                if not isinstance(output, dict) or 'depth' not in output:
                    raise ValueError('LingBot infer must return a dictionary containing depth')
                prediction = output['depth']
                if hasattr(prediction, 'detach'):
                    prediction = prediction.detach().cpu().numpy()
                prediction = np.asarray(prediction)
                if prediction.ndim == 4 and prediction.shape[1] == 1:
                    prediction = prediction[:, 0]
                if prediction.ndim == 2 and len(batch) == 1:
                    prediction = prediction[None]
                if prediction.shape != (len(batch), height, width):
                    raise ValueError(f'LingBot depth shape {prediction.shape} does not match batch {(len(batch), height, width)}')
                for offset, result in enumerate(prediction):
                    valid = np.isfinite(result) & (result > 0)
                    if not np.any(valid):
                        raise RuntimeError(f'LingBot produced no valid depth for {names[start + offset]}')
                    _save_refined_depth(np.where(valid, result, 0).astype(np.float32), keys[start + offset], output_dir)
                    summary['num_processed'] += 1
                start += len(batch)
                del output, prediction, image_t, depth_t, k_t, depths, batch
    finally:
        del model
        gc.collect()
        if target.type == 'cuda':
            torch.cuda.empty_cache()
    return _write_summary(output_dir, summary)


def refine_projected_depths(refined_colmap, image_dir, depth_npy_dir, output_dir, *,
                            frame_stems, model_name=DEFAULT_LINGBOT_MODEL,
                            device='cuda', use_fp16=True, enable_depth_mask=True,
                            batch_size=1):
    """Refine only the explicit bad-frame list using each final BA camera K."""
    if frame_stems is None:
        raise ValueError('Explicit frame_stems required; [] means no bad frames')
    requested = [frame_stems] if isinstance(frame_stems, (str, Path)) else list(frame_stems)
    if not requested:
        return run_lingbot_depth_refinement([], [], depth_npy_dir, output_dir, np.eye(3),
                                            model_name, device, use_fp16, enable_depth_mask,
                                            batch_size=batch_size)
    from .colmap import read_colmap_model
    from .projection import camera_matrix, image_path, select_images
    cameras, images, _ = read_colmap_model(refined_colmap)
    selected = select_images(images, requested)
    # Match final camera pixels and load only the current batch's RGB data.
    class CameraImages:
        def __len__(self):
            return len(selected)
        def __getitem__(self, index):
            frame = selected[index]
            camera = cameras[frame['camera_id']]
            with Image.open(image_path(image_dir, frame['name'])) as handle:
                rgb = handle.convert('RGB')
                size = (int(camera['width']), int(camera['height']))
                if rgb.size != size:
                    rgb = rgb.resize(size, Image.Resampling.LANCZOS)
                return np.asarray(rgb)
    for frame in selected:
        image_path(image_dir, frame['name'])
    return run_lingbot_depth_refinement(
        CameraImages(), [frame['name'] for frame in selected], depth_npy_dir, output_dir,
        np.stack([camera_matrix(cameras[frame['camera_id']]) for frame in selected]),
        model_name, device, use_fp16, enable_depth_mask, batch_size=batch_size)


def run_lingbot_depth_refinement_from_dirs(images_dir, depth_npy_dir, output_dir,
                                          intrinsic, model_name=DEFAULT_LINGBOT_MODEL,
                                          device='cuda', use_fp16=True,
                                          enable_depth_mask=True, *, frame_stems=None,
                                          batch_size=1):
    """Legacy directory API, recursively preserving relative frame identities."""
    root = Path(images_dir)
    if frame_stems is not None:
        frame_stems = [frame_stems] if isinstance(frame_stems, (str, Path)) else list(frame_stems)
        if not frame_stems:
            return run_lingbot_depth_refinement([], [], depth_npy_dir, output_dir, intrinsic,
                                                model_name, device, use_fp16, enable_depth_mask,
                                                batch_size=batch_size)
    if not root.is_dir():
        raise FileNotFoundError(f'LingBot RGB directory is missing: {root}')
    paths = sorted(p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in ('.jpg', '.jpeg', '.png'))
    if not paths:
        raise FileNotFoundError(f'No RGB images found for LingBot refinement: {root}')
    if frame_stems is not None:
        from .projection import select_images
        rows = {i: {'name': p.relative_to(root).as_posix()} for i, p in enumerate(paths)}
        selected = select_images(rows, frame_stems)
        matrices = np.asarray(intrinsic)
        if matrices.shape == (len(paths), 3, 3):
            index_by_name = {row['name']: index for index, row in rows.items()}
            intrinsic = matrices[[index_by_name[row['name']] for row in selected]]
        paths = [root / row['name'] for row in selected]
    return run_lingbot_depth_refinement(
        paths, [p.relative_to(root).as_posix() for p in paths], depth_npy_dir, output_dir,
        intrinsic, model_name, device, use_fp16, enable_depth_mask, batch_size=batch_size)
