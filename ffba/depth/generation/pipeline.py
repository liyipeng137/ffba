"""Scale-align Pi3X depth after FFBA, retaining all but gross frame outliers."""
from __future__ import annotations

import argparse
import gc
from functools import partial
from importlib.metadata import PackageNotFoundError, version
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image
import yaml

from ffba.depth.config import DEFAULT_CONFIG, load_config
from .storage import FileHasher, QualityFailure, StageStore, write_json


ROOT = Path(__file__).resolve().parents[3]
STAGES = ('prepare', 'infer', 'calibrate', 'correct', 'validate', 'fuse', 'export')


def _grid(width, height, long_side):
    scale = long_side / max(width, height)
    return max(14, round(width * scale / 14) * 14), max(14, round(height * scale / 14) * 14)


def _depth_path(root, frame):
    return Path(root) / 'depth_npy' / (frame['key'] + '.npy')


def _save_npy(root, frame, depth):
    path = _depth_path(root, frame)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.asarray(depth, dtype=np.float32))


def _names(path, names):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(''.join(name + '\n' for name in names))


def _quality_options(config):
    options = dict(config['global_depth']['quality'])
    options.pop('max_drop_ratio')
    limits = config['global_depth']['tsdf']
    return dict(options, depth_min=limits['depth_min'], depth_max=limits['depth_max'],
                min_valid_pixels=limits['min_valid_pixels'],
                pixel_reference_long_side=config['global_depth']['long_side'])


def _check_budget(scene, kept, config, report_path):
    count, total = len(kept), len(scene['frames'])
    dropped = total - count
    ratio = config['global_depth']['quality']['max_drop_ratio']
    if not count or dropped > total * ratio + 1e-9:
        raise QualityFailure(f'Global depth quality failed: {dropped}/{total} frames dropped '
                             f'(limit {ratio:.1%}); inspect {report_path}')


def _lingbot_checkpoint(model):
    """No model download is implied by enabling optional repair."""
    path = Path(model).expanduser()
    if path.is_dir():
        path /= 'model.pt'
    if path.is_file():
        return path.absolute()
    if path.is_absolute() or str(model).startswith(('./', '../', '~')):
        raise FileNotFoundError(f'LingBot checkpoint is missing: {path}')
    try:
        from huggingface_hub import try_to_load_from_cache
        cached = try_to_load_from_cache(model, 'model.pt')
    except ImportError as exc:
        raise FileNotFoundError('Configure an existing local LingBot checkpoint for optional repair') from exc
    if not isinstance(cached, str) or not Path(cached).is_file():
        raise FileNotFoundError('LingBot is not cached; set depth_postprocess.lingbot.model to a local checkpoint')
    return Path(cached).absolute()


def _identity(config, scene, hasher, from_corrected=None):
    inputs = {}
    for path in sorted(Path(scene['model_dir']).iterdir()):
        if path.is_file() and path.suffix in ('.bin', '.txt'):
            inputs[str(path.absolute())] = hasher(path)
    for frame in scene['frames']:
        path = Path(scene['image_dir']) / frame['name']
        inputs[str(path)] = hasher(path)
        if from_corrected is not None:
            path = _depth_path(from_corrected, frame)
            inputs[str(path)] = hasher(path)
    sources = list(Path(__file__).parent.glob('*.py'))
    sources.extend(ROOT.joinpath('feedforward/pi3x_model').rglob('*.py'))
    sources.extend(ROOT.joinpath('ffba/depth', name) for name in (
        'colmap.py', 'correction.py', 'correct.py', 'layering.py', 'admission.py',
        'fusion.py', 'projection.py'))
    sources.extend((DEFAULT_CONFIG, ROOT / 'ffba/depth/config.py', ROOT / 'ffba/config_io.py'))
    correction = dict(config['depth_postprocess'])
    if not config['global_depth']['repair']['enabled']:
        correction.pop('lingbot', None)
    result = dict(inputs_sha256=inputs, global_depth=config['global_depth'],
                  postprocess=correction, device=config['runtime']['device'],
                  input_source='pi3x_inference' if from_corrected is None else 'existing_corrected_depth',
                  conventions=dict(depth='camera_Z', units='final_BA_scene_units', pixel_center=.5))
    if from_corrected is None:
        from .pi3x import _resolve_checkpoint
        checkpoint, revision = _resolve_checkpoint(config['global_depth']['checkpoint'])
        result.update(pi3x_checkpoint=str(checkpoint), pi3x_revision=revision, pi3x_sha256=hasher(checkpoint))
    else:
        result['corrected_source'] = str(from_corrected)
    result['cuda_allocator'] = {key: os.environ[key] for key in ('PYTORCH_CUDA_ALLOC_CONF', 'PYTORCH_ALLOC_CONF')
                                if key in os.environ}
    if config['global_depth']['repair']['enabled']:
        lingbot = _lingbot_checkpoint(config['depth_postprocess']['lingbot']['model'])
        result['lingbot_checkpoint'] = str(lingbot)
        result['lingbot_sha256'] = hasher(lingbot)
        sources.append(ROOT / 'ffba/depth/lingbot.py')
        sources.extend(ROOT.joinpath('third_party/lingbot-depth/mdm').rglob('*.py'))
    result['code_sha256'] = {str(p.relative_to(ROOT)): hasher(p) for p in sorted(set(sources))}
    runtime = {'python': sys.version}
    for package in ('numpy', 'torch', 'torchvision', 'open3d', 'opencv-python', 'huggingface-hub', 'safetensors'):
        try:
            runtime[package] = version(package)
        except PackageNotFoundError:
            runtime[package] = None
    result['runtime'] = runtime
    return result


def _prepare(scene, config, folder):
    from .scene import make_blocks
    g = config['global_depth']
    blocks = make_blocks(scene, block_size=g['block_size'], overlap=g['context'])
    cameras = [{key: np.asarray(f[key]).tolist() if key in ('K', 'w2c') else f[key]
                for key in ('image_id', 'name', 'key', 'width', 'height', 'K', 'w2c')}
               for f in scene['frames']]
    report = dict(num_frames=len(cameras), blocks=blocks, cameras=cameras,
                  source_model=scene['model_dir'], images=scene['image_dir'])
    write_json(folder / 'scene.json', report)
    return report


def _infer(scene, blocks, config, folder):
    from .pi3x import load_pi3x
    g = config['global_depth']
    predictor = load_pi3x(dict(checkpoint=g['checkpoint'], seed=g['seed']),
                          device=config['runtime']['device'])
    records = []
    try:
        # Check a largest block first: an OOM is an execution failure, never a dropped frame.
        for block in sorted(blocks, key=lambda b: (-len(b['members']), b['id'])):
            frames = [scene['frames'][i] for i in block['members']]
            sizes = [_grid(f['width'], f['height'], g['long_side']) for f in frames]
            if len(set(sizes)) != 1:
                raise ValueError('Pi3X block images must share an aspect-compatible inference grid')
            images, intrinsics = [], []
            for frame, (width, height) in zip(frames, sizes, strict=True):
                with Image.open(frame['image_path']) as image:
                    images.append(np.asarray(image.convert('RGB').resize((width, height), Image.Resampling.LANCZOS)))
                k = frame['K'].astype(np.float32).copy()
                k[0] *= width / frame['width']
                k[1] *= height / frame['height']
                intrinsics.append(k)
            print(f"[PI3X] {block['name']} views={len(frames)} grid={sizes[0]}", flush=True)
            prediction = predictor.predict(images, np.stack(intrinsics), np.stack([f['w2c'] for f in frames]))
            depth = np.asarray(prediction['depth'], dtype=np.float32)
            expected = (len(frames), sizes[0][1], sizes[0][0])
            if depth.shape != expected:
                raise ValueError(f'Pi3X changed the input pixel grid: {depth.shape} != {expected}')
            block_dir = folder / block['name']
            for i, frame in enumerate(frames):
                valid = np.isfinite(depth[i]) & (depth[i] > 0)
                _save_npy(block_dir, frame, np.where(valid, depth[i], 0))
                path = block_dir / 'confidence_npy' / (frame['key'] + '.npy')
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, np.asarray(prediction['confidence'][i], dtype=np.float32))
            camera_data = dict(input_intrinsics=np.stack(intrinsics), input_w2c=np.stack([f['w2c'] for f in frames]))
            for key in ('predicted_w2c', 'predicted_intrinsics'):
                if prediction.get(key) is not None:
                    camera_data[key] = prediction[key]
            np.savez_compressed(block_dir / 'cameras.npz', **camera_data)
            record = dict(block=block, grid_wh=list(sizes[0]), metadata=prediction.get('metadata', {}))
            write_json(block_dir / 'inference.json', record)
            records.append(record)
            del prediction, depth, images
    finally:
        predictor.close()
        gc.collect()
    return dict(num_blocks=len(records), blocks=records, outputs=dict(raw_depth=str(folder)))


def _calibrate(scene, blocks, config, raw, folder):
    from .scene import calibrate_blocks
    return calibrate_blocks(scene, blocks, raw, folder,
                            min_anchors=config['depth_postprocess']['min_anchors'],
                            grid_size=config['global_depth']['quality']['grid_size'])


def _correct(scene, config, calibrated, folder):
    from ffba.depth.correct import run_correction
    d = config['depth_postprocess']
    limits = config['global_depth']['tsdf']
    return run_correction(scene['model_dir'], calibrated, folder, mode='scalar',
                          min_anchors=d['min_anchors'], ratio_clip=d['ratio_clip'],
                          clamp=d['clamp'], min_depth_span=d['min_depth_span'],
                          depth_min=limits['depth_min'], depth_max=limits['depth_max'], **d['detector'])


def _preflight_corrected(scene, source):
    source = Path(source).expanduser().resolve()
    for frame in scene['frames']:
        path = _depth_path(source, frame)
        if not path.is_file():
            raise FileNotFoundError(f'Missing corrected camera-Z depth: {path}')
        depth = np.load(path, mmap_mode='r', allow_pickle=False)
        if depth.shape != (frame['height'], frame['width']) or not np.issubdtype(depth.dtype, np.floating):
            raise ValueError(f'Corrected depth must be floating camera-Z on the working RGB grid: {path}')
    return source


def _reuse_corrected(scene, config, source, folder):
    """Only diagnose an explicitly supplied corrected input; never rescale it."""
    from ffba.depth.layering import run_layer_detection
    limits = config['global_depth']['tsdf']
    detection = run_layer_detection(scene['model_dir'], source, folder,
                                    depth_min=limits['depth_min'], depth_max=limits['depth_max'],
                                    **config['depth_postprocess']['detector'])
    result = dict(source='existing_corrected_depth', correction={'skipped': True},
                  detection=detection, untrusted_frames=detection['untrusted_frames'],
                  outputs={'depth_scaled': str(source)})
    write_json(folder / 'reused_input.json', result)
    return result


def _fuse(scene, config, depth_dir, mesh, kept):
    from ffba.depth.fusion import fuse_depths
    limits = config['global_depth']['tsdf']
    kept = set(kept)
    return fuse_depths(scene['model_dir'], depth_dir, scene['image_dir'], mesh,
                       excluded_frames=[f['name'] for f in scene['frames'] if f['name'] not in kept],
                       voxel_length=limits['voxel_length'], sdf_trunc=limits['sdf_trunc'],
                       depth_min=limits['depth_min'], depth_max=limits['depth_max'],
                       min_valid_pixels=limits['min_valid_pixels'], num_points=0)


def _fuse_stage(scene, config, selection, folder):
    limits = config['global_depth']['tsdf']
    if not limits['enabled']:
        return dict(status='disabled', mesh=None)
    kept = set(selection['final_frames'])
    eligible, omitted = [], []
    for frame in scene['frames']:
        if frame['name'] not in kept:
            continue
        depth = np.load(_depth_path(selection['outputs']['depth_dir'], frame), mmap_mode='r', allow_pickle=False)
        count = np.count_nonzero(np.isfinite(depth) & (depth > limits['depth_min']) & (depth < limits['depth_max']))
        (eligible if count >= limits['min_valid_pixels'] else omitted).append(frame['name'])
    if not eligible:
        report = dict(status='no_in_range_geometry', mesh=None, omitted_from_mesh=omitted,
                      primary_depth_policy='retained independently of optional TSDF coverage')
    else:
        try:
            result = _fuse(scene, config, selection['outputs']['depth_dir'],
                           folder / 'candidate_mesh.ply', eligible)
            report = dict(status='completed', mesh=result['outputs']['mesh'], fusion=result,
                          omitted_from_mesh=omitted)
        except RuntimeError as exc:
            if 'TSDF fusion produced an empty mesh' not in str(exc):
                raise
            report = dict(status='empty_geometry', mesh=None, omitted_from_mesh=omitted, warning=str(exc))
    write_json(folder / 'mesh_report.json', report)
    return report


def _raycaster(mesh_path):
    import open3d as o3d
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    if not len(mesh.triangles):
        raise QualityFailure(f'TSDF mesh has no triangles: {mesh_path}')
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    return o3d, scene


def _project(frame, caster, config):
    from ffba.depth.projection import raycast_mesh_depth
    limits = config['global_depth']['tsdf']
    return raycast_mesh_depth(caster[0], caster[1], frame['w2c'], frame['K'],
                              frame['width'], frame['height'], limits['depth_min'], limits['depth_max'])


def _repair(scene, config, initial, folder):
    """Optional bounded, single-model repair; runtime errors remain fatal."""
    from ffba.depth.lingbot import _load_lingbot_model, _normalize_intrinsic
    from .quality import validate_depths
    import torch
    kept = initial.get('repair_reference_names', initial['accepted_frames'])
    mesh = folder / 'seed_mesh.ply'
    _fuse(scene, config, initial['outputs']['depth_dir'], mesh, kept)
    caster = _raycaster(mesh)
    model = _load_lingbot_model(str(_lingbot_checkpoint(config['depth_postprocess']['lingbot']['model'])),
                                torch.device(config['runtime']['device']))
    candidates, failures = [], []
    raw = folder / 'repaired_raw'
    options = config['depth_postprocess']['lingbot']
    try:
        with torch.inference_mode():
            for frame in scene['frames']:
                if frame['name'] not in initial['dropped_frames']:
                    continue
                guidance = _project(frame, caster, config)
                if np.count_nonzero(guidance > 0) < config['global_depth']['tsdf']['min_valid_pixels']:
                    failures.append(dict(image_name=frame['name'], reason='no_seed_geometry_support'))
                    continue
                with Image.open(frame['image_path']) as image:
                    rgb = np.asarray(image.convert('RGB'), dtype=np.float32) / 255.
                device = torch.device(config['runtime']['device'])
                output = model.infer(
                    torch.as_tensor(rgb, device=device).permute(2, 0, 1)[None],
                    depth_in=torch.as_tensor(guidance, device=device)[None],
                    intrinsics=torch.as_tensor(_normalize_intrinsic(frame['K'], frame['width'], frame['height']), device=device)[None],
                    use_fp16=options['use_fp16'], enable_depth_mask=options['enable_depth_mask'])
                if not isinstance(output, dict) or 'depth' not in output:
                    raise RuntimeError('LingBot infer must return depth')
                depth = output['depth'].detach().float().cpu().numpy()
                if depth.shape not in ((1, frame['height'], frame['width']), (1, 1, frame['height'], frame['width'])):
                    raise ValueError('LingBot output does not match the fixed working RGB grid')
                depth = depth.reshape(frame['height'], frame['width'])
                valid = np.isfinite(depth) & (depth > 0)
                if not valid.any():
                    failures.append(dict(image_name=frame['name'], reason='insufficient_repaired_depth'))
                    continue
                _save_npy(raw, frame, np.where(valid, depth, 0))
                candidates.append(frame['name'])
    finally:
        del model, caster
        gc.collect()
        if config['runtime']['device'].startswith('cuda'):
            torch.cuda.empty_cache()
    write_json(folder / 'repair_failures.json', failures)
    if not candidates:
        return dict(accepted_frames=[], dropped_frames=initial['dropped_frames'], frames=[],
                    outputs=dict(depth_dir=str(folder / 'rechecked')), failures=failures)
    report = validate_depths(scene, raw, folder / 'rechecked', options=_quality_options(config),
                            reference_dir=initial['outputs']['depth_dir'], reference_names=kept,
                            target_names=candidates)
    report['failures'] = failures
    write_json(folder / 'repair_validation.json', report)
    return report


def _validate(scene, config, correction, folder):
    from ffba.depth.admission import run_fusion_admission
    from .quality import validate_depths
    corrected = correction['outputs']['depth_scaled']
    limits = config['global_depth']['tsdf']
    seed = run_fusion_admission(scene['model_dir'], corrected, folder / 'seed_admission',
                                excluded_frames=correction['untrusted_frames'],
                                depth_min=limits['depth_min'], depth_max=limits['depth_max'],
                                **{k: v for k, v in config['depth_postprocess']['fusion_admission'].items()
                                   if k != 'enabled'})
    seed_names = [row['image_name'] for row in seed['frames'] if row['status'] == 'trusted']
    initial = validate_depths(scene, corrected, folder / 'initial', options=_quality_options(config),
                             reference_names=seed_names)
    initial['repair_reference_names'] = sorted(set(seed_names) & set(initial['accepted_frames']))
    repaired = dict(accepted_frames=[], frames=[])
    if config['global_depth']['repair']['enabled'] and initial['dropped_frames']:
        if len(initial['repair_reference_names']) >= config['global_depth']['quality']['min_support_views']:
            repaired = _repair(scene, config, initial, folder / 'repair')
        else:
            write_json(folder / 'repair_skipped.json', {'reason': 'insufficient_independent_seed_geometry'})
    original = set(initial['accepted_frames'])
    recovered = set(repaired['accepted_frames'])
    kept = original | recovered
    destination = folder / 'validated_depth'
    statuses = []
    initial_records = {row['image_name']: row for row in initial['frames']}
    repaired_records = {row['image_name']: row for row in repaired['frames']}
    for frame in scene['frames']:
        name = frame['name']
        status = 'accepted' if name in original else ('repaired' if name in recovered else 'dropped')
        record = dict(image_name=name, image_id=frame['image_id'], depth_key=frame['key'], status=status,
                      initial=initial_records[name], repair=repaired_records.get(name))
        if name in kept:
            source = Path(initial['outputs']['depth_dir'] if name in original else repaired['outputs']['depth_dir'])
            for subdir, suffix in (('depth_npy', '.npy'), ('valid_mask', '.png')):
                target = destination / subdir / (frame['key'] + suffix)
                target.parent.mkdir(parents=True, exist_ok=True)
                original_path = source / subdir / (frame['key'] + suffix)
                try:
                    os.link(original_path, target)
                except OSError:
                    shutil.copyfile(original_path, target)
        statuses.append(record)
    report = dict(accepted_frames=sorted(original), repaired_frames=sorted(recovered),
                  final_frames=sorted(kept), dropped_frames=[f['name'] for f in scene['frames'] if f['name'] not in kept],
                  repair_enabled=config['global_depth']['repair']['enabled'], frames=statuses,
                  outputs=dict(depth_dir=str(destination)))
    for label in ('accepted_frames', 'repaired_frames', 'final_frames', 'dropped_frames'):
        _names(folder / (label + '.txt'), report[label])
    write_json(folder / 'selection.json', report)
    _check_budget(scene, kept, config, folder / 'selection.json')
    return report


def _export(scene, config, selection, initial_mesh, folder, output):
    from ffba.depth.correction import save_depth_three_formats
    kept = list(selection['final_frames'])
    validated = selection['outputs']['depth_dir']
    _check_budget(scene, kept, config, folder)
    global_dir = output / 'global_depth'
    statuses = {r['image_name']: dict(r) for r in selection['frames']}
    saturation = 0
    for frame in scene['frames']:
        name = frame['name']
        if name not in kept:
            continue
        # Preserve the complete corrected map. Optional mesh holes, fine
        # reprojection errors, and low overlap never clip the main delivery.
        depth = np.load(_depth_path(validated, frame), allow_pickle=False)
        save_depth_three_formats(depth, frame['key'], global_dir)
        mask_path = global_dir / 'valid_mask' / (frame['key'] + '.png')
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray((depth > 0).astype(np.uint8) * 255).save(mask_path)
        saturation += int(np.count_nonzero(depth > np.iinfo(np.uint16).max / 1000.))
        statuses[name].update(output_source='lingbot_repaired' if statuses[name]['status'] == 'repaired' else 'pi3x_scalar_corrected',
                              valid_pixels=int(np.count_nonzero(depth)))
    mesh_output = None
    if initial_mesh is not None:
        mesh = Path(initial_mesh)
        geometry = output / 'geometry'
        geometry.mkdir(parents=True, exist_ok=True)
        mesh_output = str(geometry / 'final_mesh.ply')
        shutil.copyfile(mesh, mesh_output)
        fusion_record = mesh.with_suffix('.fusion.json')
        if fusion_record.is_file():
            fusion = json.loads(fusion_record.read_text())
            fusion['outputs']['mesh'] = mesh_output
            write_json(geometry / 'final_mesh.fusion.json', fusion)
    ordered = [statuses[f['name']] for f in scene['frames']]
    ledgers = dict(accepted_frames=[r['image_name'] for r in ordered if r['status'] == 'accepted'],
                   repaired_frames=[r['image_name'] for r in ordered if r['status'] == 'repaired'],
                   dropped_frames=[r['image_name'] for r in ordered if r['status'] == 'dropped'],
                   final_frames=kept)
    for label, names in ledgers.items():
        _names(output / (label + '.txt'), names)
    write_json(output / 'frame_status.json', ordered)
    result = dict(status='completed', num_input_frames=len(scene['frames']), num_final_frames=len(kept),
                  num_dropped_frames=len(ledgers['dropped_frames']), num_repaired_frames=len(ledgers['repaired_frames']),
                  depth_convention='camera_Z_in_final_BA_scene_units', source='aligned_per_view_depth',
                  quality_policy='only_empty_or_evidence_backed_gross_frame_offsets_are_dropped',
                  pixel_policy='all_finite_positive_corrected_depth_is_preserved',
                  uint16_scale=1000., uint16_saturated_pixels=saturation,
                  repair_enabled=config['global_depth']['repair']['enabled'],
                  outputs=dict(global_depth=str(global_dir), validated_depth=validated,
                               mesh=mesh_output, frame_status=str(output / 'frame_status.json')),
                  **ledgers)
    write_json(folder / 'export.json', result)
    write_json(output / 'summary.json', result)
    return result


def run(refined, images, output, config_path=DEFAULT_CONFIG, stage='all', from_corrected=None):
    from .scene import load_scene
    config = load_config(config_path)
    if from_corrected is None and config['depth_postprocess']['mode'] != 'scalar':
        raise ValueError('Global-depth generation uses scalar correction; set depth_postprocess.mode: scalar')
    if stage == 'all' and (config['global_depth']['tsdf']['enabled'] or config['global_depth']['repair']['enabled']) and importlib.util.find_spec('open3d') is None:
        raise RuntimeError('Requested TSDF/repair requires Open3D from requirements-depth.txt; depth export alone can disable TSDF')
    if config['global_depth']['repair']['enabled']:
        _lingbot_checkpoint(config['depth_postprocess']['lingbot']['model'])
        if not (ROOT / 'third_party/lingbot-depth/mdm/model/v2.py').is_file():
            raise RuntimeError('Optional repair requires the third_party/lingbot-depth checkout')
    if config['runtime']['device'].startswith('cuda') and 'PYTORCH_CUDA_ALLOC_CONF' not in os.environ:
        os.environ['PYTORCH_CUDA_ALLOC_CONF'] = os.environ.get('PYTORCH_ALLOC_CONF', 'expandable_segments:True')
    scene = load_scene(refined, images)
    if from_corrected is None and len(scene['frames']) < 2:
        raise ValueError('Pi3X generation requires at least two registered frames')
    output = Path(output).expanduser().resolve()
    protected = [Path(scene['model_dir']), Path(scene['image_dir'])]
    if from_corrected is not None:
        from_corrected = Path(from_corrected).expanduser().resolve()
        protected.append(from_corrected)
    for source in protected:
        if output == source or output.is_relative_to(source):
            raise ValueError('Global-depth output must be outside source COLMAP/RGB/corrected directories')
    if from_corrected is not None:
        from_corrected = _preflight_corrected(scene, from_corrected)
    hasher = FileHasher()
    store = StageStore(output, _identity(config, scene, hasher, from_corrected), hasher)
    (output / 'resolved_config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    results = {}
    names = STAGES if stage == 'all' else STAGES[:STAGES.index(stage) + 1]
    if from_corrected is not None:
        if stage in ('infer', 'calibrate'):
            raise ValueError('--from_corrected bypasses infer/calibrate; choose prepare, correct, validate, fuse, export or all')
        names = tuple(name for name in names if name not in ('infer', 'calibrate'))
    for name in names:
        extra = ()
        if name == 'prepare':
            function = partial(_prepare, scene, config)
        elif name == 'infer':
            function = partial(_infer, scene, results['prepare']['blocks'], config)
        elif name == 'calibrate':
            function = partial(_calibrate, scene, results['prepare']['blocks'], config,
                               results['infer']['outputs']['raw_depth'])
        elif name == 'correct':
            function = (partial(_reuse_corrected, scene, config, from_corrected) if from_corrected is not None else
                        partial(_correct, scene, config, results['calibrate']['outputs']['depth_dir']))
        elif name == 'validate':
            function = partial(_validate, scene, config, results['correct'])
        elif name == 'fuse':
            function = partial(_fuse_stage, scene, config, results['validate'])
        else:
            function = partial(_export, scene, config, results['validate'], results['fuse']['mesh'], output=output)
            extra = tuple(output / path for path in ('global_depth', 'geometry', 'summary.json', 'frame_status.json',
                                                      'accepted_frames.txt', 'repaired_frames.txt', 'final_frames.txt', 'dropped_frames.txt'))
        results[name] = store.stage(name, function, extra)
    if names[-1] == 'export':
        store.complete(results['export'])
        print(json.dumps(results['export'], indent=2), flush=True)
    return results[names[-1]]


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument('--ffba_output', type=Path, help='FFBA output containing refined_gluemap_aba/ and images/')
    parser.add_argument('--refined', type=Path, help='Final pinhole COLMAP model, including points3D')
    parser.add_argument('--image', type=Path, help='Working RGB directory matching COLMAP names')
    parser.add_argument('--output', required=True, type=Path, help='New output directory')
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG, help='Partial override of configs/depth.yaml')
    parser.add_argument('--from_corrected', type=Path,
                        help='Reuse existing full-grid corrected depth_npy/ in a new output; no model/scale inference')
    parser.add_argument('--stage', choices=(*STAGES, 'all'), default='all', help='Run through this stage, reusing verified earlier stages')
    args = parser.parse_args(argv)
    if args.ffba_output:
        if args.refined or args.image:
            parser.error('Use --ffba_output or --refined/--image, not both')
        refined, images = args.ffba_output / 'refined_gluemap_aba', args.ffba_output / 'images'
    else:
        if not args.refined or not args.image:
            parser.error('Provide --ffba_output or both --refined and --image')
        refined, images = args.refined, args.image
    return run(refined, images, args.output, args.config, args.stage, from_corrected=args.from_corrected)
