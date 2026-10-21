"""Standalone MoGe-3 -> fixed COLMAP sparse alignment -> trusted-frame TSDF.

This experiment is deliberately independent of the reconstruction pipeline.
The final camera poses/K are inputs and are never optimized or rewritten.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, fields
import csv
import fcntl
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
from PIL import Image

from .colmap import depth_key, read_colmap_model
from .correction import save_depth_three_formats
from .fusion import fuse_depths
from .moge_inference import (DEFAULT_MOGE3_MODEL, DEFAULT_MOGE3_REVISION,
                             Moge3DepthPredictor, _intrinsic_fov_x)
from .monocular_alignment import (AlignmentOptions, align_depth_to_anchors,
    build_sparse_anchor_index, preflight_anchor_reasons)
from .projection import camera_matrix


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def _npy(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temporary.open('wb') as stream:
        np.save(stream, value, allow_pickle=False)
    temporary.replace(path)


def _checkpoint_model(model, revision):
    path = Path(model).expanduser()
    if path.is_dir():
        path /= 'model.pt'
    if not path.is_file():
        from huggingface_hub import hf_hub_download
        path = Path(hf_hub_download(str(model), 'model.pt', revision=revision))
    return path.resolve()


def _source_identity(source_dir):
    if source_dir is not None:
        root = Path(source_dir).expanduser().resolve()
    else:
        # Finding the package does not import torch, FlexGEMM, or the model.
        from importlib.util import find_spec
        spec = find_spec('moge')
        if spec is None or not spec.submodule_search_locations:
            raise ImportError('Install official MoGe-3 or pass --moge-source CHECKOUT')
        root = Path(next(iter(spec.submodule_search_locations))).parent
    if not (root / 'moge/model/v3.py').is_file():
        raise FileNotFoundError(f'No official MoGe-3 source at {root}')
    revision = None
    if (root / '.git').exists():
        revision = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'],
                                           text=True).strip()
    return {'root': str(root), 'git_revision': revision,
            'python_sha256': {str(p.relative_to(root)): _sha(p)
                              for p in sorted((root / 'moge').rglob('*.py'))}}


def _implementation_identity():
    root = Path(__file__).resolve().parents[2]
    paths = ['ffba/depth/moge_postprocess.py', 'ffba/depth/moge_inference.py',
        'ffba/depth/monocular_alignment.py', 'ffba/depth/colmap.py',
        'ffba/depth/correction.py', 'ffba/depth/fusion.py',
        'ffba/depth/projection.py', 'scripts/moge_depth_tsdf.py']
    return {p: _sha(root / p) for p in paths}


def _package_identity():
    result = {}
    for name in ('torch', 'torchvision', 'numpy', 'scipy', 'open3d',
                 'huggingface-hub', 'utils3d_moge', 'flex_gemm', 'triton'):
        try:
            distribution = metadata.distribution(name)
            direct = distribution.read_text('direct_url.json')
            result[name] = {'version': distribution.version,
                            'direct_url': json.loads(direct) if direct else None}
        except metadata.PackageNotFoundError:
            result[name] = None
    return result


def select_shared_support(point_ids_by_frame, *, min_shared_anchors, min_track_views):
    """Prune weak locally accepted frames until independent-view support is stable.

    Each point counts at most once per frame. Inputs are anchors consistent with
    the final sparse Z, not the number of keypoint links to the same 3D point.
    """
    if min_shared_anchors < 1 or min_track_views < 2:
        raise ValueError('Shared support needs positive anchor count and >=2 views')
    active = set(point_ids_by_frame)
    points = {key: set(map(int, value)) for key, value in point_ids_by_frame.items()}
    rounds, last_counts = [], dict.fromkeys(active, 0)
    while active:
        members = defaultdict(set)
        for key in active:
            for point_id in points[key]:
                members[point_id].add(key)
        counts = Counter()
        for group in members.values():
            if len(group) >= min_track_views:
                counts.update(group)
        last_counts.update({key: int(counts[key]) for key in active})
        removed = sorted(key for key in active if counts[key] < min_shared_anchors)
        if not removed:
            break
        rounds.append({'round': len(rounds) + 1, 'active_before': len(active),
                       'removed': removed,
                       'shared_anchors': {key: int(counts[key]) for key in removed}})
        active.difference_update(removed)
    return sorted(active), last_counts, rounds


def _prediction(cache, identity, predictor, rgb_path, intrinsic):
    """An immutable per-image cache binds RGB, K, weights, code, and budget."""
    key = depth_key(identity['image_name'])
    image_fingerprint = _fingerprint(identity)
    depth_path = cache / 'depth_npy' / key / (image_fingerprint + '.npy')
    record_path = cache / 'frames' / key / (image_fingerprint + '.json')
    if record_path.exists():
        record = json.loads(record_path.read_text())
        if record['identity'] != identity or _sha(depth_path) != record['depth_sha256']:
            raise RuntimeError(f'Prediction cache identity/checksum mismatch: {key}')
        return np.load(depth_path, allow_pickle=False), record, True, depth_path
    output = predictor.predict(rgb_path, intrinsic=intrinsic)
    depth = np.asarray(output['depth'], dtype=np.float32)
    _npy(depth_path, depth)
    record = {'identity': identity, 'depth_sha256': _sha(depth_path),
              'metadata': output['metadata'], 'pixel_intrinsics': output['intrinsics'].tolist()}
    _json(record_path, record)
    return depth, record, False, depth_path


def _link_prediction(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if _sha(source) != _sha(target):
            raise RuntimeError(f'Existing raw prediction differs: {target}')
        return
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def _resume_frame(output, key, run_fingerprint):
    path = output / 'frames' / (key + '.json')
    if not path.exists():
        return None
    row = json.loads(path.read_text())
    if row['run_fingerprint'] != run_fingerprint:
        raise RuntimeError(f'Stale frame checkpoint: {key}')
    for relative, checksum in row['artifact_sha256'].items():
        if _sha(output / relative) != checksum:
            raise RuntimeError(f'Changed/incomplete frame artifact: {relative}')
    return row


def run_moge_depth_tsdf(*, colmap, image, output, model=DEFAULT_MOGE3_MODEL,
        revision=DEFAULT_MOGE3_REVISION, moge_source=None, device='cuda',
        resolution_level=9, num_tokens=None, refine_steps=3, use_fp16=True,
        alignment=None, min_shared_anchors=50, prediction_cache=None,
        voxel_length=.1, sdf_trunc=.04, max_frames=0, frame_stride=1, frame_list=None,
        skip_fusion=False, resume=False):
    options = AlignmentOptions(**(alignment or {}))
    # Constructor validates all inference settings without loading torch.
    inference = dict(model_name=str(model), revision=revision, source_dir=moge_source,
        device=device, resolution_level=resolution_level, num_tokens=num_tokens,
        refine_steps=refine_steps, use_fp16=use_fp16)
    predictor = Moge3DepthPredictor(**inference)
    if max_frames < 0 or frame_stride < 1 or min_shared_anchors < 1:
        raise ValueError('Invalid frame selection or shared-support minimum')
    if not np.isfinite([voxel_length, sdf_trunc]).all() or min(voxel_length, sdf_trunc) <= 0:
        raise ValueError('TSDF voxel length and truncation must be positive and finite')
    output = Path(output).expanduser().resolve()
    colmap, image = Path(colmap).expanduser().resolve(), Path(image).expanduser().resolve()
    if output.exists() and any(output.iterdir()) and not resume:
        raise ValueError('Output is not empty; use a new directory or explicit --resume')
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / '.run.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise RuntimeError('Another process is using this output directory') from None
    started = time.time()
    manifest_validated = False
    previous_summary = (json.loads((output / 'summary.json').read_text())
                        if resume and (output / 'summary.json').exists() else None)
    summary = {'status': 'running', 'started_at_unix': started, 'output': str(output),
               'depth_convention': 'camera_Z', 'scale_units': 'final COLMAP scene units'}
    try:
        cameras, images, points = read_colmap_model(colmap)
        if not points:
            raise ValueError('Alignment requires final sparse points, not poses alone')
        selected = sorted(images.items(), key=lambda item: item[1]['name'])
        if frame_list is not None:
            requested = [line.split('#', 1)[0].strip()
                         for line in Path(frame_list).read_text().splitlines()
                         if line.split('#', 1)[0].strip()]
            unknown = set(requested) - {row['name'] for row in images.values()}
            if unknown:
                raise ValueError(f'Unknown full image.name in --frames: {sorted(unknown)}')
            selected = [(image_id, row) for image_id, row in selected if row['name'] in set(requested)]
        selected = selected[::frame_stride]
        if max_frames:
            selected = selected[:max_frames]
        if not selected:
            raise ValueError('No input images selected')
        selected_ids = {image_id for image_id, _ in selected}
        rgb_inputs = {}
        for image_id, row in selected:
            # Exact names and dimensions only: no legacy basename fallback/resize.
            depth_key(row['name'])
            rgb = image / row['name']
            camera = cameras[row['camera_id']]
            with Image.open(rgb) as handle:
                if handle.size != (camera['width'], camera['height']):
                    raise ValueError(f'RGB grid differs from final camera: {row["name"]}; '
                        'supply the reconstruction work images, not resized original files')
            intrinsic = camera_matrix(camera)
            _intrinsic_fov_x(intrinsic, camera['width'], camera['height'])
            rgb_inputs[row['name']] = {'path': str(rgb), 'sha256': _sha(rgb),
                'width': camera['width'], 'height': camera['height'],
                'intrinsic': intrinsic.tolist()}
        checkpoint = _checkpoint_model(model, revision)
        source = _source_identity(moge_source)
        implementation, packages = _implementation_identity(), _package_identity()
        model_files = {p.name: _sha(p) for p in sorted(colmap.iterdir())
                       if p.suffix in ('.bin', '.txt') and p.stem in
                       ('cameras', 'images', 'points3D', 'frames', 'rigs')}
        inference_identity = {'model': str(model), 'revision': revision,
            'checkpoint': str(checkpoint), 'checkpoint_sha256': _sha(checkpoint),
            'source': source, 'packages': packages, 'settings': predictor.metadata,
            'adapter_sha256': implementation['ffba/depth/moge_inference.py']}
        inference_fingerprint = _fingerprint(inference_identity)
        identity = {'colmap': str(colmap), 'model_files_sha256': model_files,
            'image': str(image), 'rgb': rgb_inputs, 'selected_names': list(rgb_inputs),
            'alignment': asdict(options), 'min_shared_anchors': min_shared_anchors,
            'inference_fingerprint': inference_fingerprint,
            'voxel_length': voxel_length, 'sdf_trunc': sdf_trunc,
            'implementation_sha256': implementation}
        run_fingerprint = _fingerprint(identity)
        manifest_path = output / 'manifest.json'
        if manifest_path.exists():
            prior_manifest = json.loads(manifest_path.read_text())
            if not resume or prior_manifest['run_fingerprint'] != run_fingerprint:
                raise RuntimeError('Resume input/config/model/implementation identity mismatch; use a new output')
        elif resume:
            raise RuntimeError('Cannot resume without an existing manifest')
        else:
            _json(manifest_path, {'run_fingerprint': run_fingerprint, 'identity': identity,
                'inference': inference_identity, 'created_at_unix': started})
        manifest_validated = True
        cache_base = (Path(prediction_cache).expanduser().resolve()
                      if prediction_cache else output / 'prediction_cache')
        cache = cache_base / inference_fingerprint
        cache.mkdir(parents=True, exist_ok=True)
        _json(cache / 'inference.json', inference_identity)
        _json(output / 'summary.json', summary)
        print(f'[MOGE] selected={len(selected)}/{len(images)}, inference={inference_fingerprint[:12]}, '
              f'output={output}', flush=True)
        anchors = build_sparse_anchor_index(cameras, images, points, options)
        records, shared_points = [], {}
        # Resolve weights once and avoid remote revision lookups per model load.
        predictor.model_name = str(checkpoint)
        predictor.revision = None
        with predictor:
            for position, (image_id, row) in enumerate(selected, 1):
                name, key = row['name'], depth_key(row['name'])
                record = _resume_frame(output, key, run_fingerprint) if resume else None
                if record is None:
                    artifact_paths = []
                    anchor = anchors[image_id]
                    reasons = preflight_anchor_reasons(anchor, options)
                    record = {'image_id': int(image_id), 'image_name': name, 'depth_key': key,
                        'status': 'rejected', 'reasons': reasons,
                        'num_candidate_anchors': len(anchor['point_ids']),
                        'occupied_cells': len(np.unique(anchor['grid_cells'])),
                        'grid_coverage': len(np.unique(anchor['grid_cells'])) / options.grid_size ** 2,
                        'run_fingerprint': run_fingerprint}
                    if not reasons:
                        begin = time.time()
                        rgb_info = rgb_inputs[name]
                        depth, prediction_record, cached, cache_depth = _prediction(cache,
                            {'image_name': name, 'rgb_sha256': rgb_info['sha256'],
                             'pixel_intrinsics': rgb_info['intrinsic'],
                             'inference_fingerprint': inference_fingerprint}, predictor,
                            rgb_info['path'], np.asarray(rgb_info['intrinsic']))
                        raw_path = output / 'raw_depth/depth_npy' / (key + '.npy')
                        _link_prediction(cache_depth, raw_path)
                        artifact_paths.append(raw_path)
                        aligned, result, diagnostics = align_depth_to_anchors(depth, anchor, options)
                        record.update(result)
                        record.update(prediction_cache_hit=cached,
                            prediction_metadata=prediction_record['metadata'],
                            inference_and_alignment_seconds=time.time() - begin)
                        diagnostic_path = output / 'anchors' / (key + '.npz')
                        diagnostic_path.parent.mkdir(parents=True, exist_ok=True)
                        np.savez_compressed(diagnostic_path, **diagnostics)
                        artifact_paths.append(diagnostic_path)
                        if aligned is not None:
                            save_depth_three_formats(aligned, key, output / 'aligned_depth')
                            for directory, extension in [('depth_npy', '.npy'),
                                                        ('depth_u16', '.png'), ('depth_vis', '.png')]:
                                artifact_paths.append(output / 'aligned_depth' / directory / (key + extension))
                    record['artifact_sha256'] = {str(p.relative_to(output)): _sha(p) for p in artifact_paths}
                    _json(output / 'frames' / (key + '.json'), record)
                records.append(record)
                if record['status'] == 'accepted':
                    with np.load(output / 'anchors' / (key + '.npz'), allow_pickle=False) as diagnostic:
                        good = diagnostic['relative_error'] <= options.max_p90_rel
                        shared_points[name] = diagnostic['point_ids'][good].tolist()
                print(f'[ALIGN] {position}/{len(selected)} {name}: {record["status"]} '
                      f'anchors={record.get("num_valid_anchors", record["num_candidate_anchors"])} '
                      f'scale={record.get("scale")} reasons={record["reasons"]}', flush=True)
        trusted, shared_counts, pruning = select_shared_support(shared_points,
            min_shared_anchors=min_shared_anchors, min_track_views=options.min_track_views)
        trusted = set(trusted)
        for record in records:
            record['alignment_status'] = record['status']
            record['shared_anchors'] = shared_counts.get(record['image_name'], 0)
            record['status'] = 'trusted' if record['image_name'] in trusted else 'skipped'
            if record['alignment_status'] == 'accepted' and record['status'] == 'skipped':
                record['reasons'] = [*record['reasons'], 'insufficient_shared_anchors']
        excluded = sorted(row['name'] for image_id, row in images.items() if row['name'] not in trusted)
        for label, names in [('trusted_frames', sorted(trusted)), ('exclude_frames', excluded)]:
            (output / (label + '.txt')).write_text(''.join(name + '\n' for name in names))
        fields_csv = ['image_id', 'image_name', 'status', 'alignment_status', 'scale',
            'num_candidate_anchors', 'num_valid_anchors', 'num_fit_anchors',
            'num_validation_anchors', 'occupied_cells', 'grid_coverage',
            'all_median_rel', 'all_p90_rel', 'validation_median_rel',
            'validation_p90_rel', 'shared_anchors', 'valid_pixels', 'reasons']
        with (output / 'per_frame_alignment.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields_csv)
            writer.writeheader()
            for row in records:
                writer.writerow({key: ';'.join(row.get(key, [])) if key == 'reasons'
                                 else row.get(key) for key in fields_csv})
        # Input/source mutation is an error, not a reason to skip a frame.
        if _implementation_identity() != implementation or _source_identity(moge_source) != source:
            raise RuntimeError('Implementation changed during execution; use a new output directory')
        if any(_sha(colmap / name) != checksum for name, checksum in model_files.items()):
            raise RuntimeError('Input COLMAP model changed during execution')
        if any(_sha(row['path']) != row['sha256'] for row in rgb_inputs.values()):
            raise RuntimeError('Input RGB changed during execution')
        summary.update(num_model_frames=len(images), num_selected=len(selected),
            num_not_selected=len(images) - len(selected_ids), num_trusted=len(trusted),
            num_skipped_selected=len(records) - len(trusted), excluded_frames=excluded,
            trusted_frames=sorted(trusted), reason_counts=dict(Counter(
                reason for row in records for reason in row['reasons'])),
            frames=records, shared_support_pruning=pruning,
            alignment=asdict(options), inference=inference_identity,
            run_fingerprint=run_fingerprint, input_and_implementation_unchanged=True,
            outputs={'aligned_depth': str(output / 'aligned_depth'),
                'raw_depth': str(output / 'raw_depth'),
                'trusted_frames': str(output / 'trusted_frames.txt'),
                'exclude_frames': str(output / 'exclude_frames.txt')})
        if not trusted:
            _json(output / 'summary.json', summary)
            raise RuntimeError('No frames passed depth alignment/admission; inspect per-frame reports')
        _json(output / 'alignment_summary.json', summary)
        mesh = output / 'mesh.ply'
        if skip_fusion:
            summary['fusion'] = {'status': 'skipped', 'reason': 'explicit_skip_fusion'}
        elif resume and mesh.exists() and (output / 'mesh.fusion.json').exists():
            # Only a prior completed run may reuse a mesh; partial exports must be retried.
            if (previous_summary and previous_summary.get('status') == 'complete'
                    and previous_summary.get('mesh_sha256') == _sha(mesh)):
                summary['fusion'] = json.loads((output / 'mesh.fusion.json').read_text())
            else:
                summary['fusion'] = fuse_depths(colmap, output / 'aligned_depth', image, mesh,
                    excluded_frames=excluded, voxel_length=voxel_length, sdf_trunc=sdf_trunc,
                    depth_min=options.depth_min, depth_max=options.depth_max,
                    min_valid_pixels=options.min_valid_pixels)
        else:
            summary['fusion'] = fuse_depths(colmap, output / 'aligned_depth', image, mesh,
                excluded_frames=excluded, voxel_length=voxel_length, sdf_trunc=sdf_trunc,
                depth_min=options.depth_min, depth_max=options.depth_max,
                min_valid_pixels=options.min_valid_pixels)
        if not skip_fusion:
            integrated = set(summary['fusion']['integrated_frames'])
            if integrated != {depth_key(name) for name in trusted}:
                raise RuntimeError('TSDF integrated-frame list differs from trusted-frame list')
            summary['outputs']['mesh'] = str(mesh)
            summary['mesh_sha256'] = _sha(mesh)
        summary.update(status='complete', elapsed_seconds=time.time() - started)
        _json(output / 'summary.json', summary)
        print(f'[DONE] trusted={len(trusted)}, skipped_selected={len(records)-len(trusted)}, '
              f'fusion={summary["fusion"]["status"]}, seconds={summary["elapsed_seconds"]:.2f}', flush=True)
        return summary
    except BaseException as exc:
        summary.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                       error_type=type(exc).__name__, error=str(exc),
                       elapsed_seconds=time.time() - started)
        if manifest_validated or previous_summary is None:
            _json(output / 'summary.json', summary)
        raise
    finally:
        predictor.close()
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--colmap', required=True, help='Final COLMAP model with sparse points')
    parser.add_argument('--image', required=True, help='Exact reconstruction work RGB grid and names')
    parser.add_argument('--output', required=True, help='New output directory')
    parser.add_argument('--model', default=DEFAULT_MOGE3_MODEL)
    parser.add_argument('--revision', default=DEFAULT_MOGE3_REVISION)
    parser.add_argument('--moge-source', default=None, help='Official MoGe-3 checkout (optional if installed)')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--resolution-level', type=int, default=9)
    parser.add_argument('--num-tokens', type=int, default=None)
    parser.add_argument('--refine-steps', type=int, default=3)
    parser.add_argument('--fp32', action='store_true', help='Disable default MoGe FP16 inference')
    parser.add_argument('--prediction-cache', default=None, help='Optional shared cache; identity checked per image')
    parser.add_argument('--voxel-length', type=float, default=.1)
    parser.add_argument('--sdf-trunc', type=float, default=.04)
    parser.add_argument('--min-shared-anchors', type=int, default=50)
    parser.add_argument('--max-frames', type=int, default=0, help='0 selects all frames')
    parser.add_argument('--frame-stride', type=int, default=1)
    parser.add_argument('--frames', dest='frame_list', default=None,
                        help='Optional file of exact full image.name values, one per line')
    parser.add_argument('--skip-fusion', action='store_true', help='Predict, align, and write admission reports only')
    parser.add_argument('--resume', action='store_true', help='Resume only identical manifest/inputs/model/code')
    defaults = AlignmentOptions()
    for field in fields(defaults):
        value = getattr(defaults, field.name)
        parser.add_argument('--' + field.name.replace('_', '-'), type=type(value), default=value)
    arguments = vars(parser.parse_args(argv))
    arguments['alignment'] = {field.name: arguments.pop(field.name) for field in fields(defaults)}
    arguments['use_fp16'] = not arguments.pop('fp32')
    summary = run_moge_depth_tsdf(**arguments)
    print(json.dumps({key: summary[key] for key in ('status', 'num_selected',
        'num_trusted', 'num_skipped_selected', 'outputs', 'elapsed_seconds')}, indent=2))


if __name__ == '__main__':
    main()
