"""Read fixed BA cameras, build covisible blocks, and recover depth scales.

Block indices are positions in ``scene['frames']``, never COLMAP image IDs.
Only scalar depth factors are fitted; neither BA cameras nor image geometry is
changed. Input depth maps must cover the entire image without a crop.
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from PIL import Image

from ffba.depth.colmap import depth_key, read_colmap_model
from ffba.depth.projection import camera_matrix, world_to_camera


def load_scene(refined, image_dir, max_frames=0):
    """Load registered pinhole cameras and reciprocal sparse-Z anchors."""
    if int(max_frames) != max_frames or max_frames < 0:
        raise ValueError('max_frames must be a nonnegative integer')
    cameras, images, points = read_colmap_model(refined)
    if not points:
        raise ValueError('Global depth requires the final sparse points3D as scale anchors')
    ordered = sorted(images.items(), key=lambda item: item[1]['name'])
    if max_frames:
        ordered = ordered[:int(max_frames)]
    frames = []
    image_dir = Path(image_dir).resolve()
    for index, (image_id, image) in enumerate(ordered):
        name = image['name']
        key = depth_key(name)
        path = image_dir / name
        if not path.is_file():
            raise FileNotFoundError(f'Missing working RGB image: {path}')
        camera = cameras[image['camera_id']]
        width, height = int(camera['width']), int(camera['height'])
        with Image.open(path) as handle:
            if handle.size != (width, height):
                raise ValueError(f'RGB/COLMAP dimensions differ for {name}')
        w2c = world_to_camera(image)
        xy = np.asarray(image['xys'], dtype=np.float64)
        ids = np.asarray(image['point3D_ids'], dtype=np.int64)
        anchors, anchor_z = [], []
        for obs, (pixel, point_id) in enumerate(zip(xy, ids, strict=True)):
            point = points.get(int(point_id))
            if point is None or not np.isfinite(pixel).all():
                continue
            if not (0 <= pixel[0] < width and 0 <= pixel[1] < height):
                continue
            reciprocal = any(int(i) == image_id and int(j) == obs for i, j in
                             zip(point['track_image_ids'], point['track_p2d_idx'], strict=True))
            z = float(w2c[2, :3] @ point['xyz'] + w2c[2, 3])
            if reciprocal and np.isfinite(z) and z > 0:
                anchors.append(pixel)
                anchor_z.append(z)
        frames.append(dict(index=index, image_id=int(image_id), name=name, key=key,
                           image_path=str(path), K=camera_matrix(camera), w2c=w2c,
                           c2w=np.linalg.inv(w2c), width=width, height=height,
                           xy=xy, point_ids=ids,
                           anchor_xy=np.asarray(anchors, dtype=np.float64).reshape(-1, 2),
                           anchor_z=np.asarray(anchor_z, dtype=np.float64)))
    if not frames:
        raise ValueError('No registered frames were selected')
    if len({f['key'] for f in frames}) != len(frames):
        raise ValueError('Registered image names collide after removing their final suffix')
    return dict(frames=frames, model_dir=str(Path(refined).resolve()),
                image_dir=str(image_dir))


def _affinity(frames):
    """Combine reciprocal scene overlap, position, and optical-axis agreement."""
    count = len(frames)
    centers = np.stack([f['c2w'][:3, 3] for f in frames])
    forward = np.stack([f['c2w'][:3, 2] for f in frames])
    distance = np.linalg.norm(centers[:, None] - centers[None, :], axis=-1)
    positive = distance[distance > 1e-12]
    length = float(np.median(positive)) if positive.size else 1.
    proximity = np.exp(-distance / max(length, 1e-12))
    facing = np.clip((forward @ forward.T + 1.) * .5, 0., 1.)
    score = .20 * proximity + .10 * facing
    point_sets = [{int(p) for p in f['point_ids'] if int(p) >= 0} for f in frames]
    for i in range(count):
        for j in range(i):
            common = len(point_sets[i] & point_sets[j])
            overlap = common / max(1, min(len(point_sets[i]), len(point_sets[j])))
            score[i, j] += overlap
            score[j, i] += overlap
    np.fill_diagonal(score, -np.inf)
    return score


def make_blocks(scene, block_size=64, overlap=16):
    """Give each frame one core owner and add nearby covisible context frames."""
    if int(block_size) != block_size or int(overlap) != overlap or block_size < 2 or not 0 <= overlap < block_size:
        raise ValueError('Require block_size >= 2 and 0 <= overlap < block_size')
    frames = scene['frames']
    if not frames:
        raise ValueError('Cannot block an empty scene')
    count = len(frames)
    score = _affinity(frames)
    capacity = count if count <= block_size else int(block_size - overlap)
    remaining, blocks = set(range(count)), []
    while remaining:
        seed = min(remaining)
        core = [seed]
        remaining.remove(seed)
        while remaining and len(core) < capacity:
            candidate = min(remaining, key=lambda i: (-float(np.max(score[i, core])), i))
            core.append(candidate)
            remaining.remove(candidate)
        candidates = set(range(count)) - set(core)
        context = sorted(candidates, key=lambda i: (-float(np.max(score[i, core])), i))[:min(int(overlap), count - len(core))]
        block_id = len(blocks)
        blocks.append(dict(id=block_id, name=f'block_{block_id:03d}',
                           core=sorted(core), members=sorted(core + context)))
    for block in blocks:
        block['neighbors'] = []
        for other in blocks:
            shared = sorted(set(block['members']) & set(other['members']))
            if other['id'] != block['id'] and shared:
                block['neighbors'].append(dict(id=other['id'], shared=shared))
    return blocks


def _load_depth(raw_root, block, frame):
    name = block.get('name', f"block_{block['id']:03d}")
    path = Path(raw_root) / name / 'depth_npy' / (frame['key'] + '.npy')
    if not path.is_file():
        raise FileNotFoundError(f'Missing block depth: {path}')
    depth = np.asarray(np.load(path, allow_pickle=False), dtype=np.float32)
    if depth.ndim != 2 or min(depth.shape) < 1:
        raise ValueError(f'Block depth must be a nonempty HxW camera-Z map: {path}')
    return np.where(np.isfinite(depth) & (depth > 0), depth, 0).astype(np.float32)


def _sample(depth, xy, frame):
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    if not len(xy):
        return np.empty(0, dtype=np.float64)
    u = np.floor(xy[:, 0] * depth.shape[1] / frame['width']).astype(np.int64)
    v = np.floor(xy[:, 1] * depth.shape[0] / frame['height']).astype(np.int64)
    inside = (u >= 0) & (u < depth.shape[1]) & (v >= 0) & (v < depth.shape[0])
    values = np.zeros(len(xy), dtype=np.float64)
    values[inside] = depth[v[inside], u[inside]]
    return values


def _robust_location(values):
    values = np.asarray(values, dtype=np.float64)
    middle = float(np.median(values))
    mad = float(1.4826 * np.median(np.abs(values - middle)))
    keep = np.abs(values - middle) <= max(.02, 3. * mad)
    return float(np.median(values[keep])), mad


def _balanced_log_ratio(numerator, denominator, xy, frame, grid_size=8):
    good = np.isfinite(numerator) & np.isfinite(denominator) & (numerator > 0) & (denominator > 0)
    if not good.any():
        return None
    logs = np.log(numerator[good]) - np.log(denominator[good])
    pixels = np.asarray(xy)[good]
    gx = np.clip((pixels[:, 0] * grid_size / frame['width']).astype(int), 0, grid_size - 1)
    gy = np.clip((pixels[:, 1] * grid_size / frame['height']).astype(int), 0, grid_size - 1)
    cells = gy * grid_size + gx
    balanced = [_robust_location(logs[cells == cell])[0] for cell in np.unique(cells)]
    location, scatter = _robust_location(balanced)
    return dict(log_ratio=location, log_mad=scatter, num_samples=int(good.sum()),
                num_cells=len(balanced), grid_coverage=len(balanced) / grid_size ** 2)


def _anchor_stats(depth, frame, scale=1.):
    predicted = _sample(depth, frame['anchor_xy'], frame) * scale
    truth = frame['anchor_z']
    good = np.isfinite(truth) & (truth > 0) & (predicted > 0)
    relative = np.abs(predicted[good] - truth[good]) / truth[good]
    return dict(num_anchors=int(good.sum()),
                median_rel=float(np.median(relative)) if relative.size else None,
                p90_rel=float(np.percentile(relative, 90)) if relative.size else None)


def calibrate_blocks(scene, blocks, raw_root, output_root, *, min_anchors=8, grid_size=8):
    """Fit block log-scales jointly to BA Z and same-image overlap equations.

    Each image contributes one spatially balanced equation; dense overlap does
    not overwhelm sparse support through its larger pixel count. Components
    without any BA anchor equations fail rather than silently assuming scale 1.
    """
    frames = scene['frames']
    if not frames or not blocks or min_anchors < 1 or grid_size < 1:
        raise ValueError('Need nonempty scene/blocks and positive anchor/grid counts')
    output = Path(output_root).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError('Calibration output must be empty; use a new directory')
    block_ids = [int(block['id']) for block in blocks]
    if len(block_ids) != len(set(block_ids)):
        raise ValueError('Duplicate block IDs')
    members = defaultdict(list)
    owners = {}
    for bi, block in enumerate(blocks):
        selected = list(block['members'])
        if len(selected) != len(set(selected)) or not set(block['core']) <= set(selected):
            raise ValueError('Block members must be unique and contain its core')
        for index in selected:
            if not isinstance(index, (int, np.integer)) or not 0 <= index < len(frames):
                raise ValueError('Block member is not a scene frame index')
            members[index].append(bi)
        for index in block['core']:
            if index in owners:
                raise ValueError('Each scene frame must have exactly one core owner')
            owners[index] = bi
    if set(owners) != set(range(len(frames))):
        raise ValueError('Block cores must cover every scene frame exactly once')
    equations, anchor_records, overlap_records = [], [], []
    for bi, block in enumerate(blocks):
        for index in block['members']:
            frame = frames[index]
            depth = _load_depth(raw_root, block, frame)
            sample = _sample(depth, frame['anchor_xy'], frame)
            info = _balanced_log_ratio(frame['anchor_z'], sample, frame['anchor_xy'], frame, grid_size)
            record = dict(block_id=block['id'], frame_index=index, image_name=frame['name'],
                          **(info or dict(num_samples=0, num_cells=0, grid_coverage=0., log_ratio=None, log_mad=None)))
            record['used'] = bool(info and info['num_samples'] >= min_anchors)
            anchor_records.append(record)
            if record['used']:
                weight = 1. / (1. + (info['log_mad'] / .1) ** 2)
                equations.append(dict(i=bi, j=None, target=info['log_ratio'], weight=max(.05, weight), kind='anchor'))
    # Use the same full-image sample positions even when model grids differ.
    for index, indices in sorted(members.items()):
        if len(indices) < 2:
            continue
        frame = frames[index]
        nx, ny = min(64, frame['width']), min(64, frame['height'])
        x = (np.arange(nx) + .5) * frame['width'] / nx
        y = (np.arange(ny) + .5) * frame['height'] / ny
        xx, yy = np.meshgrid(x, y)
        xy = np.column_stack((xx.ravel(), yy.ravel()))
        depths = {bi: _sample(_load_depth(raw_root, blocks[bi], frame), xy, frame) for bi in indices}
        for position, bi in enumerate(indices):
            for bj in indices[position + 1:]:
                # s_i d_i == s_j d_j => log(s_i)-log(s_j)=log(d_j/d_i).
                info = _balanced_log_ratio(depths[bj], depths[bi], xy, frame, grid_size)
                record = dict(block_i=blocks[bi]['id'], block_j=blocks[bj]['id'],
                              frame_index=index, image_name=frame['name'],
                              **(info or dict(num_samples=0, num_cells=0, grid_coverage=0., log_ratio=None, log_mad=None)))
                record['used'] = bool(info and info['num_samples'] >= min_anchors)
                overlap_records.append(record)
                if record['used']:
                    weight = 1. / (1. + (info['log_mad'] / .1) ** 2)
                    equations.append(dict(i=bi, j=bj, target=info['log_ratio'], weight=max(.05, weight), kind='overlap'))
    neighbors = {bi: set() for bi in range(len(blocks))}
    anchored = set()
    for equation in equations:
        if equation['j'] is None:
            anchored.add(equation['i'])
        else:
            neighbors[equation['i']].add(equation['j'])
            neighbors[equation['j']].add(equation['i'])
    components, seen = [], set()
    for start in range(len(blocks)):
        if start in seen:
            continue
        component, pending = set(), [start]
        while pending:
            current = pending.pop()
            if current not in component:
                component.add(current)
                pending.extend(neighbors[current] - component)
        seen.update(component)
        if not component & anchored:
            ids = [blocks[i]['id'] for i in sorted(component)]
            raise ValueError(f'Unanchored block component {ids}: no BA sparse-Z scale and no overlap path to an anchored block')
        components.append(sorted(component))
    matrix = np.zeros((len(equations), len(blocks)), dtype=np.float64)
    targets = np.asarray([e['target'] for e in equations])
    base_weights = np.asarray([e['weight'] for e in equations])
    for row, equation in enumerate(equations):
        matrix[row, equation['i']] = 1.
        if equation['j'] is not None:
            matrix[row, equation['j']] = -1.
    weights = base_weights.copy()
    logs = np.zeros(len(blocks))
    iterations = 0
    for iterations in range(1, 21):
        root_weight = np.sqrt(weights)
        current, _, rank, _ = np.linalg.lstsq(matrix * root_weight[:, None], targets * root_weight, rcond=None)
        if rank != len(blocks):
            raise ValueError('Block-scale equations are rank deficient')
        residual = matrix @ current - targets
        sigma = max(.01, float(1.4826 * np.median(np.abs(residual - np.median(residual)))))
        weights = base_weights / np.maximum(1., np.abs(residual) / (2.5 * sigma))
        if np.max(np.abs(current - logs)) < 1e-9:
            logs = current
            break
        logs = current
    scales = np.exp(logs)
    if not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError('Invalid fitted block scale')
    for bi, block in enumerate(blocks):
        name = block.get('name', f"block_{block['id']:03d}")
        print(f"[CALIBRATE] {name} scale={float(scales[bi]):.6g}", flush=True)
    positions = {block['id']: bi for bi, block in enumerate(blocks)}
    for record in anchor_records:
        bi = positions[record['block_id']]
        record['scale'] = float(scales[bi])
        record['residual_log'] = float(logs[bi] - record['log_ratio']) if record['used'] else None
    for record in overlap_records:
        bi, bj = positions[record['block_i']], positions[record['block_j']]
        record['residual_log'] = float(logs[bi] - logs[bj] - record['log_ratio']) if record['used'] else None
    output.mkdir(parents=True, exist_ok=True)
    frame_records = []
    for index, frame in enumerate(frames):
        candidates = []
        for bi in members[index]:
            depth = _load_depth(raw_root, blocks[bi], frame)
            stats = _anchor_stats(depth, frame, float(scales[bi]))
            candidates.append(dict(bi=bi, is_core=bi == owners[index], **stats))
        core = next(c for c in candidates if c['is_core'])
        supported = [c for c in candidates if c['num_anchors'] >= min_anchors]
        best = min(supported, key=lambda c: (c['median_rel'], not c['is_core'], c['bi'])) if supported else core
        chosen = core
        if supported and (core['num_anchors'] < min_anchors or core['median_rel'] > best['median_rel'] + max(.01, .25 * best['median_rel'])):
            chosen = best
        bi = chosen['bi']
        depth = _load_depth(raw_root, blocks[bi], frame)
        raw_shape = list(depth.shape)
        original_stats = _anchor_stats(depth, frame)
        depth *= np.float32(scales[bi])
        if depth.shape != (frame['height'], frame['width']):
            depth = np.asarray(Image.fromarray(depth).resize((frame['width'], frame['height']), Image.Resampling.NEAREST), dtype=np.float32)
        path = output / 'depth_npy' / (frame['key'] + '.npy')
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, depth)
        frame_records.append(dict(frame_index=index, image_id=frame['image_id'], image_name=frame['name'],
                                  depth_key=frame['key'], core_block=blocks[owners[index]]['id'],
                                  chosen_block=blocks[bi]['id'], scale=float(scales[bi]),
                                  raw_shape=raw_shape, shape=list(depth.shape), valid_pixels=int(np.count_nonzero(depth)),
                                  raw_anchor_stats=original_stats,
                                  calibrated_anchor_stats={k: chosen[k] for k in ('num_anchors', 'median_rel', 'p90_rel')},
                                  candidates=[dict(block_id=blocks[c['bi']]['id'], **{k: c[k] for k in ('is_core', 'num_anchors', 'median_rel', 'p90_rel')}) for c in candidates]))
    block_records = [dict(id=block['id'], name=block.get('name', f"block_{block['id']:03d}"),
                          core=list(block['core']), members=list(block['members']), scale=float(scales[bi]),
                          log_scale=float(logs[bi]), has_sparse_scale=bi in anchored,
                          num_anchor_frames=sum(r['used'] and r['block_id'] == block['id'] for r in anchor_records),
                          num_overlap_frames=sum(r['used'] and block['id'] in (r['block_i'], r['block_j']) for r in overlap_records),
                          component=next(ci for ci, comp in enumerate(components) if bi in comp))
                     for bi, block in enumerate(blocks)]
    report = dict(depth_convention='camera_Z', scale_reference='final_BA_sparse_Z',
                  scale_model='one_positive_scalar_per_block', grid_policy='full_image_nearest_no_crop',
                  solver=dict(iterations=iterations, num_equations=len(equations),
                              median_abs_log_residual=float(np.median(np.abs(matrix @ logs - targets))),
                              components=[[blocks[i]['id'] for i in component] for component in components]),
                  blocks=block_records, frames=frame_records, anchors=anchor_records, overlaps=overlap_records,
                  outputs=dict(depth_dir=str(output), calibration=str(output / 'calibration.json')))
    (output / 'calibration.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


