"""Diagnose camera-Z consistency and reject only clear whole-frame offsets.

Accepted maps retain every finite positive prediction. Sparse detail errors,
missing view coverage, and strict roundtrip failures remain diagnostics. A
large, same-direction discrepancy needs broad geometric evidence to drop a
frame; missing evidence never establishes that a prediction is wrong.
"""
from __future__ import annotations

import json
from numbers import Real
from pathlib import Path

import numpy as np
from PIL import Image

from ffba.depth.colmap import depth_key


DEFAULT_OPTIONS = dict(depth_min=.05, depth_max=50., sample_long_side=160,
                       neighbors=6, min_support_views=2, min_valid_ratio=.25,
                       min_evaluated_ratio=.1, max_median_rel=.03,
                       max_p90_rel=.10, rel_threshold=.05, pixel_threshold=2.,
                       min_anchors=50, grid_size=8, min_grid_coverage=.125,
                       min_overlap_pixels=16, max_inconsistent_ratio=.5,
                       min_valid_pixels=1, gross_rel_threshold=.20,
                       gross_bad_ratio=.60, min_gross_coverage=.50,
                       pixel_reference_long_side=504)


def _options(options):
    supplied = options or {}
    unknown = set(supplied) - set(DEFAULT_OPTIONS)
    if unknown:
        raise ValueError(f'Unknown depth quality options: {sorted(unknown)}')
    result = {**DEFAULT_OPTIONS, **supplied}
    if any(isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value)
           for value in result.values()):
        raise ValueError('Depth quality options must be finite numeric values')
    for key in ('sample_long_side', 'neighbors', 'min_support_views', 'min_anchors', 'grid_size', 'min_overlap_pixels', 'min_valid_pixels', 'pixel_reference_long_side'):
        if int(result[key]) != result[key] or result[key] < 1:
            raise ValueError(f'Depth quality {key} must be a positive integer')
        result[key] = int(result[key])
    if result['min_support_views'] < 2 or result['neighbors'] < result['min_support_views']:
        raise ValueError('Dense validation requires at least two independent reference views')
    if not 0 <= result['depth_min'] < result['depth_max']:
        raise ValueError('Invalid depth quality depth range')
    for key in ('min_valid_ratio', 'min_evaluated_ratio', 'min_grid_coverage', 'gross_bad_ratio', 'min_gross_coverage'):
        if not 0 < result[key] <= 1:
            raise ValueError(f'Depth quality {key} must be in (0, 1]')
    if not 0 <= result['max_inconsistent_ratio'] <= 1:
        raise ValueError('max_inconsistent_ratio must be in [0, 1]')
    if not 0 <= result['max_median_rel'] <= result['max_p90_rel']:
        raise ValueError('Invalid median/P90 depth quality thresholds')
    if not 0 < result['rel_threshold'] < 1 or result['pixel_threshold'] <= 0:
        raise ValueError('Invalid depth/pixel consistency thresholds')
    if not 0 < result['gross_rel_threshold'] < 1:
        raise ValueError('gross_rel_threshold must be in (0, 1)')
    return result


def _camera(frame):
    k = np.asarray(frame['K'], dtype=np.float64)
    w2c = np.asarray(frame['w2c'], dtype=np.float64)
    if (k.shape != (3, 3) or w2c.shape != (4, 4) or
            not np.isfinite(k).all() or not np.isfinite(w2c).all() or
            min(k[0, 0], k[1, 1]) <= 0 or not np.allclose(k[2], [0, 0, 1]) or
            not np.allclose(w2c[3], [0, 0, 0, 1]) or
            not np.allclose(w2c[:3, :3].T @ w2c[:3, :3], np.eye(3), atol=1e-4) or
            not np.isclose(np.linalg.det(w2c[:3, :3]), 1., atol=1e-4)):
        raise ValueError(f'Invalid fixed BA camera for {frame["name"]}')
    if int(frame['width']) != frame['width'] or int(frame['height']) != frame['height'] or min(frame['width'], frame['height']) <= 0:
        raise ValueError(f'Invalid camera dimensions for {frame["name"]}')
    return k, w2c


def _depth(root, frame):
    path = Path(root) / 'depth_npy' / (frame['key'] + '.npy')
    if not path.is_file():
        raise FileNotFoundError(f'Missing depth quality input: {path}')
    depth = np.load(path, mmap_mode='r', allow_pickle=False)
    if (depth.shape != (frame['height'], frame['width']) or
            not np.issubdtype(depth.dtype, np.number) or np.issubdtype(depth.dtype, np.complexfloating)):
        raise ValueError(f'Depth must match the complete working RGB grid: {path}')
    return depth


def _grid(frame, long_side):
    width, height = frame['width'], frame['height']
    scale = min(1., long_side / max(width, height))
    nx, ny = max(1, round(width * scale)), max(1, round(height * scale))
    # A COLMAP pixel centre is array index + 0.5. Snap every sampled location
    # to the actual depth cell centre before using it as a camera ray.
    u = np.minimum(width - 1, np.floor((np.arange(nx) + .5) * width / nx).astype(int))
    v = np.minimum(height - 1, np.floor((np.arange(ny) + .5) * height / ny).astype(int))
    xx, yy = np.meshgrid(u, v)
    return np.column_stack((xx.ravel() + .5, yy.ravel() + .5)), (ny, nx)


def _sample(depth, xy):
    values = np.zeros(len(xy), dtype=np.float64)
    finite = np.isfinite(xy).all(axis=1)
    inside = finite & (xy[:, 0] >= 0) & (xy[:, 0] < depth.shape[1]) & (xy[:, 1] >= 0) & (xy[:, 1] < depth.shape[0])
    values[inside] = depth[np.floor(xy[inside, 1]).astype(int), np.floor(xy[inside, 0]).astype(int)]
    return values, inside


def _summary(values):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    return dict(median_rel=float(np.median(values)) if values.size else None,
                p90_rel=float(np.percentile(values, 90)) if values.size else None)


def _sparse(frame, depth, options):
    xy = np.asarray(frame.get('anchor_xy', []), dtype=np.float64).reshape(-1, 2)
    z = np.asarray(frame.get('anchor_z', []), dtype=np.float64)
    if z.shape != (len(xy),):
        raise ValueError(f'Anchor identity/shape mismatch: {frame["name"]}')
    d, inside = _sample(depth, xy)
    good = (inside & np.isfinite(z) & np.isfinite(d) &
            (z > options['depth_min']) & (z < options['depth_max']) & (d > 0))
    cells = set()
    for pixel in xy[good]:
        gx = min(options['grid_size'] - 1, int(pixel[0] * options['grid_size'] / frame['width']))
        gy = min(options['grid_size'] - 1, int(pixel[1] * options['grid_size'] / frame['height']))
        cells.add((gx, gy))
    coverage = len(cells) / options['grid_size'] ** 2
    statistics = _summary(np.abs(d[good] - z[good]) / z[good])
    strong = int(good.sum()) >= options['min_anchors'] and coverage >= options['min_grid_coverage']
    signed = (d[good] - z[good]) / z[good]
    median = float(np.median(signed)) if signed.size else None
    gross = {}
    for label, sign in (('near', -1), ('far', 1)):
        bad = signed * sign > options['gross_rel_threshold']
        bad_cells = set()
        for pixel in xy[good][bad]:
            gx = min(options['grid_size'] - 1, int(pixel[0] * options['grid_size'] / frame['width']))
            gy = min(options['grid_size'] - 1, int(pixel[1] * options['grid_size'] / frame['height']))
            bad_cells.add((gx, gy))
        bad_ratio = float(bad.mean()) if bad.size else 0.
        bad_coverage = len(bad_cells) / options['grid_size'] ** 2
        rejected = (strong and bad_ratio >= options['gross_bad_ratio'] and
                    bad_coverage >= options['min_gross_coverage'] and
                    median * sign > options['gross_rel_threshold'])
        gross[label] = dict(bad_ratio=bad_ratio, bad_grid_coverage=bad_coverage,
                            rejected=bool(rejected))
    return dict(num_anchors=int(good.sum()), grid_coverage=coverage,
                strong=bool(strong), median_signed_rel=median, gross=gross, **statistics)


def _neighbors(frames, source, references, count):
    frame = frames[source]
    center = np.asarray(frame['c2w'])[:3, 3]
    axis = np.asarray(frame['c2w'])[:3, 2]
    points = {int(p) for p in frame.get('point_ids', []) if int(p) >= 0}
    candidates = [i for i in references if i != source]
    distances = {i: float(np.linalg.norm(np.asarray(frames[i]['c2w'])[:3, 3] - center)) for i in candidates}
    positive = [distance for distance in distances.values() if distance > 1e-12]
    length = float(np.median(positive)) if positive else 1.
    scores = {}
    for i in candidates:
        other = frames[i]
        common = {int(p) for p in other.get('point_ids', []) if int(p) >= 0}
        overlap = len(points & common) / max(1, min(len(points), len(common)))
        direction = np.clip((float(axis @ np.asarray(other['c2w'])[:3, 2]) + 1.) * .5, 0., 1.)
        scores[i] = overlap + .2 * np.exp(-distances[i] / max(length, 1e-12)) + .1 * direction
    return sorted(candidates, key=lambda i: (-scores[i], frames[i]['name']))[:count]


def _compare(source, target, xy, source_z, source_valid, world, target_depth, options):
    """Compare one source grid with one distinct reference, including roundtrip."""
    count = len(xy)
    kt, et = _camera(target)
    ks, es = _camera(source)
    target_camera = world @ et[:3, :3].T + et[:3, 3]
    projected_z = target_camera[:, 2]
    target_xy_h = target_camera @ kt.T
    target_xy = np.divide(target_xy_h[:, :2], target_xy_h[:, 2, None],
                          out=np.full((count, 2), np.nan),
                          where=np.abs(target_xy_h[:, 2, None]) > 1e-12)
    target_z, inside = _sample(target_depth, target_xy)
    overlap = (source_valid & inside & np.isfinite(target_z) &
               (projected_z > options['depth_min']) & (projected_z < options['depth_max']) &
               (target_z > options['depth_min']) & (target_z < options['depth_max']))
    # A nearer reference surface occludes this source point. Occlusion is
    # neither an error nor affirmative support for the candidate depth.
    occluded = overlap & (target_z < projected_z * (1. - options['rel_threshold']))
    evaluated = overlap & ~occluded
    residual = np.full(count, np.nan)
    pixel_error = np.full(count, np.nan)
    model_pixel_error = np.full(count, np.nan)
    consistent = np.zeros(count, dtype=bool)
    indices = np.flatnonzero(evaluated)
    if len(indices):
        target_centres = np.floor(target_xy[indices]) + .5
        target_rays = np.column_stack((target_centres, np.ones(len(indices)))) @ np.linalg.inv(kt).T
        target_points = target_rays * target_z[indices, None]
        back_world = (target_points - et[:3, 3]) @ et[:3, :3]
        back_camera = back_world @ es[:3, :3].T + es[:3, 3]
        back_z = back_camera[:, 2]
        back_h = back_camera @ ks.T
        back_xy = np.divide(back_h[:, :2], back_h[:, 2, None],
                            out=np.full((len(indices), 2), np.nan),
                            where=np.abs(back_h[:, 2, None]) > 1e-12)
        front = np.isfinite(back_xy).all(axis=1) & (back_z > options['depth_min'])
        forward_rel = np.abs(target_z[indices] - projected_z[indices]) / np.maximum(target_z[indices], projected_z[indices])
        reverse_rel = np.abs(back_z - source_z[indices]) / np.maximum(np.maximum(back_z, source_z[indices]), 1e-12)
        error = np.maximum(forward_rel, reverse_rel)
        difference = back_xy - xy[indices]
        pixel = np.linalg.norm(difference, axis=1)
        resize = options['pixel_reference_long_side'] / max(source['width'], source['height'])
        model_scale = np.array([max(14, round(source['width'] * resize / 14) * 14) / source['width'],
                                max(14, round(source['height'] * resize / 14) * 14) / source['height']])
        model_pixel = np.linalg.norm(difference * model_scale, axis=1)
        error[~front] = 1.
        pixel[~front] = float(max(source['width'], source['height']) * 2)
        model_pixel[~front] = float(options['pixel_reference_long_side'] * 2)
        residual[indices] = error
        pixel_error[indices] = pixel
        model_pixel_error[indices] = model_pixel
        consistent[indices] = front & (error <= options['rel_threshold']) & (model_pixel <= options['pixel_threshold'])
    # Near-shift evidence: the candidate surface is in front of what reliable
    # references observe. A nearer reference is ordinary forward occlusion and
    # cannot establish a near shift; far shifts are checked in reverse below.
    positive = np.isfinite(source_z) & (source_z > 0)
    gross_overlap = (positive & inside & np.isfinite(target_z) &
                     (projected_z > 0) & (target_z > options['depth_min']) &
                     (target_z < options['depth_max']))
    gross_occluded = gross_overlap & (target_z < projected_z * (1. - options['rel_threshold']))
    gross_evaluated = gross_overlap & ~gross_occluded
    signed = np.full(count, np.nan)
    signed[gross_evaluated] = (projected_z[gross_evaluated] - target_z[gross_evaluated]) / target_z[gross_evaluated]
    usable = int(evaluated.sum()) >= options['min_overlap_pixels']
    return dict(evaluated=evaluated if usable else np.zeros(count, bool),
                consistent=consistent if usable else np.zeros(count, bool),
                residual=residual if usable else np.full(count, np.nan),
                gross_near=signed,
                record=dict(image_name=target['name'], evaluated_pixels=int(evaluated.sum()),
                            occluded_pixels=int(occluded.sum()), consistent_pixels=int(consistent.sum()),
                            usable=bool(usable), **_summary(residual),
                            pixel_units='prediction_grid',
                            median_roundtrip_pixels=float(np.nanmedian(model_pixel_error)) if np.isfinite(model_pixel_error).any() else None,
                            median_roundtrip_model_pixels=float(np.nanmedian(model_pixel_error)) if np.isfinite(model_pixel_error).any() else None,
                            median_roundtrip_working_pixels=float(np.nanmedian(pixel_error)) if np.isfinite(pixel_error).any() else None))


def _reverse_far(source, target, source_depth, target_depth, shape, options):
    """Project reliable reference surfaces into source to expose far shifts.

    Reference points hidden behind a nearer source surface are occluded, not
    contradictory. Conversely, a source surface far behind a reference point
    cannot explain the free space in front of that point. A per-cell z-buffer
    selects the nearest projected reference surface before combining views.
    """
    xy, _ = _grid(target, options['sample_long_side'])
    z, _ = _sample(target_depth, xy)
    kt, et = _camera(target)
    ks, es = _camera(source)
    valid = np.isfinite(z) & (z > options['depth_min']) & (z < options['depth_max'])
    rays = np.column_stack((xy, np.ones(len(xy)))) @ np.linalg.inv(kt).T
    world = (rays * np.where(valid, z, 0)[:, None] - et[:3, 3]) @ et[:3, :3]
    camera = world @ es[:3, :3].T + es[:3, 3]
    expected = camera[:, 2]
    homogeneous = camera @ ks.T
    projected = np.divide(homogeneous[:, :2], homogeneous[:, 2, None],
                          out=np.full((len(xy), 2), np.nan),
                          where=np.abs(homogeneous[:, 2, None]) > 1e-12)
    observed, inside = _sample(source_depth, projected)
    good = valid & inside & np.isfinite(observed) & (observed > 0) & (expected > 0)
    indices = np.flatnonzero(good)
    values = np.full(shape[0] * shape[1], np.nan)
    if len(indices):
        cells_x = np.clip((projected[indices, 0] * shape[1] / source['width']).astype(int), 0, shape[1] - 1)
        cells_y = np.clip((projected[indices, 1] * shape[0] / source['height']).astype(int), 0, shape[0] - 1)
        cells = cells_y * shape[1] + cells_x
        order = np.lexsort((expected[indices], cells))
        ordered_cells = cells[order]
        first = np.r_[True, ordered_cells[1:] != ordered_cells[:-1]]
        selected = indices[order[first]]
        selected_cells = ordered_cells[first]
        # A source foreground surface legitimately hides a reference surface.
        visible = observed[selected] >= expected[selected] * (1. - options['rel_threshold'])
        values[selected_cells[visible]] = (observed[selected[visible]] - expected[selected[visible]]) / expected[selected[visible]]
    return values


def _gross_consensus(values, direction, options):
    """Require two views, broad same-direction discrepancy, and robust bias."""
    count = values.shape[1]
    observations = np.isfinite(values).sum(axis=0)
    covered = observations >= options['min_support_views']
    median = np.full(count, np.nan)
    if covered.any():
        # With equally many agreeing and contradictory references, take the
        # central observation toward no offset. Averaging the two middle
        # values would invent a gross shift even for a tied 2-vs-2 vote.
        method = 'higher' if direction == 'near' else 'lower'
        median[covered] = np.nanquantile(values[:, covered], .5, axis=0, method=method)
    sign = -1 if direction == 'near' else 1
    votes = np.sum(values * sign > options['gross_rel_threshold'], axis=0)
    bad = covered & (votes >= options['min_support_views']) & (median * sign > options['gross_rel_threshold'])
    bad_ratio = float(bad.sum() / max(1, covered.sum()))
    evidence_coverage = float(covered.mean())
    bad_coverage = float(bad.mean())
    bias = float(np.median(median[covered])) if covered.any() else None
    rejected = (bad_coverage >= options['min_gross_coverage'] and
                bad_ratio >= options['gross_bad_ratio'] and
                bias is not None and bias * sign > options['gross_rel_threshold'])
    return dict(evidence_coverage=evidence_coverage, bad_coverage=bad_coverage,
                bad_ratio=bad_ratio, median_signed_rel=bias, rejected=bool(rejected))


def validate_depths(scene, depth_dir, output_dir, *, options=None,
                    reference_dir=None, reference_names=None, target_names=None):
    """Validate source targets against independent reliable references.

    Return full image names. Missing evidence and strict consistency failures
    are warnings, not drop decisions. Accepted maps preserve all finite
    positive input pixels. Only empty maps or broadly corroborated gross
    near/far offsets are dropped.
    Reference membership restricts support. ``target_names=None`` validates all
    scene frames; an explicit subset only requires source depth for that subset.
    This permits repairing individual targets without copying reference maps.
    """
    options = _options(options)
    frames = scene['frames']
    if not frames:
        raise ValueError('Depth quality scene is empty')
    names = [f['name'] for f in frames]
    if len(names) != len(set(names)):
        raise ValueError('Duplicate image names in depth quality scene')
    by_name = {name: i for i, name in enumerate(names)}
    if target_names is None:
        target_names = names
    target_names = list(target_names)
    if len(target_names) != len(set(target_names)) or not set(target_names) <= set(names):
        raise ValueError('Target names must be unique full scene image names')
    target_set = set(target_names)
    targets = [i for i, name in enumerate(names) if name in target_set]
    if reference_names is None:
        reference_names = names
    reference_names = list(reference_names)
    if len(reference_names) != len(set(reference_names)) or not set(reference_names) <= set(names):
        raise ValueError('Reference names must be unique full scene image names')
    references = [by_name[name] for name in reference_names]
    reference_dir = depth_dir if reference_dir is None else reference_dir
    output = Path(output_dir).resolve()
    if output == Path(depth_dir).resolve() or output == Path(reference_dir).resolve():
        raise ValueError('Depth quality output must differ from inputs')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Depth quality output must be empty; use a new directory')
    # Infrastructure errors are fatal and precede creating output artifacts.
    for index, frame in enumerate(frames):
        if frame['key'] != depth_key(frame['name']):
            raise ValueError('Depth quality image name/key identity mismatch')
        if index in targets or index in references:
            _camera(frame)
            if not np.allclose(np.asarray(frame['c2w']), np.linalg.inv(frame['w2c']), atol=1e-5):
                raise ValueError(f'Inconsistent c2w/w2c for {frame["name"]}')
        if index in targets:
            _depth(depth_dir, frame)
    for i in references:
        _depth(reference_dir, frames[i])
    output.mkdir(parents=True, exist_ok=True)
    records, accepted, dropped, unknown, diagnostic = [], [], [], [], []
    for source_index in targets:
        frame = frames[source_index]
        source_depth = _depth(depth_dir, frame)
        xy, shape = _grid(frame, options['sample_long_side'])
        source_z, _ = _sample(source_depth, xy)
        positive = np.isfinite(source_z) & (source_z > 0)
        source_valid = np.isfinite(source_z) & (source_z > options['depth_min']) & (source_z < options['depth_max'])
        k, w2c = _camera(frame)
        rays = np.column_stack((xy, np.ones(len(xy)))) @ np.linalg.inv(k).T
        camera_points = rays * np.where(positive, source_z, 0)[:, None]
        world = (camera_points - w2c[:3, 3]) @ w2c[:3, :3]
        evaluated = np.zeros(len(xy), np.int32)
        supports = np.zeros(len(xy), np.int32)
        pair_errors, neighbor_records, near_values, far_values = [], [], [], []
        chosen_neighbors = _neighbors(frames, source_index, references, options['neighbors'])
        for target_index in chosen_neighbors:
            target = frames[target_index]
            target_depth = _depth(reference_dir, target)
            comparison = _compare(frame, target, xy, source_z, source_valid, world,
                                  target_depth, options)
            evaluated += comparison['evaluated']
            supports += comparison['consistent']
            pair_errors.append(comparison['residual'])
            neighbor_records.append(comparison['record'])
            near_values.append(comparison['gross_near'])
            far_values.append(_reverse_far(frame, target, source_depth, target_depth, shape, options))
        supported = source_valid & (supports >= options['min_support_views'])
        assessable = source_valid & (evaluated >= options['min_support_views'])
        inconsistent = assessable & ~supported
        supported_ratio = float(supported.mean())
        evaluated_ratio = float(assessable.mean())
        inconsistent_ratio = float(inconsistent.sum() / max(1, assessable.sum()))
        errors = np.stack(pair_errors) if pair_errors else np.empty((0, len(xy)))
        dense = _summary(errors[:, supported])
        dense_all = _summary(errors)
        sparse = _sparse(frame, source_depth, options)
        near_stack = np.stack(near_values) if near_values else np.empty((0, len(xy)))
        far_stack = np.stack(far_values) if far_values else np.empty((0, len(xy)))
        gross = dict(near=_gross_consensus(near_stack, 'near', options),
                     far=_gross_consensus(far_stack, 'far', options))
        rejected, missing, warnings = [], [], []
        if sparse['strong']:
            if sparse['median_rel'] > options['max_median_rel']:
                warnings.append('sparse_median_rel_exceeds_limit')
            if sparse['p90_rel'] > options['max_p90_rel']:
                warnings.append('sparse_p90_rel_exceeds_limit')
        if evaluated_ratio < options['min_evaluated_ratio']:
            missing.append('insufficient_nonoccluded_multiview_evidence')
        if supported_ratio < options['min_valid_ratio']:
            missing.append('insufficient_supported_area')
        if evaluated_ratio >= options['min_evaluated_ratio'] and inconsistent_ratio > options['max_inconsistent_ratio']:
            warnings.append('dense_inconsistent_area_exceeds_limit')
        if dense['median_rel'] is not None and dense['median_rel'] > options['max_median_rel']:
            warnings.append('dense_median_rel_exceeds_limit')
        if dense['p90_rel'] is not None and dense['p90_rel'] > options['max_p90_rel']:
            warnings.append('dense_p90_rel_exceeds_limit')
        if source_valid.mean() < options['min_valid_ratio']:
            missing.append('insufficient_valid_source_depth')
        support_mask = np.asarray(Image.fromarray(supported.reshape(shape).astype(np.uint8) * 255).resize(
            (frame['width'], frame['height']), Image.Resampling.NEAREST)) > 0
        mask = np.isfinite(source_depth) & (source_depth > 0)
        support_mask &= mask
        if support_mask.mean() < options['min_valid_ratio']:
            warnings.append('insufficient_strict_support_mask_area')
        if np.count_nonzero(mask) < options['min_valid_pixels']:
            warnings.append('insufficient_fusion_pixels')
        if not mask.any():
            rejected.append('no_finite_positive_depth')
        for direction in ('near', 'far'):
            if sparse['gross'][direction]['rejected']:
                rejected.append(f'gross_sparse_{direction}_shift')
            if gross[direction]['rejected']:
                rejected.append(f'gross_dense_{direction}_shift')
        warnings.extend(missing)
        status = 'rejected' if rejected else 'accepted'
        if warnings:
            diagnostic.append(frame['name'])
        insufficient_evidence = evaluated_ratio < options['min_evaluated_ratio']
        if status == 'accepted' and insufficient_evidence:
            unknown.append(frame['name'])
        mask_path = output / 'valid_mask' / (frame['key'] + '.png')
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mask.astype(np.uint8) * 255).save(mask_path)
        support_path = output / 'diagnostic_support_mask' / (frame['key'] + '.png')
        support_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(support_mask.astype(np.uint8) * 255).save(support_path)
        if status == 'accepted':
            accepted.append(frame['name'])
            path = output / 'depth_npy' / (frame['key'] + '.npy')
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, np.where(mask, source_depth, 0).astype(np.float32))
        else:
            dropped.append(frame['name'])
        records.append(dict(image_name=frame['name'], image_id=int(frame['image_id']),
                            depth_key=frame['key'], status=status, reasons=rejected,
                            warnings=warnings,
                            evidence_status=('gross_offset_confirmed' if any(r.startswith('gross_') for r in rejected)
                                             else ('insufficient' if insufficient_evidence else 'available')),
                            sparse=sparse, dense=dense, dense_before_mask=dense_all,
                            gross_dense=gross,
                            sampled_pixels=len(xy), valid_source_ratio=float(source_valid.mean()),
                            evaluated_ratio=evaluated_ratio, supported_ratio=supported_ratio,
                            inconsistent_ratio=inconsistent_ratio, valid_mask_pixels=int(mask.sum()),
                            valid_mask_ratio=float(mask.mean()),
                            strict_support_mask_ratio=float(support_mask.mean()),
                            neighbors=neighbor_records))
    for label, rows in (('accepted_frames', accepted), ('dropped_frames', dropped),
                        ('unknown_frames', unknown), ('diagnostic_frames', diagnostic)):
        (output / (label + '.txt')).write_text(''.join(name + '\n' for name in rows))
    report = dict(policy='gross_frame_offsets_only', accepted_frames=accepted,
                  dropped_frames=dropped, unknown_frames=unknown, diagnostic_frames=diagnostic,
                  num_frames=len(targets), num_scene_frames=len(frames),
                  target_names=[frames[i]['name'] for i in targets],
                  num_accepted=len(accepted), num_dropped=len(dropped),
                  reference_names=reference_names, options=options, frames=records,
                  conventions=dict(depth='camera_Z_in_final_BA_scene_units', pixel_center=.5,
                                   occlusion='nearer_reference_is_occluded_not_error_or_support',
                                   valid_mask='all_finite_positive_input_pixels; no_range_or_support_clipping',
                                   support='diagnostic_only_depth_and_pixel_roundtrip_in_distinct_reference_frames',
                                   unknown_policy='diagnostic_only; insufficient_evidence_frames_are_retained',
                                   pixel_threshold_units='prediction_grid_pixels_at_pixel_reference_long_side',
                                   sampling='fixed_full_image_grid_for_diagnostics_and_gross_consensus'),
                  outputs=dict(depth_dir=str(output), valid_mask=str(output / 'valid_mask'),
                               accepted_frames=str(output / 'accepted_frames.txt'),
                               dropped_frames=str(output / 'dropped_frames.txt'),
                               unknown_frames=str(output / 'unknown_frames.txt'),
                               diagnostic_frames=str(output / 'diagnostic_frames.txt'),
                               diagnostic_support_mask=str(output / 'diagnostic_support_mask'),
                               report=str(output / 'validation.json')))
    (output / 'validation.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report
