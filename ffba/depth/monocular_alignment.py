"""Conservative per-image monocular camera-Z alignment to final sparse tracks.

This experiment helper does not change poses or intrinsics. Independent
monocular predictions receive independent positive scales; an unsupported
image is rejected rather than borrowing another image's scale.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from numbers import Integral

import numpy as np

from .colmap import qvec2rotmat
from .projection import camera_matrix


@dataclass(frozen=True)
class AlignmentOptions:
    min_anchors: int = 50
    min_track_views: int = 3
    max_reprojection_error: float = 4.
    grid_size: int = 8
    min_grid_coverage: float = .125
    max_median_rel: float = .03
    max_p90_rel: float = .10
    validation_fraction: float = .20
    min_validation_anchors: int = 10
    depth_min: float = .05
    depth_max: float = 50.
    min_valid_pixels: int = 1000
    seed: int = 42

    def __post_init__(self):
        for name in ('min_anchors', 'min_track_views', 'grid_size',
                     'min_validation_anchors', 'min_valid_pixels', 'seed'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise ValueError(f'{name} must be an integer')
            if value < (0 if name == 'seed' else 1):
                raise ValueError(f'Invalid {name}')
        if self.min_track_views < 2:
            raise ValueError('min_track_views must be at least two')
        numeric = [self.max_reprojection_error, self.min_grid_coverage,
                   self.max_median_rel, self.max_p90_rel,
                   self.validation_fraction, self.depth_min, self.depth_max]
        if not np.isfinite(numeric).all():
            raise ValueError('Alignment thresholds must be finite')
        if self.max_reprojection_error < 0:
            raise ValueError('max_reprojection_error must be nonnegative')
        if not 0 <= self.min_grid_coverage <= 1:
            raise ValueError('min_grid_coverage must be between zero and one')
        if not 0 <= self.max_median_rel <= self.max_p90_rel:
            raise ValueError('Require 0 <= max_median_rel <= max_p90_rel')
        if not 0 < self.validation_fraction < 1:
            raise ValueError('validation_fraction must be between zero and one')
        if not 0 <= self.depth_min < self.depth_max:
            raise ValueError('Require 0 <= depth_min < depth_max')


def build_sparse_anchor_index(cameras, images, points, options):
    """Index unique reciprocal multi-view points at their final projections.

    Several keypoints in one image may name the same 3D point. They count as
    one anchor and one supporting view. The best reciprocal keypoint controls
    the reprojection gate; depth sampling uses the final geometric projection.
    """
    by_image = defaultdict(list)
    for point_id, point in points.items():
        xyz = np.asarray(point['xyz'], dtype=np.float64)
        if xyz.shape != (3,) or not np.isfinite(xyz).all():
            continue
        reciprocal = defaultdict(set)
        for image_id, point2d in zip(point['track_image_ids'],
                                     point['track_p2d_idx'], strict=True):
            image_id, point2d = int(image_id), int(point2d)
            image = images.get(image_id)
            if image is None or not 0 <= point2d < len(image['point3D_ids']):
                continue
            if int(image['point3D_ids'][point2d]) != int(point_id):
                continue
            xy = np.asarray(image['xys'][point2d], dtype=np.float64)
            camera = cameras[image['camera_id']]
            if (xy.shape != (2,) or not np.isfinite(xy).all()
                    or not 0 <= xy[0] < camera['width']
                    or not 0 <= xy[1] < camera['height']):
                continue
            reciprocal[image_id].add(point2d)
        if len(reciprocal) < options.min_track_views:
            continue
        for image_id, indices in reciprocal.items():
            by_image[image_id].append((int(point_id), xyz, sorted(indices)))

    result = {}
    for image_id, image in images.items():
        camera = cameras[image['camera_id']]
        k = camera_matrix(camera)
        width, height = int(camera['width']), int(camera['height'])
        rotation = qvec2rotmat(image['qvec'])
        translation = np.asarray(image['tvec'], dtype=np.float64)
        if translation.shape != (3,) or not np.isfinite(translation).all():
            raise ValueError(f'Invalid final pose for {image["name"]}')
        candidates = by_image[image_id]
        rows = []
        for point_id, xyz, indices in candidates:
            camera_xyz = rotation @ xyz + translation
            z = float(camera_xyz[2])
            if not options.depth_min < z < options.depth_max:
                continue
            projected = k @ camera_xyz
            uv = projected[:2] / projected[2]
            if (not np.isfinite(uv).all() or not 0 <= uv[0] < width
                    or not 0 <= uv[1] < height):
                continue
            observed = np.asarray(image['xys'], dtype=np.float64)[indices]
            error = float(np.linalg.norm(observed - uv, axis=1).min())
            if error > options.max_reprojection_error:
                continue
            gx, gy = np.floor(uv * options.grid_size / [width, height]).astype(int)
            rows.append((point_id, uv, z, gy * options.grid_size + gx, error))
        rows.sort(key=lambda row: row[0])
        result[image_id] = {
            'image_id': int(image_id), 'image_name': image['name'],
            'width': width, 'height': height,
            'point_ids': np.asarray([row[0] for row in rows], dtype=np.int64),
            'uv': np.asarray([row[1] for row in rows], dtype=np.float64).reshape(-1, 2),
            'target_z': np.asarray([row[2] for row in rows], dtype=np.float64),
            'grid_cells': np.asarray([row[3] for row in rows], dtype=np.int64),
            'reprojection_error': np.asarray([row[4] for row in rows], dtype=np.float64),
            'num_candidate_points': len(candidates),
        }
    return result


def preflight_anchor_reasons(anchors, options):
    """Return absolute sparse-support failures before monocular inference."""
    reasons = []
    if len(anchors['point_ids']) < options.min_anchors:
        reasons.append('insufficient_sparse_anchors')
    coverage = len(np.unique(anchors['grid_cells'])) / options.grid_size ** 2
    if coverage < options.min_grid_coverage:
        reasons.append('insufficient_sparse_grid_coverage')
    return reasons


def _validation_mask(point_ids, fraction, minimum, seed):
    """Rank stable 64-bit point-ID hashes, independent of array ordering."""
    ids = np.asarray(point_ids, dtype=np.int64)
    count = max(int(minimum), int(np.ceil(len(ids) * fraction)))
    if count >= len(ids):
        return None
    value = ids.astype(np.uint64) ^ np.uint64(int(seed) % (1 << 64))
    value = value + np.uint64(0x9E3779B97F4A7C15)
    value = (value ^ (value >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    value = (value ^ (value >> 27)) * np.uint64(0x94D049BB133111EB)
    value ^= value >> 31
    order = np.lexsort((ids, value))
    mask = np.zeros(len(ids), dtype=bool)
    mask[order[:count]] = True
    return mask


def _residual_stats(values):
    if not len(values):
        return None, None
    return float(np.median(values)), float(np.percentile(values, 90))


def align_depth_to_anchors(depth, anchors, options):
    """Return (accepted dense depth or None, JSON-safe record, diagnostics).

    A scale is fitted on a deterministic point-ID split; both the full set and
    the held-out set must pass. Raw depth has no scene-unit range restriction.
    No outlier trimming can hide poor residuals in the admission statistics.
    """
    depth = np.asarray(depth)
    expected = (int(anchors['height']), int(anchors['width']))
    if depth.shape != expected or not np.issubdtype(depth.dtype, np.number):
        raise ValueError(f'Monocular depth must be a numeric HxW array on the camera grid {expected}')
    ids = np.asarray(anchors['point_ids'], dtype=np.int64)
    uv = np.asarray(anchors['uv'], dtype=np.float64)
    target = np.asarray(anchors['target_z'], dtype=np.float64)
    cells = np.asarray(anchors['grid_cells'], dtype=np.int64)
    if (uv.shape != (len(ids), 2) or target.shape != ids.shape
            or cells.shape != ids.shape or len(np.unique(ids)) != len(ids)):
        raise ValueError('Sparse anchors must have matching arrays and unique point IDs')
    if (not np.isfinite(uv).all() or not np.isfinite(target).all()
            or np.any(target <= options.depth_min) or np.any(target >= options.depth_max)
            or np.any(uv < 0) or np.any(uv[:, 0] >= expected[1])
            or np.any(uv[:, 1] >= expected[0])):
        raise ValueError('Sparse anchors are outside their final camera grid or depth range')
    pixel = np.floor(uv).astype(np.int64)
    sampled = depth[pixel[:, 1], pixel[:, 0]].astype(np.float64)
    valid = np.isfinite(sampled) & (sampled > 0)
    ids, sampled, target, cells = ids[valid], sampled[valid], target[valid], cells[valid]
    occupied = len(np.unique(cells))
    record = {
        'status': 'rejected', 'reasons': preflight_anchor_reasons(anchors, options),
        'scale': None, 'num_anchors': len(anchors['point_ids']),
        'num_valid_anchors': len(ids), 'num_invalid_anchor_depths': int((~valid).sum()),
        'num_fit_anchors': 0, 'num_validation_anchors': 0,
        'occupied_cells': occupied, 'grid_coverage': occupied / options.grid_size ** 2,
        'all_median_rel': None, 'all_p90_rel': None,
        'validation_median_rel': None, 'validation_p90_rel': None,
        'valid_pixels': 0,
    }
    diagnostics = {
        'point_ids': ids, 'raw_depth': sampled, 'target_z': target,
        'relative_error': np.full(len(ids), np.nan, dtype=np.float64),
        'is_validation': np.zeros(len(ids), dtype=bool),
    }
    if len(ids) < options.min_anchors:
        record['reasons'].append('insufficient_valid_anchors')
    if record['grid_coverage'] < options.min_grid_coverage:
        record['reasons'].append('insufficient_valid_grid_coverage')
    if len(ids) < options.min_anchors:
        return None, record, diagnostics
    validation = _validation_mask(ids, options.validation_fraction,
                                  options.min_validation_anchors, options.seed)
    if validation is None:
        record['reasons'].append('insufficient_fit_and_validation_anchors')
        return None, record, diagnostics
    diagnostics['is_validation'] = validation
    record['num_validation_anchors'] = int(validation.sum())
    record['num_fit_anchors'] = int((~validation).sum())
    log_scale = float(np.median(np.log(target[~validation]) - np.log(sampled[~validation])))
    with np.errstate(over='ignore', invalid='ignore'):
        scale = float(np.exp(log_scale))
    if not np.isfinite(scale) or scale <= 0:
        record['reasons'].append('invalid_fitted_scale')
        return None, record, diagnostics
    record['scale'] = scale
    with np.errstate(over='ignore', invalid='ignore'):
        relative = np.abs(sampled * scale - target) / target
    diagnostics['relative_error'] = relative
    for prefix, values in (('all', relative), ('validation', relative[validation])):
        median, p90 = _residual_stats(values)
        # Finite JSON statistics are guaranteed even for extreme numeric inputs.
        if not np.isfinite([median, p90]).all():
            record['reasons'].append(f'{prefix}_nonfinite_residual')
            continue
        record[f'{prefix}_median_rel'], record[f'{prefix}_p90_rel'] = median, p90
        if median > options.max_median_rel:
            record['reasons'].append(f'{prefix}_median_rel_exceeds_limit')
        if p90 > options.max_p90_rel:
            record['reasons'].append(f'{prefix}_p90_rel_exceeds_limit')
    raw_valid = np.isfinite(depth) & (depth > 0)
    with np.errstate(over='ignore', invalid='ignore'):
        scaled = depth.astype(np.float64) * scale
    dense_valid = (raw_valid & np.isfinite(scaled)
                   & (scaled > options.depth_min) & (scaled < options.depth_max))
    record['valid_pixels'] = int(dense_valid.sum())
    if record['valid_pixels'] < options.min_valid_pixels:
        record['reasons'].append('insufficient_valid_depth_pixels')
    record['reasons'] = list(dict.fromkeys(record['reasons']))
    if record['reasons']:
        return None, record, diagnostics
    record['status'] = 'accepted'
    return np.where(dense_valid, scaled, 0).astype(np.float32), record, diagnostics
