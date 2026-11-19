"""Conservative frame admission for a coarse mesh used as depth guidance.

This checks already-corrected depth against the fixed final sparse geometry.
It does not fit another scale or change the original layering detector.
"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .colmap import depth_key, load_ff_depth, qvec2rotmat, read_colmap_model
from .projection import select_images


ADMISSION_DEFAULTS = dict(min_anchors=50, min_shared_anchors=50,
    min_track_views=3, grid_size=8, min_grid_coverage=.125,
    max_median_rel=.03, max_p90_rel=.10)


def admission_options(options):
    unknown = set(options) - set(ADMISSION_DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown fusion admission options: {sorted(unknown)}")
    result = {**ADMISSION_DEFAULTS, **options}
    if not np.isfinite(list(result.values())).all():
        raise ValueError("Fusion admission thresholds must be finite")
    for key in ('min_anchors', 'min_shared_anchors', 'min_track_views', 'grid_size'):
        if int(result[key]) != result[key] or result[key] < 1:
            raise ValueError(f"Fusion admission {key} must be a positive integer")
        result[key] = int(result[key])
    if result['min_track_views'] < 2:
        raise ValueError("Fusion admission min_track_views must be at least 2")
    if not 0 <= result['min_grid_coverage'] <= 1:
        raise ValueError("Fusion admission min_grid_coverage must be between 0 and 1")
    if not 0 <= result['max_median_rel'] <= result['max_p90_rel']:
        raise ValueError("Fusion admission requires 0 <= max_median_rel <= max_p90_rel")
    return result


def _anchors(image_id, image, camera, depth, points, depth_min, depth_max, grid_size):
    """Sample unique reciprocal tracks using the COLMAP pixel-cell convention."""
    rotation = qvec2rotmat(image['qvec'])
    translation = np.asarray(image['tvec'])
    height, width = depth.shape
    sx, sy = width / camera['width'], height / camera['height']
    seen, rows = set(), []
    for index, (xy, point_id) in enumerate(zip(image['xys'], image['point3D_ids'], strict=True)):
        point_id = int(point_id)
        point = points.get(point_id)
        if point_id in seen or point is None or not np.isfinite(xy).all():
            continue
        reciprocal = any(int(i) == image_id and int(j) == index for i, j in
                         zip(point['track_image_ids'], point['track_p2d_idx'], strict=True))
        if not reciprocal or not (0 <= xy[0] < camera['width'] and 0 <= xy[1] < camera['height']):
            continue
        u, v = int(np.floor(xy[0] * sx)), int(np.floor(xy[1] * sy))
        value = float(depth[v, u])
        z = float(rotation[2] @ point['xyz'] + translation[2])
        if not (depth_min < value < depth_max and depth_min < z < depth_max):
            continue
        gx = min(grid_size - 1, int(xy[0] * grid_size / camera['width']))
        gy = min(grid_size - 1, int(xy[1] * grid_size / camera['height']))
        rows.append((point_id, abs(value - z) / z, gy * grid_size + gx))
        seen.add(point_id)
    return rows


def run_fusion_admission(refined, depth_dir, output, *, excluded_frames=(),
                         depth_min=.05, depth_max=50., **settings):
    """Return trusted/rejected/unknown lists; only trusted frames may be fused.

    Shared support is recomputed after the original peer exclusions, rather
    than reading potentially stale observed counts from iterative detection.
    It is a fixed support diagnostic, not another recursive peer detector.
    No exclusion-percentage cap overrides these absolute admission checks.
    """
    options = admission_options(settings)
    if not np.isfinite([depth_min, depth_max]).all() or not 0 <= depth_min < depth_max:
        raise ValueError("Invalid fusion admission depth limits")
    cameras, images, points = read_colmap_model(refined)
    if not images or not points:
        raise ValueError("Fusion admission requires registered images and final sparse points")
    keys = [depth_key(im['name']) for im in images.values()]
    if len(keys) != len(set(keys)):
        raise ValueError("Fusion admission image names have duplicate depth keys")
    peer_excluded = {depth_key(im['name']) for im in select_images(images, excluded_frames)}
    records, point_members = [], defaultdict(set)
    for image_id, image in sorted(images.items(), key=lambda item: item[1]['name']):
        key = depth_key(image['name'])
        camera = cameras[image['camera_id']]
        depth = load_ff_depth(depth_dir, key, mmap_mode='r')
        missing = depth is None
        if not missing and depth.ndim != 2:
            raise ValueError(f"Fusion admission depth must be HxW: {key}")
        anchors = [] if missing else _anchors(image_id, image, camera, depth, points,
                            depth_min, depth_max, options['grid_size'])
        if key not in peer_excluded:
            for point_id, _, _ in anchors:
                point_members[point_id].add(image_id)
        residuals = [row[1] for row in anchors]
        occupied = len({row[2] for row in anchors})
        records.append(dict(image_id=int(image_id), image_name=image['name'], depth_key=key,
            missing_depth=missing, num_anchors=len(anchors),
            occupied_cells=occupied, grid_coverage=occupied / options['grid_size'] ** 2,
            median_rel=float(np.median(residuals)) if residuals else None,
            p90_rel=float(np.percentile(residuals, 90)) if residuals else None))
    shared = Counter()
    for members in point_members.values():
        if len(members) >= options['min_track_views']:
            shared.update(members)
    for row in records:
        row['shared_anchors'] = int(shared[row['image_id']])
        reject, unknown = [], []
        if row['depth_key'] in peer_excluded:
            reject.append('peer_layering')
        if row['median_rel'] is not None and row['median_rel'] > options['max_median_rel']:
            reject.append('median_rel_exceeds_limit')
        if row['p90_rel'] is not None and row['p90_rel'] > options['max_p90_rel']:
            reject.append('p90_rel_exceeds_limit')
        if row['missing_depth']:
            unknown.append('missing_depth')
        if row['num_anchors'] < options['min_anchors']:
            unknown.append('insufficient_anchors')
        if row['shared_anchors'] < options['min_shared_anchors']:
            unknown.append('insufficient_shared_anchors')
        if row['grid_coverage'] < options['min_grid_coverage']:
            unknown.append('insufficient_grid_coverage')
        row['status'] = 'rejected' if reject else ('unknown' if unknown else 'trusted')
        row['reasons'] = reject + unknown
    groups = {status: [row['depth_key'] for row in records if row['status'] == status]
              for status in ('trusted', 'rejected', 'unknown')}
    excluded = sorted(groups['rejected'] + groups['unknown'])
    output = Path(output)
    # Admission writes reports only; it must never overwrite an input model or
    # corrected depth directory, or mix results with a previous invocation.
    if output.exists() and any(output.iterdir()):
        raise ValueError("Fusion admission output must be empty; use a new directory")
    output.mkdir(parents=True, exist_ok=True)
    for label, rows in {**{f'{s}_frames': v for s, v in groups.items()},
                        'exclude_frames': excluded}.items():
        (output / f'{label}.txt').write_text(''.join(key + '\n' for key in rows))
    with (output / 'per_frame_admission.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows({**row, 'reasons': ';'.join(row['reasons'])} for row in records)
    summary = dict(params={**options, 'depth_min': depth_min, 'depth_max': depth_max},
        inputs={'refined': str(Path(refined).resolve()), 'depth': str(Path(depth_dir).resolve())},
        num_frames=len(records), **{f'num_{s}': len(v) for s, v in groups.items()},
        **{f'{s}_frames': v for s, v in groups.items()}, excluded_frames=excluded,
        peer_excluded_frames=sorted(peer_excluded), frames=records,
        reason_counts=dict(Counter(reason for row in records for reason in row['reasons'])),
        support_policy='valid reciprocal sparse tracks after original peer exclusions; fixed, not recursive',
        residual_convention='abs(corrected_camera_z - final_sparse_camera_z) / final_sparse_camera_z',
        outputs={'exclude_frames': str(output / 'exclude_frames.txt'),
                 'trusted_frames': str(output / 'trusted_frames.txt'),
                 'per_frame_admission': str(output / 'per_frame_admission.csv')})
    (output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(f"[ADMISSION] trusted={len(groups['trusted'])}, rejected={len(groups['rejected'])}, "
          f"unknown={len(groups['unknown'])}, excluded={len(excluded)}", flush=True)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refined', required=True)
    parser.add_argument('--depth', required=True, help='Already-corrected camera-Z NPY/PNG directory')
    parser.add_argument('--output', required=True, help='New directory for reports and frame lists')
    parser.add_argument('--exclude_frames', required=True, type=Path, help='Original layering_frames.txt (may be empty)')
    parser.add_argument('--depth_min', type=float, default=.05)
    parser.add_argument('--depth_max', type=float, default=50.)
    for key, value in ADMISSION_DEFAULTS.items():
        parser.add_argument('--' + key, type=type(value), default=value)
    args = vars(parser.parse_args(argv))
    args['excluded_frames'] = [line.split('#', 1)[0].strip()
        for line in args.pop('exclude_frames').read_text().splitlines()
        if line.split('#', 1)[0].strip()]
    args['depth_dir'] = args.pop('depth')
    summary = run_fusion_admission(**args)
    print(json.dumps({key: value for key, value in summary.items() if key != 'frames'}, indent=2))


if __name__ == "__main__":
    main()
