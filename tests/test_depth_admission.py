"""Coarse-mesh admission uses real frame identity and positive evidence."""

import csv
import json

import numpy as np
import pytest

from ffba.depth.admission import run_fusion_admission
from ffba.depth.colmap import depth_key
from ffba.depth.layering import run_layer_detection


def _scene(tmp_path, *, count=3, clustered=False, duplicates=False, pixel_offset=8.75,
           thin_band=False):
    model, depths = tmp_path / 'model', tmp_path / 'depth'
    model.mkdir()
    (model / 'cameras.txt').write_text('17 PINHOLE 128 128 64 64 64 64\n')
    positions = np.linspace(2.75, 9.75, 8) if clustered else np.arange(8) * 16 + pixel_offset
    y_positions = np.linspace(2.75, 9.75, 8) if thin_band else positions
    xy0 = np.asarray([(u, v) for v in y_positions for u in positions])
    xyz = np.column_stack(((xy0 - 64) * (4 / 64), np.full(len(xy0), 4.)))
    point_ids = [9_007_199_254_741_001 + i for i in range(len(xyz))]
    image_ids = [3_000_000_007, 7, 103, 41, 99, 15, 211, 66, 31, 120][:count]
    rows, metadata = [], []
    for index, iid in enumerate(image_ids):
        name = f'camera{index}/same frame.png'
        key = depth_key(name)
        centre_x = index * .01
        xy = xy0 - [centre_x * 16, 0]
        observations = list(zip(xy, point_ids, strict=True))
        if duplicates:
            observations *= 2
        rows += [f'{iid} 1 0 0 0 {-centre_x:.17g} 0 0 17 {name}',
                 ' '.join(f'{u:.17g} {v:.17g} {pid}' for (u, v), pid in observations)]
        path = depths / 'depth_npy' / (key + '.npy')
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, np.full((128, 128), 4., np.float32))
        metadata.append({'image_id': iid, 'image_name': name, 'depth_key': key, 'path': path, 'xys': xy})
    (model / 'images.txt').write_text('\n'.join(rows) + '\n')
    point_lines = []
    for index, (pid, (x, y, z)) in enumerate(zip(point_ids, xyz, strict=True)):
        track = [(iid, index) for iid in image_ids]
        if duplicates:
            track += [(iid, index + len(point_ids)) for iid in image_ids]
        point_lines.append(f'{pid} {x:.17g} {y:.17g} {z:.17g} 100 100 100 0 '
                           + ' '.join(f'{iid} {p2d}' for iid, p2d in track))
    (model / 'points3D.txt').write_text('\n'.join(point_lines) + '\n')
    return model, depths, metadata


def _admit(model, depths, output, **options):
    settings = dict(min_anchors=32, min_shared_anchors=32, min_track_views=3,
                    grid_size=8, min_grid_coverage=.25, max_median_rel=.03,
                    max_p90_rel=.10, depth_min=.05, depth_max=50.)
    settings.update(options)
    return run_fusion_admission(model, depths, output, **settings)


def _rows(report):
    return {row['depth_key']: row for row in report['frames']}


def _save_anchor_depths(frame, values, *, shape=(128, 128), background=4.):
    depth = np.full(shape, background, np.float32)
    scale = np.asarray([shape[1] / 128, shape[0] / 128])
    cells = np.floor(frame['xys'] * scale).astype(int)
    depth[cells[:, 1], cells[:, 0]] = np.broadcast_to(values, len(cells))
    np.save(frame['path'], depth)


def test_trusted_requires_real_id_name_shared_support_and_spread(tmp_path):
    model, depths, frames = _scene(tmp_path)
    original = {str(path): path.read_bytes() for path in (*model.iterdir(), *depths.rglob('*.npy'))}
    output = tmp_path / 'admission'
    report = _admit(model, depths, output)
    assert (report['num_trusted'], report['num_rejected'], report['num_unknown']) == (3, 0, 0)
    assert set(report['trusted_frames']) == {frame['depth_key'] for frame in frames}
    assert report['excluded_frames'] == []
    by_key = _rows(report)
    for frame in frames:
        row = by_key[frame['depth_key']]
        assert row['image_id'] == frame['image_id'] and row['image_name'] == frame['image_name']
        assert row['status'] == 'trusted'
        assert row['num_anchors'] == row['shared_anchors'] == 64
        assert row['grid_coverage'] == pytest.approx(1.)
        assert row['median_rel'] == row['p90_rel'] == pytest.approx(0., abs=1e-12)
    saved = json.loads((output / 'summary.json').read_text())
    assert saved['trusted_frames'] == report['trusted_frames']
    assert set((output / 'trusted_frames.txt').read_text().splitlines()) == set(report['trusted_frames'])
    assert (output / 'exclude_frames.txt').read_text() == ''
    rows = list(csv.DictReader((output / 'per_frame_admission.csv').open()))
    assert {row['depth_key'] for row in rows} == set(by_key)
    assert {int(row['image_id']) for row in rows} == {frame['image_id'] for frame in frames}
    assert {str(path): path.read_bytes() for path in (*model.iterdir(), *depths.rglob('*.npy'))} == original


def test_enough_anchors_in_one_image_region_are_unknown_not_trusted(tmp_path):
    model, depths, frames = _scene(tmp_path, clustered=True)
    report = _admit(model, depths, tmp_path / 'admission')
    assert report['num_trusted'] == 0 and report['num_unknown'] == 3
    assert set(report['excluded_frames']) == set(report['unknown_frames'])
    for row in report['frames']:
        assert row['num_anchors'] == row['shared_anchors'] == 64
        assert row['grid_coverage'] == pytest.approx(1 / 64)
        assert row['median_rel'] == row['p90_rel'] == pytest.approx(0., abs=1e-12)
        assert row['status'] == 'unknown' and row['reasons']


def test_default_admits_eight_covered_cells_with_strong_support(tmp_path):
    model, depths, _ = _scene(tmp_path, thin_band=True)
    # 64 distinct anchors spread across eight cells satisfy the selected
    # coverage default; the former 16-cell policy still remains configurable.
    report = run_fusion_admission(model, depths, tmp_path / 'default')
    assert report['num_trusted'] == 3
    assert all(row['num_anchors'] == row['shared_anchors'] == 64
               and row['occupied_cells'] == 8 for row in report['frames'])
    strict = run_fusion_admission(model, depths, tmp_path / 'strict', min_grid_coverage=.25)
    assert strict['num_trusted'] == 0 and strict['num_unknown'] == 3


def test_absolute_scale_error_is_rejected_without_refitting_it_away(tmp_path):
    model, depths, frames = _scene(tmp_path)
    _save_anchor_depths(frames[0], 4.8)
    report = _admit(model, depths, tmp_path / 'admission')
    row = _rows(report)[frames[0]['depth_key']]
    assert row['status'] == 'rejected'
    assert row['median_rel'] == row['p90_rel'] == pytest.approx(.2, abs=1e-6)
    assert frames[0]['depth_key'] in report['rejected_frames']
    assert frames[0]['depth_key'] in report['excluded_frames']
    assert row['reasons']


def test_p90_rejects_a_bad_tail_even_with_perfect_median(tmp_path):
    model, depths, frames = _scene(tmp_path)
    values = np.full(64, 4.); values[-16:] = 5.2
    _save_anchor_depths(frames[1], values)
    row = _rows(_admit(model, depths, tmp_path / 'admission'))[frames[1]['depth_key']]
    assert row['median_rel'] == pytest.approx(0., abs=1e-12)
    assert row['p90_rel'] == pytest.approx(.3, abs=1e-6)
    assert row['status'] == 'rejected' and row['reasons']


def test_bad_residual_is_rejected_even_when_support_is_insufficient(tmp_path):
    model, depths, frames = _scene(tmp_path)
    _save_anchor_depths(frames[0], np.r_[np.full(8, 6.), np.zeros(56)], background=0.)
    row = _rows(_admit(model, depths, tmp_path / 'admission'))[frames[0]['depth_key']]
    assert row['num_anchors'] == 8
    assert row['median_rel'] == pytest.approx(.5)
    assert row['status'] == 'rejected'


def test_missing_depth_and_too_few_valid_anchors_are_unknown_and_excluded(tmp_path):
    model, depths, frames = _scene(tmp_path, count=4)
    frames[0]['path'].unlink()
    _save_anchor_depths(frames[1], np.r_[np.full(8, 4.), np.zeros(56)], background=0.)
    report = _admit(model, depths, tmp_path / 'admission', min_shared_anchors=1)
    rows = _rows(report)
    assert rows[frames[0]['depth_key']]['status'] == 'unknown'
    assert rows[frames[0]['depth_key']]['num_anchors'] == 0
    assert rows[frames[1]['depth_key']]['status'] == 'unknown'
    assert rows[frames[1]['depth_key']]['num_anchors'] == 8
    assert {frame['depth_key'] for frame in frames[:2]} <= set(report['excluded_frames'])


def test_duplicate_observations_do_not_create_anchors_or_shared_views(tmp_path):
    model, depths, _ = _scene(tmp_path, count=2, duplicates=True)
    report = _admit(model, depths, tmp_path / 'admission')
    assert report['num_trusted'] == 0 and report['num_unknown'] == 2
    for row in report['frames']:
        assert row['num_anchors'] == 64  # 128 observations refer to 64 unique points.
        assert row['shared_anchors'] == 0  # Repeated observations are still only two views.


def test_peer_rejections_are_preserved_and_shared_support_is_recomputed(tmp_path):
    model, depths, frames = _scene(tmp_path, count=4)
    # All depths have perfect residuals. Removing two peer-flagged views leaves
    # only two observing frames per point, below the three-view requirement.
    peer = [frame['depth_key'] for frame in frames[:2]]
    report = _admit(model, depths, tmp_path / 'admission', excluded_frames=peer)
    assert set(report['rejected_frames']) == set(peer)
    assert set(report['unknown_frames']) == {frame['depth_key'] for frame in frames[2:]}
    assert report['num_trusted'] == 0 and set(report['excluded_frames']) == {frame['depth_key'] for frame in frames}
    for frame in frames[2:]:
        row = _rows(report)[frame['depth_key']]
        assert row['num_anchors'] == 64 and row['shared_anchors'] == 0


def test_peer_flag_overrides_missing_support_instead_of_becoming_unknown(tmp_path):
    model, depths, frames = _scene(tmp_path, count=4)
    frames[0]['path'].unlink()
    report = _admit(model, depths, tmp_path / 'admission', excluded_frames=[frames[0]['depth_key']])
    row = _rows(report)[frames[0]['depth_key']]
    assert row['status'] == 'rejected'
    assert frames[0]['depth_key'] in report['rejected_frames']
    assert frames[0]['depth_key'] not in report['unknown_frames']
    assert set(report['trusted_frames']) == {frame['depth_key'] for frame in frames[1:]}


def test_sampling_uses_floor_cells_with_a_lower_resolution_depth_grid(tmp_path):
    # 9.75/2=4.875 selects cell4; a rounding sampler would take the wrong cell5.
    model, depths, frames = _scene(tmp_path, pixel_offset=9.75)
    for frame in frames:
        _save_anchor_depths(frame, 4., shape=(64, 64), background=8.)
    report = _admit(model, depths, tmp_path / 'admission')
    assert report['num_trusted'] == 3
    assert all(row['num_anchors'] == 64 and row['median_rel'] == pytest.approx(0.) for row in report['frames'])


def test_peer_safety_cap_never_promotes_an_absolute_failure_to_trusted(tmp_path):
    model, depths, frames = _scene(tmp_path, count=10)
    _save_anchor_depths(frames[3], 6.)
    peer = run_layer_detection(model, depths, tmp_path / 'peer', max_frac=0., min_observed=8)
    assert peer['stop_reason'] == 'safety_cap_max_frac' and peer['untrusted_frames'] == []
    report = _admit(model, depths, tmp_path / 'admission', excluded_frames=peer['untrusted_frames'])
    assert _rows(report)[frames[3]['depth_key']]['status'] == 'rejected'
    assert frames[3]['depth_key'] in report['excluded_frames']


def test_absolute_failures_are_not_capped_to_the_legacy_peer_fraction(tmp_path):
    model, depths, frames = _scene(tmp_path, count=6)
    for frame in frames[:3]:
        _save_anchor_depths(frame, 5.)
    report = _admit(model, depths, tmp_path / 'admission')
    assert report['num_rejected'] == 3  # Half the sequence, independent of peer max_frac=.15.
    assert set(report['rejected_frames']) == {frame['depth_key'] for frame in frames[:3]}


def test_bidirectional_tracks_are_required_for_sparse_support(tmp_path):
    model, depths, frames = _scene(tmp_path)
    # The image still names every point, but none of the points has a matching
    # backlink to this image. It cannot borrow their support by array position.
    lines = (model / 'points3D.txt').read_text().splitlines()
    rewritten = []
    for line in lines:
        cells = line.split(); track = np.asarray(cells[8:], dtype=np.int64).reshape(-1, 2)
        keep = track[:, 0] != frames[0]['image_id']
        rewritten.append(' '.join(cells[:8] + [str(value) for value in track[keep].ravel()]))
    (model / 'points3D.txt').write_text('\n'.join(rewritten) + '\n')
    report = _admit(model, depths, tmp_path / 'admission', min_shared_anchors=1)
    row = _rows(report)[frames[0]['depth_key']]
    assert row['num_anchors'] == 0 and row['status'] == 'unknown'
    assert frames[0]['depth_key'] in report['excluded_frames']
