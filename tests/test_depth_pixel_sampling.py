"""COLMAP pixel centres select the same depth cells across resize levels."""

import csv
import json

import numpy as np
import pytest

from ffba.depth.colmap import depth_key
from ffba.depth.correct import run_correction
from ffba.depth.correction import collect_frame_anchors
from ffba.depth.layering import build_detector_cache, build_point_obs


IDS = (3_000_000_007, 7, 103, 41)
VALID_XY = np.array([
    [.5, .5], [2.5, .5], [3.5, 2.5], [4.5, .5], [7.9, 3.5],
    [.5, 4.5], [3.5, 7.9], [4.5, 4.5], [7.9, 7.9],
])
INVALID_XY = np.array([
    [-.1, .5], [.5, -.1], [8., .5], [.5, 8.], [np.nan, .5], [.5, np.inf],
])
EXPECTED_DEPTH = np.array([2., 2., 2., 4., 4., 8., 8., 16., 16.])
K = np.array([[8., 0, 4.], [0, 8., 4.], [0, 0, 1.]])


def _scene(*, bad=False):
    xy = np.concatenate([VALID_XY, INVALID_XY])
    pids = np.arange(9_007_199_254_741_001, 9_007_199_254_741_001 + len(xy), dtype=np.int64)
    cameras = {17: dict(model='PINHOLE', width=8, height=8, params=np.array([8., 8., 4., 4.]))}
    images, depths = {}, {}
    for index, image_id in enumerate(IDS):
        name = f'camera{index}/same frame.png'
        images[image_id] = dict(name=name, camera_id=17, qvec=np.array([1., 0, 0, 0]),
                               tvec=np.zeros(3), xys=xy.copy(), point3D_ids=pids.copy())
        depth = np.array([[2., 4.], [8., 16.]], dtype=np.float32)
        if bad and image_id == IDS[-1]:
            depth *= np.array([[1.35, .65], [.65, 1.35]], dtype=np.float32)
        depths[depth_key(name)] = depth
    points = {}
    for index, point_id in enumerate(pids):
        xyz = (np.linalg.inv(K) @ np.r_[xy[index], 1.]) * EXPECTED_DEPTH[index] if index < len(VALID_XY) else np.array([0., 0., 2.])
        points[int(point_id)] = dict(xyz=xyz, track_image_ids=np.asarray(IDS, dtype=np.uint32),
                                     track_p2d_idx=np.full(len(IDS), index, dtype=np.uint32))
    return cameras, images, points, depths


def _scaled(depths, factor):
    return {key: np.repeat(np.repeat(depth, factor, axis=0), factor, axis=1)
            for key, depth in depths.items()}


def _write_scene(root, cameras, images, points, depths):
    model, folder = root / 'model', root / 'depth'
    model.mkdir(parents=True)
    (model / 'cameras.txt').write_text('17 PINHOLE 8 8 8 8 4 4\n')
    rows = []
    for image_id, image in images.items():
        rows += [f"{image_id} 1 0 0 0 0 0 0 17 {image['name']}",
                 ' '.join(f'{x:.17g} {y:.17g} {pid}' for (x, y), pid in
                          zip(image['xys'], image['point3D_ids'], strict=True))]
        path = folder / 'depth_npy' / (depth_key(image['name']) + '.npy')
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, depths[depth_key(image['name'])])
    (model / 'images.txt').write_text('\n'.join(rows) + '\n')
    rows = []
    for pid, point in points.items():
        x, y, z = point['xyz']
        track = ' '.join(f'{iid} {index}' for iid, index in
                         zip(point['track_image_ids'], point['track_p2d_idx'], strict=True))
        rows.append(f'{pid} {x:.17g} {y:.17g} {z:.17g} 255 255 255 0 {track}')
    (model / 'points3D.txt').write_text('\n'.join(rows) + '\n')
    return model, folder


@pytest.mark.parametrize('factor', [1, 4])
def test_anchors_sample_pixel_cells_and_keep_right_bottom_edges(factor):
    cameras, images, points, depths = _scene()
    scaled = _scaled(depths, factor)
    for image in images.values():
        sampled, z = collect_frame_anchors(image, cameras[17], scaled[depth_key(image['name'])], points, .05, 50.)
        # Explicit expected cells catch rounding into a neighbour, dropping 7.9,
        # and admitting negative coordinates into the first array pixel.
        np.testing.assert_array_equal(sampled, EXPECTED_DEPTH)
        np.testing.assert_array_equal(z, EXPECTED_DEPTH)


def test_layering_unprojection_preserves_continuous_xy_and_noncontinuous_ids():
    cameras, images, points, depths = _scene()
    expected_world = np.asarray([point['xyz'] for point in list(points.values())[:len(VALID_XY)]])
    results = []
    for factor in (1, 4):
        scaled = _scaled(depths, factor)
        cache = build_detector_cache(cameras, images, scaled.get)
        observed = build_point_obs(cache, images, points, 3, .05, 50.)
        assert len(observed) == len(VALID_XY)
        for index, (ids, world, sampled) in enumerate(observed):
            np.testing.assert_array_equal(ids, IDS)
            np.testing.assert_array_equal(sampled, np.full(len(IDS), EXPECTED_DEPTH[index]))
            np.testing.assert_allclose(world, np.repeat(expected_world[index][None], len(IDS), axis=0), rtol=0, atol=1e-15)
        results.append(observed)
    for low, high in zip(*results, strict=True):
        for a, b in zip(low, high, strict=True):
            np.testing.assert_array_equal(a, b)


def test_scalar_correction_and_bad_frame_detection_are_invariant_to_repeat4(tmp_path):
    cameras, images, points, depths = _scene(bad=True)
    reports = []
    for factor in (1, 4):
        model, folder = _write_scene(tmp_path / str(factor), cameras, images, points, _scaled(depths, factor))
        report = run_correction(model, folder, tmp_path / str(factor) / 'corrected',
                                min_anchors=3, min_observed=3, max_frac=.5)
        assert report['correction']['global_scale'] == pytest.approx(1.)
        assert report['untrusted_frames'] == [depth_key(images[IDS[-1]]['name'])]
        assert report['detection']['flagged_image_ids'] == [IDS[-1]]
        reports.append(report)
    assert reports[0]['detection']['rounds'] == reports[1]['detection']['rounds']


def test_diagnostics_uses_the_same_depth_cells_for_low_and_repeat4(tmp_path):
    from ffba.depth.diagnostics import main

    cameras, images, points, depths = _scene()
    reports = []
    for factor in (1, 4):
        model, folder = _write_scene(tmp_path / str(factor), cameras, images, points, _scaled(depths, factor))
        output = tmp_path / str(factor) / 'diagnostic'
        main(['--refined', str(model), '--depth', str(folder), '--output', str(output),
              '--min_anchors', '3', '--no_plots'])
        report = json.loads((output / 'diag_summary.json').read_text())
        assert report['counts']['anchors_used'] == len(IDS) * len(VALID_XY)
        assert report['ratio_global']['global_median_r'] == pytest.approx(1.)
        rows = list(csv.DictReader((output / 'per_frame.csv').open()))
        assert {int(row['image_id']) for row in rows} == set(IDS)
        assert all(float(row['median_r']) == pytest.approx(1.) for row in rows)
        reports.append(report)
    assert reports[0]['ratio_global'] == reports[1]['ratio_global']
    assert reports[0]['layering_world_spread'] == reports[1]['layering_world_spread']
