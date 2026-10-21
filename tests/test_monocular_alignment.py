"""Independent monocular scales require real sparse support and held-out fit."""
import json

import numpy as np
import pytest

from ffba.depth.monocular_alignment import (
    AlignmentOptions, align_depth_to_anchors, build_sparse_anchor_index,
    preflight_anchor_reasons,
)


IMAGE_IDS = (3_000_000_007, 7, 103)
POINT_START = 9_007_199_254_741_001


def _scene(*, duplicate=False, observed_offset=.4, count=3, clustered=False):
    cameras = {17: dict(model='PINHOLE', width=128, height=128,
                        params=np.array([128., 128., 64., 64.]))}
    positions = np.linspace(17.75, 29.75, 8) if clustered else np.arange(8) * 13 + 16.75
    xy = np.asarray([(u, v) for v in positions for u in positions])
    z = 2. + np.arange(len(xy)) / 32
    xyz = np.column_stack(((xy - 64) * z[:, None] / 128, z))
    point_ids = np.arange(POINT_START, POINT_START + len(xy), dtype=np.int64)
    images, rotations = {}, {}
    for index, image_id in enumerate(IMAGE_IDS[:count]):
        theta = (0., .06, -.04)[index]
        rotation = np.array([[np.cos(theta), 0, np.sin(theta)], [0, 1, 0],
                             [-np.sin(theta), 0, np.cos(theta)]])
        centre = np.array([index * .03, index * -.02, index * .01])
        t = -rotation @ centre
        camera_xyz = xyz @ rotation.T + t
        projected = camera_xyz[:, :2] / camera_xyz[:, 2:] * 128 + 64
        observed = projected + [observed_offset, 0]
        if duplicate:
            # The first reciprocal observation is bad; the second is accurate.
            observed = np.concatenate([projected + [12., 0], observed])
        ids = np.tile(point_ids, 2 if duplicate else 1)
        images[image_id] = dict(name=f'camera{index}/same frame.png', camera_id=17,
                               qvec=np.array([np.cos(theta / 2), 0, np.sin(theta / 2), 0]),
                               tvec=t, xys=observed, point3D_ids=ids)
        rotations[image_id] = rotation
    points = {}
    for index, (pid, point) in enumerate(zip(point_ids, xyz, strict=True)):
        tracks = [(image_id, index) for image_id in images]
        if duplicate:
            tracks += [(image_id, index + len(xy)) for image_id in images]
        points[int(pid)] = dict(xyz=point,
            track_image_ids=np.asarray([row[0] for row in tracks], dtype=np.int64),
            track_p2d_idx=np.asarray([row[1] for row in tracks], dtype=np.int64))
    return cameras, images, points, rotations


def _anchors(**scene_options):
    cameras, images, points, _ = _scene(**scene_options)
    return build_sparse_anchor_index(cameras, images, points, AlignmentOptions())[IMAGE_IDS[0]]


def _depth(anchors, *, scale=1., background=2.):
    depth = np.full((anchors['height'], anchors['width']), background / scale, dtype=np.float64)
    pixel = np.floor(anchors['uv']).astype(int)
    depth[pixel[:, 1], pixel[:, 0]] = anchors['target_z'] / scale
    return depth


def test_final_camera_z_and_projection_follow_translated_rotated_camera():
    cameras, images, points, rotations = _scene()
    index = build_sparse_anchor_index(cameras, images, points, AlignmentOptions())
    for image_id, image in images.items():
        anchors = index[image_id]
        assert len(anchors['point_ids']) == 64
        assert anchors['point_ids'].dtype == np.int64
        assert anchors['point_ids'][0] == POINT_START
        xyz = np.asarray([points[int(pid)]['xyz'] for pid in anchors['point_ids']])
        expected_camera = xyz @ rotations[image_id].T + image['tvec']
        expected_uv = expected_camera[:, :2] / expected_camera[:, 2:] * 128 + 64
        np.testing.assert_allclose(anchors['target_z'], expected_camera[:, 2], rtol=0, atol=1e-14)
        np.testing.assert_allclose(anchors['uv'], expected_uv, rtol=0, atol=1e-13)
        np.testing.assert_allclose(anchors['reprojection_error'], .4, rtol=0, atol=1e-13)
        if image_id != IMAGE_IDS[0]:
            assert not np.allclose(anchors['target_z'], xyz[:, 2])
        assert not preflight_anchor_reasons(anchors, AlignmentOptions())


def test_duplicate_keypoints_choose_best_but_never_create_views_or_anchors():
    one = _anchors(duplicate=False)
    duplicate = _anchors(duplicate=True)
    for key in ('point_ids', 'target_z', 'uv', 'grid_cells', 'reprojection_error'):
        np.testing.assert_array_equal(duplicate[key], one[key])
    cameras, images, points, _ = _scene(duplicate=True, count=2)
    index = build_sparse_anchor_index(cameras, images, points, AlignmentOptions())
    assert all(len(row['point_ids']) == 0 for row in index.values())


def test_nonreciprocal_third_view_cannot_supply_track_support():
    cameras, images, points, _ = _scene(duplicate=True)
    third = images[IMAGE_IDS[-1]]
    third['point3D_ids'][third['point3D_ids'] == POINT_START] = -1
    index = build_sparse_anchor_index(cameras, images, points, AlignmentOptions())
    assert all(POINT_START not in row['point_ids'] for row in index.values())
    assert all(len(row['point_ids']) == 63 for row in index.values())


def test_reprojection_gate_is_applied_before_sampling():
    cameras, images, points, _ = _scene(observed_offset=4.1)
    index = build_sparse_anchor_index(cameras, images, points, AlignmentOptions())
    assert all(len(row['point_ids']) == 0 for row in index.values())


@pytest.mark.parametrize('factor', [.001, 1000.])
def test_independent_positive_scales_have_no_global_clamp(factor):
    anchors = _anchors()
    depth = _depth(anchors, scale=factor)
    aligned, record, diagnostic = align_depth_to_anchors(depth, anchors, AlignmentOptions())
    assert record['status'] == 'accepted' and not record['reasons']
    assert record['scale'] == pytest.approx(factor)
    np.testing.assert_allclose(aligned, depth * factor, rtol=1e-7)
    np.testing.assert_allclose(diagnostic['relative_error'], 0., atol=1e-14)
    assert record['num_validation_anchors'] == 13
    assert record['num_fit_anchors'] == 51
    json.dumps(record, allow_nan=False)


def test_sampling_uses_final_projected_pixel_cell_not_observed_or_rounding():
    anchors = _anchors(observed_offset=.4)
    # Geometric first coordinate16.75 selects array cell16. Observed17.15
    # and a rounding sampler would both take a different, deliberately bad cell.
    depth = _depth(anchors, scale=2., background=10.)
    aligned, record, diagnostic = align_depth_to_anchors(depth, anchors, AlignmentOptions())
    assert aligned is not None
    assert record['scale'] == pytest.approx(2.)
    np.testing.assert_allclose(diagnostic['raw_depth'], anchors['target_z'] / 2)


def test_validation_split_depends_on_integer_identity_not_row_order():
    anchors = _anchors()
    depth = _depth(anchors, scale=3.)
    _, first, diagnostic = align_depth_to_anchors(depth, anchors, AlignmentOptions())
    order = np.random.default_rng(3).permutation(len(anchors['point_ids']))
    shuffled = {key: value[order] if isinstance(value, np.ndarray) else value
                for key, value in anchors.items()}
    _, second, diagnostic2 = align_depth_to_anchors(depth, shuffled, AlignmentOptions())
    selected = set(diagnostic['point_ids'][diagnostic['is_validation']].tolist())
    selected2 = set(diagnostic2['point_ids'][diagnostic2['is_validation']].tolist())
    assert selected == selected2
    assert first['scale'] == second['scale']
    assert first['validation_p90_rel'] == second['validation_p90_rel']


def test_poor_held_out_depth_rejected_even_when_all_anchor_summary_passes():
    anchors = _anchors()
    depth = _depth(anchors, scale=2.)
    _, _, diagnostic = align_depth_to_anchors(depth, anchors, AlignmentOptions())
    validation = np.flatnonzero(diagnostic['is_validation'])[:2]
    cells = np.floor(anchors['uv'][validation]).astype(int)
    depth[cells[:, 1], cells[:, 0]] *= 1.5
    aligned, record, diagnostic = align_depth_to_anchors(depth, anchors, AlignmentOptions())
    assert aligned is None and record['scale'] == pytest.approx(2.)
    assert record['all_median_rel'] < .03 and record['all_p90_rel'] < .10
    assert record['validation_p90_rel'] > .10
    assert 'validation_p90_rel_exceeds_limit' in record['reasons']


def test_bad_tail_is_scored_without_trimming_it_away():
    anchors = _anchors()
    depth = _depth(anchors)
    cells = np.floor(anchors['uv'][:16]).astype(int)
    depth[cells[:, 1], cells[:, 0]] *= 1.5
    aligned, record, diagnostic = align_depth_to_anchors(depth, anchors, AlignmentOptions())
    assert aligned is None
    assert record['all_p90_rel'] == pytest.approx(.5)
    assert 'all_p90_rel_exceeds_limit' in record['reasons']
    assert len(diagnostic['relative_error']) == len(anchors['point_ids'])
    assert np.sum(diagnostic['relative_error'] > .4) == 16


def test_missing_support_never_falls_back_to_any_other_scale():
    anchors = _anchors()
    few = {key: value[:3] if isinstance(value, np.ndarray) else value
           for key, value in anchors.items()}
    aligned, record, _ = align_depth_to_anchors(_depth(few), few, AlignmentOptions())
    assert aligned is None and record['scale'] is None
    assert 'insufficient_sparse_anchors' in record['reasons']
    assert 'insufficient_valid_anchors' in record['reasons']


def test_clustered_support_and_invalid_anchor_depths_are_rejected():
    clustered = _anchors(clustered=True)
    aligned, record, _ = align_depth_to_anchors(_depth(clustered), clustered, AlignmentOptions())
    assert aligned is None
    assert record['occupied_cells'] == 1
    assert 'insufficient_sparse_grid_coverage' in record['reasons']
    anchors = _anchors()
    depth = _depth(anchors)
    cells = np.floor(anchors['uv'][:20]).astype(int)
    depth[cells[:, 1], cells[:, 0]] = 0.
    aligned, record, diagnostic = align_depth_to_anchors(depth, anchors, AlignmentOptions())
    assert aligned is None and record['scale'] is None
    assert record['num_invalid_anchor_depths'] == 20
    assert record['num_valid_anchors'] == 44
    assert len(diagnostic['point_ids']) == 44


def test_invalid_dense_mask_preserved_and_scene_range_applied_after_scaling():
    anchors = _anchors()
    depth = _depth(anchors, scale=2.)
    depth[0, :7] = [0., np.nan, np.inf, -1., .01, 30., .5]
    aligned, record, _ = align_depth_to_anchors(depth, anchors, AlignmentOptions())
    assert record['status'] == 'accepted'
    np.testing.assert_array_equal(aligned[0, :7], [0., 0., 0., 0., 0., 0., 1.])
    assert aligned.dtype == np.float32
    assert np.isfinite(aligned).all()
    depth[:] = 0
    cells = np.floor(anchors['uv']).astype(int)
    depth[cells[:, 1], cells[:, 0]] = anchors['target_z'] / 2
    aligned, record, _ = align_depth_to_anchors(depth, anchors, AlignmentOptions())
    assert aligned is None and record['valid_pixels'] == 64
    assert 'insufficient_valid_depth_pixels' in record['reasons']


def test_wrong_grid_rejected_instead_of_silently_resizing():
    anchors = _anchors()
    with pytest.raises(ValueError, match='camera grid'):
        align_depth_to_anchors(np.ones((64, 64)), anchors, AlignmentOptions())


@pytest.mark.parametrize('settings', [
    {'min_track_views': 1}, {'min_anchors': 0}, {'grid_size': 1.5},
    {'max_reprojection_error': -1}, {'max_median_rel': .2, 'max_p90_rel': .1},
    {'validation_fraction': 0}, {'min_validation_anchors': 0},
    {'depth_min': 1, 'depth_max': 1}, {'depth_max': np.inf}, {'seed': -1},
])
def test_invalid_options_fail_before_inference(settings):
    with pytest.raises(ValueError):
        AlignmentOptions(**settings)
