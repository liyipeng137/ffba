"""Sparse anchors follow final COLMAP cameras and reciprocal tracks."""

import numpy as np

from ffba.depth.monocular_alignment import build_sparse_anchor_index


IMAGE_IDS = (3_000_000_007, 7, 103)
POINT_START = 9_007_199_254_741_001
ANCHOR_OPTIONS = dict(min_track_views=3, max_reprojection_error=4.)


def _scene(*, duplicate=False, observed_offset=.4, count=3):
    cameras = {17: dict(model='PINHOLE', width=128, height=128,
                        params=np.array([128., 128., 64., 64.]))}
    positions = np.arange(8) * 13 + 16.75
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
    return build_sparse_anchor_index(cameras, images, points, **ANCHOR_OPTIONS)[IMAGE_IDS[0]]


def test_final_camera_z_and_projection_follow_translated_rotated_camera():
    cameras, images, points, rotations = _scene()
    index = build_sparse_anchor_index(cameras, images, points, **ANCHOR_OPTIONS)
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


def test_duplicate_keypoints_choose_best_but_never_create_views_or_anchors():
    one = _anchors(duplicate=False)
    duplicate = _anchors(duplicate=True)
    for key in ('point_ids', 'target_z', 'uv', 'grid_cells', 'reprojection_error'):
        np.testing.assert_array_equal(duplicate[key], one[key])
    cameras, images, points, _ = _scene(duplicate=True, count=2)
    index = build_sparse_anchor_index(cameras, images, points, **ANCHOR_OPTIONS)
    assert all(len(row['point_ids']) == 0 for row in index.values())


def test_nonreciprocal_third_view_cannot_supply_track_support():
    cameras, images, points, _ = _scene(duplicate=True)
    third = images[IMAGE_IDS[-1]]
    third['point3D_ids'][third['point3D_ids'] == POINT_START] = -1
    index = build_sparse_anchor_index(cameras, images, points, **ANCHOR_OPTIONS)
    assert all(POINT_START not in row['point_ids'] for row in index.values())
    assert all(len(row['point_ids']) == 63 for row in index.values())


def test_reprojection_gate_is_applied_before_sampling():
    cameras, images, points, _ = _scene(observed_offset=4.1)
    index = build_sparse_anchor_index(cameras, images, points, **ANCHOR_OPTIONS)
    assert all(len(row['point_ids']) == 0 for row in index.values())
