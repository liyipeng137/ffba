"""Geometry and actual scale recovery without importing a model or GPU code."""
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from ffba.depth.generation.scene import calibrate_blocks, load_scene, make_blocks


def _frame(index, *, anchored=True):
    xy = np.asarray([(u + .5, v + .5) for v in (0, 2, 4, 6) for u in (0, 2, 4, 6)])
    c2w = np.eye(4)
    c2w[0, 3] = .1 * index
    return dict(index=index, image_id=103 + index * 57,
                name=f'camera{index}/same.png', key=f'camera{index}/same',
                K=np.array([[8., 0, 4], [0, 8., 4], [0, 0, 1]]),
                width=8, height=8, c2w=c2w, w2c=np.linalg.inv(c2w),
                xy=xy, point_ids=np.arange(16, dtype=np.int64),
                anchor_xy=xy if anchored else np.empty((0, 2)),
                anchor_z=np.full(16, 4.) if anchored else np.empty(0))


def _raw(root, block, frame, depth):
    path = Path(root) / f'block_{block:03d}' / 'depth_npy' / (frame['key'] + '.npy')
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.asarray(depth, dtype=np.float32))


def test_load_scene_uses_real_ids_reciprocal_tracks_and_nested_names(tmp_path):
    sparse, images = tmp_path / 'sparse', tmp_path / 'images'
    sparse.mkdir()
    (sparse / 'cameras.txt').write_text('17 SIMPLE_PINHOLE 8 8 8 4 4\n')
    # Deliberately reverse name/ID order, use a >32-bit image ID and >2**53 point ID.
    image_ids = [3_000_000_007, 41]
    names = ['z/same.png', 'a/same.png']
    point_id = 9_007_199_254_741_001
    lines = []
    for iid, name in zip(image_ids, names, strict=True):
        path = images / name
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new('RGB', (8, 8)).save(path)
        lines += [f'{iid} 1 0 0 0 0 0 0 17 {name}\n', f'4.5 4.5 {point_id}\n']
    (sparse / 'images.txt').write_text(''.join(lines))
    (sparse / 'points3D.txt').write_text(f'{point_id} .25 .25 4 255 255 255 0 {image_ids[0]} 0 {image_ids[1]} 0\n')
    scene = load_scene(sparse, images)
    assert [f['name'] for f in scene['frames']] == ['a/same.png', 'z/same.png']
    assert [f['image_id'] for f in scene['frames']] == [41, 3_000_000_007]
    assert [f['index'] for f in scene['frames']] == [0, 1]
    assert scene['frames'][0]['point_ids'][0] == point_id
    assert scene['frames'][0]['key'] == 'a/same'
    np.testing.assert_allclose(scene['frames'][0]['anchor_z'], [4.])
    np.testing.assert_allclose(scene['frames'][0]['c2w'], np.eye(4))
    assert len(load_scene(sparse, images, max_frames=1)['frames']) == 1


def test_blocks_cover_every_core_once_and_report_real_shared_frames():
    scene = {'frames': [_frame(i) for i in range(13)]}
    blocks = make_blocks(scene, block_size=5, overlap=2)
    assert blocks == make_blocks(scene, block_size=5, overlap=2)
    assert sorted(i for block in blocks for i in block['core']) == list(range(13))
    assert all(0 < len(block['members']) <= 5 for block in blocks)
    assert all(set(block['core']) <= set(block['members']) for block in blocks)
    assert any(block['neighbors'] for block in blocks)
    by_id = {block['id']: block for block in blocks}
    for block in blocks:
        for edge in block['neighbors']:
            assert edge['shared'] == sorted(set(block['members']) & set(by_id[edge['id']]['members']))


def test_scale_direction_and_unanchored_block_borrows_overlap(tmp_path):
    frames = [_frame(0), _frame(1, anchored=False)]
    scene = {'frames': frames}
    blocks = [dict(id=0, core=[0], members=[0, 1]), dict(id=1, core=[1], members=[1])]
    raw = tmp_path / 'raw'
    _raw(raw, 0, frames[0], np.full((4, 4), 2.))
    _raw(raw, 0, frames[1], np.full((4, 4), 2.))
    _raw(raw, 1, frames[1], np.full((2, 2), .5))
    report = calibrate_blocks(scene, blocks, raw, tmp_path / 'aligned')
    assert [b['scale'] for b in report['blocks']] == pytest.approx([2., 8.])
    assert report['blocks'][1]['has_sparse_scale'] is False
    assert report['overlaps'][0]['log_ratio'] == pytest.approx(np.log(.25))
    assert report['frames'][1]['chosen_block'] == 1  # Core owns output by default.
    for frame in frames:
        result = np.load(tmp_path / 'aligned/depth_npy' / (frame['key'] + '.npy'))
        assert result.dtype == np.float32 and result.shape == (8, 8)
        np.testing.assert_allclose(result, 4., rtol=2e-6)
    assert (tmp_path / 'aligned/calibration.json').is_file()


def test_disconnected_unanchored_component_fails(tmp_path):
    frames = [_frame(0), _frame(1, anchored=False)]
    blocks = [dict(id=0, core=[0], members=[0]), dict(id=1, core=[1], members=[1])]
    _raw(tmp_path / 'raw', 0, frames[0], np.full((8, 8), 2.))
    _raw(tmp_path / 'raw', 1, frames[1], np.full((8, 8), .5))
    with pytest.raises(ValueError, match='Unanchored block component.*1'):
        calibrate_blocks({'frames': frames}, blocks, tmp_path / 'raw', tmp_path / 'output')
    assert not (tmp_path / 'output').exists()


def test_spatial_grid_balancing_prevents_dense_patch_from_setting_scale(tmp_path):
    frame = _frame(0)
    # A very dense erroneous patch gets one cell's vote, not 1000 votes.
    frame['anchor_xy'] = np.vstack([np.tile([[.5, .5]], (1000, 1)),
                                    np.array([[u + .5, 2.5] for u in range(8)])])
    frame['anchor_z'] = np.r_[np.full(1000, 100.), np.full(8, 2.)]
    _raw(tmp_path / 'raw', 0, frame, np.ones((8, 8)))
    report = calibrate_blocks({'frames': [frame]}, [dict(id=0, core=[0], members=[0])],
                              tmp_path / 'raw', tmp_path / 'output')
    assert report['blocks'][0]['scale'] == pytest.approx(2.)


def test_duplicate_core_and_missing_depth_are_not_silently_accepted(tmp_path):
    frame = _frame(0)
    with pytest.raises(ValueError, match='exactly one core'):
        calibrate_blocks({'frames': [frame]}, [dict(id=0, core=[0], members=[0]),
                                                dict(id=1, core=[0], members=[0])],
                         tmp_path / 'raw', tmp_path / 'output')
    with pytest.raises(FileNotFoundError, match='Missing block depth'):
        calibrate_blocks({'frames': [frame]}, [dict(id=0, core=[0], members=[0])],
                         tmp_path / 'raw', tmp_path / 'output')


def test_one_erroneous_frame_cannot_set_a_blocks_scale(tmp_path):
    frames = [_frame(i) for i in range(3)]
    for index, frame in enumerate(frames):
        _raw(tmp_path / 'raw', 0, frame, np.full((8, 8), .02 if index == 2 else 2.))
    report = calibrate_blocks({'frames': frames},
                              [dict(id=0, core=[0, 1, 2], members=[0, 1, 2])],
                              tmp_path / 'raw', tmp_path / 'output')
    assert report['blocks'][0]['scale'] == pytest.approx(2., rel=.02)
    assert abs(report['anchors'][2]['residual_log']) > 4.


def test_overlapping_prediction_can_replace_a_locally_bad_core_prediction(tmp_path):
    frames = [_frame(i) for i in range(4)]
    blocks = [dict(id=0, core=[0, 1, 2], members=[0, 1, 2]),
              dict(id=1, core=[3], members=[2, 3])]
    for index in (0, 1):
        _raw(tmp_path / 'raw', 0, frames[index], np.full((8, 8), 2.))
    warped = np.full((8, 8), 2.)
    warped[:, :4] *= .5
    warped[:, 4:] *= 2.
    _raw(tmp_path / 'raw', 0, frames[2], warped)
    for index in (2, 3):
        _raw(tmp_path / 'raw', 1, frames[index], np.full((8, 8), 1.))
    report = calibrate_blocks({'frames': frames}, blocks, tmp_path / 'raw', tmp_path / 'output')
    assert report['frames'][2]['core_block'] == 0
    assert report['frames'][2]['chosen_block'] == 1
    assert report['frames'][2]['calibrated_anchor_stats']['median_rel'] < .02
