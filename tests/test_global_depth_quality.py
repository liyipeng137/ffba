"""Dense QC with actual fixed-camera projection geometry and camera-Z planes."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from ffba.depth.generation.quality import validate_depths


def test_absolute_fusion_pixel_minimum_is_diagnostic_only(tmp_path):
    scene = _scene()
    _plane(tmp_path / 'input', scene)
    result = validate_depths(scene, tmp_path / 'input', tmp_path / 'out',
                              options={'min_valid_pixels': 1000})
    assert len(result['accepted_frames']) == 3
    assert all('insufficient_fusion_pixels' in row['warnings'] for row in result['frames'])


def _scene(centers=(-.25, 0., .25), *, anchors=False, width=32, height=24):
    frames = []
    for index, cx in enumerate(centers):
        w2c = np.eye(4)
        w2c[0, 3] = -cx
        xy = np.array([(u + .5, v + .5) for v in range(2, height - 1, 2) for u in range(2, width - 1, 2)])
        frames.append(dict(index=index, image_id=[3_000_000_007, 19, 781, 4, 101][index],
                           name=f'camera{index}/same frame.png', key=f'camera{index}/same frame',
                           width=width, height=height,
                           K=np.array([[16., 0, width / 2], [0, 16., height / 2], [0, 0, 1.]]),
                           w2c=w2c, c2w=np.linalg.inv(w2c),
                           point_ids=np.arange(len(xy), dtype=np.int64), xy=xy,
                           anchor_xy=xy if anchors else np.empty((0, 2)),
                           anchor_z=np.full(len(xy), 4.) if anchors else np.empty(0)))
    return {'frames': frames}


def _write(root, frame, array):
    path = Path(root) / 'depth_npy' / (frame['key'] + '.npy')
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.asarray(array, dtype=np.float32))


def _plane(root, scene, z=4.):
    for frame in scene['frames']:
        _write(root, frame, np.full((frame['height'], frame['width']), z))


def test_same_world_plane_passes_without_sparse_anchors_and_preserves_full_depth_names_ids(tmp_path):
    scene = _scene()
    _plane(tmp_path / 'input', scene)
    report = validate_depths(scene, tmp_path / 'input', tmp_path / 'out')
    assert report['accepted_frames'] == [f['name'] for f in scene['frames']]
    assert report['dropped_frames'] == []
    assert [r['image_id'] for r in report['frames']] == [3_000_000_007, 19, 781]
    assert all(not r['sparse']['strong'] for r in report['frames'])
    for frame, record in zip(scene['frames'], report['frames'], strict=True):
        output = np.load(tmp_path / 'out/depth_npy' / (frame['key'] + '.npy'))
        mask = np.asarray(Image.open(tmp_path / 'out/valid_mask' / (frame['key'] + '.png'))) > 0
        assert output.dtype == np.float32
        assert mask.all()
        np.testing.assert_allclose(output, 4.)
        assert record['dense']['median_rel'] == pytest.approx(0., abs=1e-12)
        assert all(n['image_name'] != frame['name'] for n in record['neighbors'])
    assert json.loads((tmp_path / 'out/validation.json').read_text())['num_accepted'] == 3


def test_wrong_near_depth_is_rejected_when_reference_surface_is_farther(tmp_path):
    scene = _scene()
    _plane(tmp_path / 'input', scene)
    _write(tmp_path / 'input', scene['frames'][0], np.full((24, 32), 2.))
    report = validate_depths(scene, tmp_path / 'input', tmp_path / 'out',
                             reference_names=[f['name'] for f in scene['frames'][1:]])
    source = report['frames'][0]
    assert source['status'] == 'rejected'
    assert source['inconsistent_ratio'] == 1.
    assert 'gross_dense_near_shift' in source['reasons']
    assert 'dense_inconsistent_area_exceeds_limit' in source['warnings']
    assert source['dense_before_mask']['median_rel'] == pytest.approx(.5)


def test_local_nearer_reference_is_occlusion_and_does_not_discard_full_candidate(tmp_path):
    scene = _scene()
    _plane(tmp_path / 'input', scene)
    for frame in scene['frames']:
        reference = np.full((24, 32), 4.)
        reference[:, :6] = 2.
        _write(tmp_path / 'references', frame, reference)
    report = validate_depths(scene, tmp_path / 'input', tmp_path / 'out',
                             reference_dir=tmp_path / 'references')
    assert len(report['accepted_frames']) == 3
    assert report['dropped_frames'] == []
    for record in report['frames']:
        assert record['status'] == 'accepted'
        assert all(n['occluded_pixels'] > 0 for n in record['neighbors'])
        result = np.load(tmp_path / 'out/depth_npy' / (record['depth_key'] + '.npy'))
        np.testing.assert_allclose(result, 4.)


def test_no_camera_overlap_is_diagnostic_and_retains_depth(tmp_path):
    scene = _scene(centers=(-100., 0., 100.))
    _plane(tmp_path / 'input', scene)
    report = validate_depths(scene, tmp_path / 'input', tmp_path / 'out')
    assert len(report['unknown_frames']) == 3
    assert len(report['accepted_frames']) == 3
    assert report['dropped_frames'] == []
    assert all(r['evaluated_ratio'] == 0. for r in report['frames'])


def test_local_wrong_patch_is_diagnostic_and_not_clipped(tmp_path):
    scene = _scene(centers=(-.25, 0., .25, .5))
    _plane(tmp_path / 'input', scene)
    bad = np.full((24, 32), 4.)
    bad[8:12, 12:16] = 2.
    _write(tmp_path / 'input', scene['frames'][0], bad)
    report = validate_depths(scene, tmp_path / 'input', tmp_path / 'out',
                             reference_names=[f['name'] for f in scene['frames'][1:]])
    assert report['frames'][0]['status'] == 'accepted'
    result = np.load(tmp_path / 'out/depth_npy' / (scene['frames'][0]['key'] + '.npy'))
    np.testing.assert_array_equal(result, bad)


def test_half_pixel_convention_and_roundtrip_reject_depth_agreement_with_wrong_ray(tmp_path):
    # Co-located pinholes should round-trip exactly at i+.5, even with an
    # off-centre principal point and an aggressively sub-sampled QC grid.
    scene = _scene(centers=(0., 0., 0.))
    for frame in scene['frames']:
        frame['K'][0, 2] = 13.25
        frame['K'][1, 2] = 9.75
    _plane(tmp_path / 'input', scene)
    report = validate_depths(scene, tmp_path / 'input', tmp_path / 'out',
                             options={'sample_long_side': 12, 'pixel_threshold': 1e-7})
    assert report['dropped_frames'] == []
    assert all(n['median_roundtrip_pixels'] < 1e-9 for r in report['frames'] for n in r['neighbors'])


def test_pixel_roundtrip_is_diagnostic_and_reports_model_and_working_units(tmp_path):
    scene = _scene(centers=(0., -2., 2.), width=512, height=256)
    for frame in scene['frames']:
        frame['K'][0, 0] = frame['K'][1, 1] = 256.
    _plane(tmp_path / 'input', scene, z=4.08)
    _write(tmp_path / 'input', scene['frames'][0], np.full((256, 512), 4.))
    references = [f['name'] for f in scene['frames'][1:]]
    loose = validate_depths(scene, tmp_path / 'input', tmp_path / 'loose',
                            options={'sample_long_side': 64, 'pixel_threshold': 10.},
                            reference_names=references)
    strict = validate_depths(scene, tmp_path / 'input', tmp_path / 'strict',
                             options={'sample_long_side': 64, 'pixel_threshold': 2.},
                             reference_names=references)
    # Depth-only error is under 3%; reprojection still moves by several pixels.
    assert loose['frames'][0]['status'] == 'accepted'
    assert strict['frames'][0]['status'] == 'accepted'
    assert strict['frames'][0]['dense_before_mask']['median_rel'] < .03
    assert all(n['median_roundtrip_working_pixels'] > 2 for n in strict['frames'][0]['neighbors'])
    assert all(n['median_roundtrip_model_pixels'] > 2 for n in strict['frames'][0]['neighbors'])
    result = np.load(tmp_path / 'strict/depth_npy' / (scene['frames'][0]['key'] + '.npy'))
    np.testing.assert_allclose(result, 4.)


def test_broad_gross_sparse_shift_is_rejected(tmp_path):
    scene = _scene(anchors=True)
    _plane(tmp_path / 'input', scene)
    scene['frames'][0]['anchor_z'] *= 2.
    report = validate_depths(scene, tmp_path / 'input', tmp_path / 'out')
    assert report['frames'][0]['status'] == 'rejected'
    assert 'gross_sparse_near_shift' in report['frames'][0]['reasons']
    assert 'sparse_median_rel_exceeds_limit' in report['frames'][0]['warnings']
    assert report['frames'][0]['sparse']['strong']
    assert len(report['accepted_frames']) == 2


def test_one_reference_and_missing_evidence_never_rejects_a_candidate(tmp_path):
    scene = _scene()
    _plane(tmp_path / 'input', scene)
    report = validate_depths(scene, tmp_path / 'input', tmp_path / 'out',
                             reference_names=[scene['frames'][1]['name']])
    assert len(report['frames']) == 3
    assert len(report['accepted_frames']) == 3
    assert report['dropped_frames'] == []
    assert len(report['unknown_frames']) == 3
    assert report['frames'][1]['neighbors'] == []


def test_repaired_target_subset_uses_separate_seed_depths_without_copying_sources(tmp_path):
    scene = _scene()
    target = scene['frames'][0]
    references = scene['frames'][1:]
    _write(tmp_path / 'repair', target, np.full((24, 32), 4.))
    for frame in references:
        _write(tmp_path / 'seeds', frame, np.full((24, 32), 4.))
    report = validate_depths(scene, tmp_path / 'repair', tmp_path / 'out',
                             reference_dir=tmp_path / 'seeds',
                             reference_names=[f['name'] for f in references],
                             target_names=[target['name']])
    assert report['accepted_frames'] == [target['name']]
    assert report['dropped_frames'] == []
    assert report['num_frames'] == 1 and report['num_scene_frames'] == 3
    assert len(report['frames']) == 1
    assert not (tmp_path / 'out/valid_mask' / (references[0]['key'] + '.png')).exists()


def test_occluded_references_do_not_override_two_consistent_visible_references(tmp_path):
    scene = _scene(centers=(0., -.25, .25, -.5, .5))
    _plane(tmp_path / 'input', scene)
    for index in (1, 2):
        _write(tmp_path / 'input', scene['frames'][index], np.full((24, 32), 2.))
    report = validate_depths(scene, tmp_path / 'input', tmp_path / 'out',
                             reference_names=[f['name'] for f in scene['frames'][1:]],
                             target_names=[scene['frames'][0]['name']])
    source = report['frames'][0]
    assert source['status'] == 'accepted'
    assert source['inconsistent_ratio'] == 0.
    assert sum(n['occluded_pixels'] > 0 for n in source['neighbors']) == 2


@pytest.mark.parametrize('z', [2., 2.8, 5.6, 8., 80.])
def test_dense_broad_near_and_far_offsets_are_rejected_without_sparse_anchors(z, tmp_path):
    scene = _scene()
    _plane(tmp_path / 'references', scene)
    _write(tmp_path / 'candidate', scene['frames'][0], np.full((24, 32), z))
    report = validate_depths(scene, tmp_path / 'candidate', tmp_path / 'out',
                             reference_dir=tmp_path / 'references',
                             reference_names=[f['name'] for f in scene['frames'][1:]],
                             target_names=[scene['frames'][0]['name']])
    record = report['frames'][0]
    direction = 'near' if z < 4 else 'far'
    assert record['status'] == 'rejected'
    assert f'gross_dense_{direction}_shift' in record['reasons']
    assert record['gross_dense'][direction]['bad_coverage'] >= .5


def test_sparse_gross_far_values_outside_tsdf_range_cannot_escape_validation(tmp_path):
    scene = _scene(anchors=True)
    _write(tmp_path / 'candidate', scene['frames'][0], np.full((24, 32), 1000.))
    _plane(tmp_path / 'references', scene)
    report = validate_depths(scene, tmp_path / 'candidate', tmp_path / 'out',
                             reference_dir=tmp_path / 'references', reference_names=[],
                             target_names=[scene['frames'][0]['name']])
    record = report['frames'][0]
    assert 'gross_sparse_far_shift' in record['reasons']
    assert record['sparse']['num_anchors'] > 50


def test_old_sparse_p90_failure_and_local_out_of_range_depth_are_retained(tmp_path):
    scene = _scene(anchors=True)
    frame = scene['frames'][0]
    frame['anchor_z'][:len(frame['anchor_z']) // 5] = 8.
    candidate = np.full((24, 32), 4.)
    candidate[0, 0] = 100.
    candidate[0, 1] = .001
    candidate[0, 2] = np.nan
    candidate[0, 3] = -2.
    _write(tmp_path / 'candidate', frame, candidate)
    _plane(tmp_path / 'references', scene)
    report = validate_depths(scene, tmp_path / 'candidate', tmp_path / 'out',
                             reference_dir=tmp_path / 'references',
                             reference_names=[f['name'] for f in scene['frames'][1:]],
                             target_names=[frame['name']])
    record = report['frames'][0]
    assert record['status'] == 'accepted'
    assert 'sparse_p90_rel_exceeds_limit' in record['warnings']
    output = np.load(tmp_path / 'out/depth_npy' / (frame['key'] + '.npy'))
    expected = np.where(np.isfinite(candidate) & (candidate > 0), candidate, 0)
    np.testing.assert_array_equal(output, expected.astype(np.float32))
    mask = np.asarray(Image.open(tmp_path / 'out/valid_mask' / (frame['key'] + '.png'))) > 0
    np.testing.assert_array_equal(mask, np.isfinite(candidate) & (candidate > 0))


def test_empty_depth_is_dropped_but_sparse_coverage_is_not_a_frame_gate(tmp_path):
    scene = _scene()
    _write(tmp_path / 'candidate', scene['frames'][0], np.full((24, 32), np.nan))
    _plane(tmp_path / 'references', scene)
    report = validate_depths(scene, tmp_path / 'candidate', tmp_path / 'out',
                             reference_dir=tmp_path / 'references', reference_names=[],
                             target_names=[scene['frames'][0]['name']])
    assert report['dropped_frames'] == [scene['frames'][0]['name']]
    assert report['frames'][0]['reasons'] == ['no_finite_positive_depth']


def test_one_positive_pixel_is_retained_without_range_area_or_min_pixel_clipping(tmp_path):
    scene = _scene()
    frame = scene['frames'][0]
    candidate = np.zeros((24, 32))
    candidate[3, 7] = 1000.
    _write(tmp_path / 'candidate', frame, candidate)
    report = validate_depths(scene, tmp_path / 'candidate', tmp_path / 'out',
                             reference_names=[], target_names=[frame['name']],
                             options={'min_valid_ratio': .9, 'min_valid_pixels': 10000})
    assert report['accepted_frames'] == [frame['name']]
    assert 'insufficient_fusion_pixels' in report['frames'][0]['warnings']
    np.testing.assert_array_equal(np.load(tmp_path / 'out/depth_npy' / (frame['key'] + '.npy')), candidate)


@pytest.mark.parametrize('options', [{'unexpected': 1}, {'neighbors': 1}, {'min_support_views': 1},
                                     {'rel_threshold': 0}, {'depth_max': -.1}, {'grid_size': 1.5},
                                     {'min_valid_ratio': 1.1}, {'max_inconsistent_ratio': -1},
                                     {'sample_long_side': True}, {'pixel_threshold': float('nan')}])
def test_invalid_options_fail_before_reading_or_writing(options, tmp_path):
    with pytest.raises(ValueError):
        validate_depths(_scene(), tmp_path / 'input', tmp_path / 'out', options=options)
    assert not (tmp_path / 'out').exists()


def test_missing_reference_and_wrong_depth_grid_are_infrastructure_errors(tmp_path):
    scene = _scene()
    _plane(tmp_path / 'input', scene)
    with pytest.raises(FileNotFoundError, match='Missing depth quality input'):
        validate_depths(scene, tmp_path / 'input', tmp_path / 'out', reference_dir=tmp_path / 'missing')
    assert not (tmp_path / 'out').exists()
    _write(tmp_path / 'input', scene['frames'][1], np.full((12, 16), 4.))
    with pytest.raises(ValueError, match='complete working RGB grid'):
        validate_depths(scene, tmp_path / 'input', tmp_path / 'out')
