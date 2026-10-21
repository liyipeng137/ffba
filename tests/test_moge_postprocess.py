"""Standalone MoGe orchestration uses real sparse alignment and CPU stubs."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest

from ffba.depth import moge_postprocess as post


GOOD_A = 'camera1/same frame.png'
GOOD_B = 'camera2/same frame.png'
BAD = 'camera3/bad.png'
EMPTY = 'camera4/no anchors.png'


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture
def scene(tmp_path, monkeypatch):
    """Two good views, a wrong depth, and a pose with no sparse observations.

    Shared sparse points contain duplicate keypoints in camera1. Full names,
    spaces, nonconsecutive image IDs, and >2**53 point IDs stay meaningful.
    """
    model, images = tmp_path / 'model', tmp_path / 'images'
    model.mkdir()
    images.mkdir()
    (model / 'cameras.txt').write_text('17 SIMPLE_PINHOLE 64 48 48 32 24\n')
    grid = np.array([(u, v) for v in np.arange(8) * 6 + 3.5
                     for u in np.arange(8) * 8 + 3.5])
    point_ids = np.arange(9007199254741001, 9007199254741065, dtype=np.int64)
    names = {101: GOOD_A, 7: GOOD_B, 42: BAD, 9001: EMPTY}
    lines = []
    # File order differs from both sorted IDs and sorted names.
    for image_id in (9001, 7, 42, 101):
        name = names[image_id]
        lines.append(f'{image_id} 1 0 0 0 0 0 0 17 {name}\n')
        xy = np.concatenate([grid, grid + [.1, 0.]]) if image_id == 101 else grid
        pids = np.tile(point_ids, 2) if image_id == 101 else point_ids
        lines.append((' '.join(f'{u} {v} {int(pid)}' for (u, v), pid in zip(xy, pids))
                      if image_id != 9001 else '') + '\n')
        path = images / name
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.full((48, 64, 3), image_id % 255, np.uint8)).save(path)
    (model / 'images.txt').write_text(''.join(lines))
    point_lines = []
    for index, ((u, v), pid) in enumerate(zip(grid, point_ids)):
        x, y = (u - 32) * 2 / 48, (v - 24) * 2 / 48
        point_lines.append(f'{int(pid)} {x} {y} 2 128 128 128 0 '
                           f'101 {index} 101 {index + 64} 7 {index} 42 {index}\n')
    (model / 'points3D.txt').write_text(''.join(point_lines))
    checkpoint = tmp_path / 'model.pt'
    checkpoint.write_bytes(b'stub-checkpoint')
    state = {'predicted': [], 'closed': 0, 'fusion': [], 'interrupt_name': None}

    class Predictor:
        def __init__(self, **kwargs):
            self.metadata = kwargs

        def predict(self, path, *, intrinsic):
            name = Path(path).relative_to(images).as_posix()
            if state['interrupt_name'] == name:
                raise KeyboardInterrupt('test interrupted inference')
            state['predicted'].append(name)
            depth = np.full((48, 64), .5 if name == GOOD_B else 1., np.float32)
            if name == BAD:
                depth[:, 32:] = 2.
            return {'depth': depth, 'intrinsics': intrinsic.copy(),
                    'metadata': {'depth_convention': 'camera_Z'}}

        def close(self):
            state['closed'] += 1

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    def fusion(colmap, depths, rgb, mesh, **kwargs):
        assert Path(colmap) == model and Path(rgb) == images
        excluded = kwargs['excluded_frames']
        integrated = [post.depth_key(name) for name in names.values() if name not in excluded]
        state['fusion'].append({'excluded': list(excluded), 'integrated': integrated})
        for key in integrated:
            value = np.load(Path(depths) / 'depth_npy' / (key + '.npy'), allow_pickle=False)
            np.testing.assert_allclose(value, 2.)
        Path(mesh).write_bytes(b'nonempty stub mesh')
        result = {'status': 'complete', 'integrated_frames': integrated,
                  'num_integrated': len(integrated)}
        Path(mesh).with_suffix('.fusion.json').write_text(json.dumps(result))
        return result

    monkeypatch.setattr(post, 'Moge3DepthPredictor', Predictor)
    monkeypatch.setattr(post, 'fuse_depths', fusion)
    monkeypatch.setattr(post, '_checkpoint_model', lambda *args: checkpoint)
    monkeypatch.setattr(post, '_source_identity', lambda *args: {'root': 'stub-source', 'git_revision': 'fixed'})
    monkeypatch.setattr(post, '_package_identity', lambda: {'stub': {'version': '1'}})
    monkeypatch.setattr(post, '_implementation_identity', lambda: {'ffba/depth/moge_inference.py': 'fixed-adapter'})
    return {'model': model, 'images': images, 'state': state, 'tmp': tmp_path,
            'kwargs': {'colmap': model, 'image': images, 'model': str(checkpoint),
                       'device': 'cpu', 'alignment': {'min_track_views': 2},
                       'min_shared_anchors': 50}}


def _run(scene, output_name='output', **kwargs):
    return post.run_moge_depth_tsdf(output=scene['tmp'] / output_name, **scene['kwargs'], **kwargs)


def test_bad_and_unsupported_depths_never_reach_tsdf_with_exact_names(scene):
    summary = _run(scene)
    assert summary['status'] == 'complete'
    assert summary['trusted_frames'] == [GOOD_A, GOOD_B]
    assert summary['excluded_frames'] == [BAD, EMPTY]
    assert scene['state']['predicted'] == [GOOD_A, GOOD_B, BAD]
    assert scene['state']['fusion'] == [{'excluded': [BAD, EMPTY],
        'integrated': [post.depth_key(GOOD_A), post.depth_key(GOOD_B)]}]
    rows = {row['image_name']: row for row in summary['frames']}
    assert rows[GOOD_A]['image_id'] == 101 and rows[GOOD_B]['image_id'] == 7
    assert rows[GOOD_A]['scale'] == pytest.approx(2.)
    assert rows[GOOD_B]['scale'] == pytest.approx(4.)
    assert rows[GOOD_A]['num_candidate_anchors'] == rows[GOOD_A]['shared_anchors'] == 64
    assert rows[EMPTY]['alignment_status'] == 'rejected'
    assert 'insufficient_sparse_anchors' in rows[EMPTY]['reasons']
    assert rows[BAD]['alignment_status'] == 'rejected'
    assert any('rel_exceeds_limit' in reason for reason in rows[BAD]['reasons'])
    output = scene['tmp'] / 'output'
    assert (output / 'trusted_frames.txt').read_text().splitlines() == [GOOD_A, GOOD_B]
    assert (output / 'exclude_frames.txt').read_text().splitlines() == [BAD, EMPTY]
    assert (output / 'aligned_depth/depth_npy/camera1/same frame.npy').is_file()
    assert not (output / 'aligned_depth/depth_npy/camera3/bad.npy').exists()
    assert not (output / 'raw_depth/depth_npy/camera4/no anchors.npy').exists()
    # Duplicate keypoint links cannot produce repeated diagnostic anchors.
    with np.load(output / 'anchors/camera1/same frame.npz', allow_pickle=False) as anchors:
        assert len(anchors['point_ids']) == len(np.unique(anchors['point_ids'])) == 64
        assert anchors['point_ids'].min() > 2 ** 53


def test_wrong_rgb_grid_fails_before_model_or_checkpoint_resolution(scene, monkeypatch):
    Image.fromarray(np.zeros((24, 32, 3), np.uint8)).save(scene['images'] / GOOD_A)
    monkeypatch.setattr(post, '_checkpoint_model', lambda *args: pytest.fail('weights resolved before grid validation'))
    with pytest.raises(ValueError, match='RGB grid differs from final camera'):
        _run(scene)
    assert scene['state']['predicted'] == [] and scene['state']['fusion'] == []


def test_frame_selection_requires_full_names_and_excludes_all_unselected(scene):
    selected = scene['tmp'] / 'selection.txt'
    selected.write_text(f'{GOOD_A}\n{GOOD_B}\n')
    summary = _run(scene, frame_list=selected)
    assert summary['num_selected'] == 2 and summary['num_not_selected'] == 2
    assert summary['excluded_frames'] == [BAD, EMPTY]
    assert scene['state']['predicted'] == [GOOD_A, GOOD_B]
    selected.write_text('same frame.png\n')
    with pytest.raises(ValueError, match='Unknown full image.name'):
        _run(scene, output_name='bad-selection', frame_list=selected)


@pytest.mark.parametrize('changed', ['rgb', 'pose', 'settings'])
def test_resume_input_change_preserves_completed_summary_and_artifacts(scene, changed):
    _run(scene)
    output = scene['tmp'] / 'output'
    preserved = {str(path.relative_to(output)): _digest(path) for path in output.rglob('*')
                 if path.is_file() and path.name != '.run.lock'}
    kwargs = {}
    if changed == 'rgb':
        Image.fromarray(np.full((48, 64, 3), 230, np.uint8)).save(scene['images'] / GOOD_A)
    elif changed == 'pose':
        path = scene['model'] / 'images.txt'
        path.write_text(path.read_text().replace('101 1 0 0 0 0 0 0 17', '101 1 0 0 0 0.01 0 0 17'))
    else:
        kwargs['voxel_length'] = .2
    with pytest.raises(RuntimeError, match='identity mismatch'):
        _run(scene, resume=True, **kwargs)
    assert scene['state']['predicted'] == [GOOD_A, GOOD_B, BAD]
    for relative, checksum in preserved.items():
        assert _digest(output / relative) == checksum, relative
    assert json.loads((output / 'summary.json').read_text())['status'] == 'complete'


def test_completed_resume_reuses_verified_frames_and_mesh(scene):
    first = _run(scene)
    output = scene['tmp'] / 'output'
    frame_files = {p: _digest(p) for p in (output / 'frames').rglob('*.json')}
    resumed = _run(scene, resume=True)
    assert resumed['status'] == 'complete'
    assert resumed['trusted_frames'] == first['trusted_frames']
    assert scene['state']['predicted'] == [GOOD_A, GOOD_B, BAD]
    assert len(scene['state']['fusion']) == 1
    assert all(_digest(path) == checksum for path, checksum in frame_files.items())


def test_interrupted_inference_resumes_without_repredicting_complete_frames(scene):
    scene['state']['interrupt_name'] = GOOD_B
    with pytest.raises(KeyboardInterrupt, match='test interrupted'):
        _run(scene)
    output = scene['tmp'] / 'output'
    assert json.loads((output / 'summary.json').read_text())['status'] == 'interrupted'
    checkpoint = output / 'frames/camera1/same frame.json'
    checksum = _digest(checkpoint)
    assert not (output / 'frames/camera2/same frame.json').exists()
    scene['state']['interrupt_name'] = None
    summary = _run(scene, resume=True)
    assert summary['status'] == 'complete'
    assert scene['state']['predicted'] == [GOOD_A, GOOD_B, BAD]
    assert _digest(checkpoint) == checksum
    assert len(scene['state']['fusion']) == 1


def test_interruption_after_cached_prediction_reuses_raw_depth_on_resume(scene, monkeypatch):
    align = post.align_depth_to_anchors

    def interrupt(*args):
        raise KeyboardInterrupt('after prediction cache was written')

    monkeypatch.setattr(post, 'align_depth_to_anchors', interrupt)
    with pytest.raises(KeyboardInterrupt, match='after prediction cache'):
        _run(scene)
    output = scene['tmp'] / 'output'
    assert (output / 'raw_depth/depth_npy/camera1/same frame.npy').is_file()
    assert not (output / 'frames/camera1/same frame.json').exists()
    monkeypatch.setattr(post, 'align_depth_to_anchors', align)
    summary = _run(scene, resume=True)
    assert scene['state']['predicted'] == [GOOD_A, GOOD_B, BAD]
    assert summary['frames'][0]['prediction_cache_hit'] is True
    assert summary['status'] == 'complete'


def test_no_mutually_supported_frames_fails_without_fusing_any_depth(scene):
    scene['kwargs']['min_shared_anchors'] = 65
    with pytest.raises(RuntimeError, match='No frames passed'):
        _run(scene)
    output = scene['tmp'] / 'output'
    summary = json.loads((output / 'summary.json').read_text())
    assert summary['status'] == 'failed' and summary['num_trusted'] == 0
    assert summary['excluded_frames'] == [GOOD_A, GOOD_B, BAD, EMPTY]
    assert (output / 'trusted_frames.txt').read_text() == ''
    assert scene['state']['fusion'] == []
    assert not (output / 'mesh.ply').exists()


def test_resume_rejects_modified_completed_frame_artifact(scene):
    _run(scene)
    np.save(scene['tmp'] / 'output/aligned_depth/depth_npy/camera1/same frame.npy',
            np.full((48, 64), 3., np.float32))
    with pytest.raises(RuntimeError, match='Changed/incomplete frame artifact'):
        _run(scene, resume=True)
    assert scene['state']['predicted'] == [GOOD_A, GOOD_B, BAD]
    assert len(scene['state']['fusion']) == 1


def test_raw_prediction_cache_binds_rgb_and_k_but_reuses_identical_request(tmp_path):
    calls = []

    class Predictor:
        def predict(self, path, *, intrinsic):
            calls.append((str(path), intrinsic.copy()))
            return {'depth': np.full((8, 12), 2., np.float32),
                    'metadata': {'depth_convention': 'camera_Z'}, 'intrinsics': intrinsic}

    matrix = np.array([[10., 0., 6.], [0., 10., 4.], [0., 0., 1.]])
    identity = {'image_name': 'nested/same frame.png', 'rgb_sha256': 'rgb-v1',
                'pixel_intrinsics': matrix.tolist(), 'inference_fingerprint': 'same-model'}
    predictor = Predictor()
    cache = tmp_path / 'cache'
    first = post._prediction(cache, identity, predictor, '/input.png', matrix)
    again = post._prediction(cache, identity, predictor, '/input.png', matrix)
    assert first[2] is False and again[2] is True and len(calls) == 1
    np.testing.assert_array_equal(first[0], again[0])
    changed_rgb = {**identity, 'rgb_sha256': 'rgb-v2'}
    different_rgb = post._prediction(cache, changed_rgb, predictor, '/input.png', matrix)
    changed_k = matrix.copy()
    changed_k[0, 0] = changed_k[1, 1] = 11.
    different_k = post._prediction(cache, {**identity, 'pixel_intrinsics': changed_k.tolist()},
                                   predictor, '/input.png', changed_k)
    assert different_rgb[2] is False and different_k[2] is False and len(calls) == 3
    assert len({first[3], different_rgb[3], different_k[3]}) == 3
    np.save(first[3], np.zeros((8, 12), np.float32))
    with pytest.raises(RuntimeError, match='identity/checksum mismatch'):
        post._prediction(cache, identity, predictor, '/input.png', matrix)
    assert len(calls) == 3


def test_shared_support_counts_unique_points_views_and_prunes_to_stability():
    supports = {'a': [1, 1, 2], 'b': [1, 2, 3], 'c': [3, 4], 'd': [4, 5],
                'e': [5, 5, 5]}
    active, counts, rounds = post.select_shared_support(supports,
        min_shared_anchors=2, min_track_views=2)
    assert active == ['a', 'b']
    assert counts['a'] == counts['b'] == 2
    assert [row['removed'] for row in rounds] == [['e'], ['d'], ['c']]
    # Duplicating one frame's keypoint links never manufactures a third view.
    active, _, rounds = post.select_shared_support({'a': [1, 1, 1], 'b': [1]},
        min_shared_anchors=1, min_track_views=3)
    assert active == [] and rounds[0]['removed'] == ['a', 'b']


def test_real_standalone_cli_help_imports_no_torch_or_optional_models():
    script = Path(__file__).resolve().parents[1] / 'scripts/moge_depth_tsdf.py'
    code = ('import runpy, sys; sys.argv = [' + repr(str(script)) + ', "--help"]; '
            '\ntry: runpy.run_path(' + repr(str(script)) + ', run_name="__main__")'
            '\nexcept SystemExit as exc: assert exc.code == 0'
            '\nassert not any(name in sys.modules for name in '
            '("torch", "moge", "flex_gemm", "open3d"))')
    result = subprocess.run([sys.executable, '-c', code], cwd=script.parents[1],
                            check=True, text=True, capture_output=True)
    assert '--min-shared-anchors' in result.stdout and '--resume' in result.stdout
