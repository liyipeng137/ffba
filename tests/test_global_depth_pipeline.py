"""Manual pipeline integration, shared-surface export and failure contracts."""
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
import pytest
import yaml

from ffba.depth.generation import pipeline
from ffba.depth.generation.storage import FileHasher, QualityFailure, StageStore


def _scene(tmp_path):
    """Four real COLMAP pinholes observe a single world Z=4 plane."""
    model, images = tmp_path / 'model', tmp_path / 'images'
    model.mkdir()
    (model / 'cameras.txt').write_text('17 SIMPLE_PINHOLE 96 80 80 48 40\n')
    ids = [2_000_000_007, 19, 781, 4000]
    centers = [-.15, -.05, .05, .15]
    xyz = np.array([[(u - 48) / 80 * 4, (v - 40) / 80 * 4, 4.]
                    for v in np.linspace(12.5, 67.5, 8)
                    for u in np.linspace(16.5, 79.5, 9)])
    lines = []
    for index, (image_id, cx) in enumerate(zip(ids, centers, strict=True)):
        name = f'camera{index}/same frame.png'
        path = images / name
        path.parent.mkdir(parents=True)
        Image.new('RGB', (96, 80), color=(100, 120, 140)).save(path)
        observations = []
        for point_index, point in enumerate(xyz):
            u = 80 * (point[0] - cx) / 4 + 48
            v = 80 * point[1] / 4 + 40
            observations.extend((str(u), str(v), str(100_000 + point_index)))
        lines.extend((f'{image_id} 1 0 0 0 {-cx} 0 0 17 {name}\n',
                      ' '.join(observations) + '\n'))
    (model / 'images.txt').write_text(''.join(lines))
    (model / 'points3D.txt').write_text(''.join(
        f'{100_000 + index} {x} {y} {z} 120 120 120 0 ' +
        ' '.join(f'{image_id} {index}' for image_id in ids) + '\n'
        for index, (x, y, z) in enumerate(xyz)))
    return model, images


def _config(tmp_path, **overrides):
    checkpoint = tmp_path / 'model.safetensors'
    checkpoint.write_bytes(b'fake predictor fixture; never loaded by torch')
    config = dict(runtime=dict(device='cpu'),
                  global_depth=dict(checkpoint=str(checkpoint), long_side=84),
                  depth_postprocess=dict(lingbot=dict(model='/missing/optional/lingbot.pt')))
    config['global_depth'].update(overrides)
    path = tmp_path / 'settings.yaml'
    path.write_text(yaml.safe_dump(config))
    return path


class _Predictor:
    def __init__(self, bad_index=None):
        self.calls = 0
        self.closed = False
        self.bad_index = bad_index

    def predict(self, rgb, k, w2c):
        self.calls += 1
        n, h, w = len(rgb), rgb[0].shape[0], rgb[0].shape[1]
        assert (w, h) == (84, 70)
        np.testing.assert_allclose(k[:, 0, 0], 70.)
        assert w2c.shape == (4, 4, 4)
        depth = np.full((n, h, w), 2., np.float32)  # Native model units, half BA Z.
        if self.bad_index is not None:
            depth[self.bad_index] = 0
        return dict(depth=depth, confidence=np.ones_like(depth),
                    predicted_w2c=w2c.copy(), metadata={'fixture': True})

    def close(self):
        self.closed = True


@pytest.mark.parametrize('bad_index', [None, 3])
def test_real_cpu_pipeline_plane_export_drop_and_cache_without_lingbot(tmp_path, monkeypatch, bad_index):
    pytest.importorskip('open3d')
    from ffba.depth.generation import pi3x
    model, images = _scene(tmp_path)
    config = _config(tmp_path, quality={'max_drop_ratio': .25 if bad_index is not None else .05})
    predictor = _Predictor(bad_index)
    monkeypatch.setattr(pi3x, 'load_pi3x', lambda *a, **k: predictor)
    monkeypatch.setattr(pipeline, '_lingbot_checkpoint', lambda *a: pytest.fail('Repair is disabled'))
    monkeypatch.setattr(pipeline, '_repair', lambda *a: pytest.fail('Repair is disabled'))
    result = pipeline.run(model, images, tmp_path / 'out', config)
    assert predictor.closed and predictor.calls == 1
    assert result['status'] == 'completed'
    assert result['num_final_frames'] == (3 if bad_index is not None else 4)
    assert result['num_dropped_frames'] == (1 if bad_index is not None else 0)
    assert result['num_repaired_frames'] == 0
    for name in result['final_frames']:
        key = Path(name).with_suffix('')
        root = tmp_path / 'out/global_depth'
        depth = np.load(root / 'depth_npy' / key.with_suffix('.npy'))
        encoded = np.asarray(Image.open(root / 'depth_u16' / key.with_suffix('.png')))
        vis = np.asarray(Image.open(root / 'depth_vis' / key.with_suffix('.png')))
        mask = np.asarray(Image.open(root / 'valid_mask' / key.with_suffix('.png'))) > 0
        assert depth.dtype == np.float32 and vis.dtype == np.uint8
        assert depth.shape == mask.shape == (80, 96) and vis.shape == (80, 96, 3)
        assert not np.any(depth[~mask])
        np.testing.assert_allclose(depth[30:50, 30:66], 4., atol=.04)
        np.testing.assert_array_equal(encoded, np.clip(depth * 1000, 0, 65535).astype(np.uint16))
    fusion = json.loads((tmp_path / 'out/geometry/final_mesh.fusion.json').read_text())
    assert fusion['num_integrated'] == result['num_final_frames']
    assert fusion['num_excluded'] == result['num_dropped_frames']
    assert sorted(result['final_frames']) == sorted(
        row['image_name'] for row in json.loads((tmp_path / 'out/frame_status.json').read_text())
        if row['status'] != 'dropped')
    # The actual full entrypoint can safely reuse every completed stage.
    assert pipeline.run(model, images, tmp_path / 'out', config) == result
    assert predictor.calls == 1
    with next((tmp_path / 'out/global_depth/depth_npy').rglob('*.npy')).open('ab') as stream:
        stream.write(b'tampered')
    with pytest.raises(ValueError, match='missing or changed'):
        pipeline.run(model, images, tmp_path / 'out', config)


def test_drop_budget_is_registered_frame_fraction_not_repair_fraction(tmp_path):
    config = pipeline.load_config()
    scene = {'frames': [dict(name=str(i)) for i in range(245)]}
    pipeline._check_budget(scene, list(range(233)), config, tmp_path / 'report')
    with pytest.raises(QualityFailure, match='13/245'):
        pipeline._check_budget(scene, list(range(232)), config, tmp_path / 'report')
    with pytest.raises(QualityFailure, match='245/245'):
        pipeline._check_budget(scene, [], config, tmp_path / 'report')


def test_points_and_output_key_collisions_fail_before_model_loading(tmp_path):
    from ffba.depth.generation.scene import load_scene
    model, images = _scene(tmp_path)
    target = images / 'camera0/same frame.jpg'
    Image.new('RGB', (96, 80)).save(target)
    original = (model / 'images.txt').read_text()
    (model / 'images.txt').write_text(original.replace('camera1/same frame.png', 'camera0/same frame.jpg'))
    with pytest.raises(ValueError, match='collide|Duplicate'):
        load_scene(model, images)
    (model / 'images.txt').write_text(original)
    (model / 'points3D.txt').write_text('')
    with pytest.raises(ValueError, match='points3D'):
        load_scene(model, images)


def test_failed_stage_and_relocated_cache_are_never_reused(tmp_path):
    store = StageStore(tmp_path / 'a', {'test': 1}, FileHasher())

    def fail(folder):
        (folder / 'partial.npy').write_bytes(b'partial')
        raise QualityFailure('not enough evidence')

    with pytest.raises(QualityFailure):
        store.stage('validate', fail)
    assert json.loads((tmp_path / 'a/manifest.json').read_text())['status'] == 'quality_failed'
    with pytest.raises(ValueError, match='incomplete or failed'):
        StageStore(tmp_path / 'a', {'test': 1}, FileHasher())
    good = StageStore(tmp_path / 'good', {'test': 1}, FileHasher())
    good.stage('prepare', lambda folder: {'ok': True})
    shutil.copytree(tmp_path / 'good', tmp_path / 'moved')
    with pytest.raises(ValueError, match='new output directory'):
        StageStore(tmp_path / 'moved', {'test': 1}, FileHasher())


@pytest.mark.parametrize('with_mesh', [False, True])
def test_export_preserves_full_corrected_depth_without_rechecking_or_raycast(tmp_path, monkeypatch, with_mesh):
    from ffba.depth.generation import quality
    from ffba.depth.generation.scene import load_scene
    model, images = _scene(tmp_path)
    scene = load_scene(model, images)
    config = pipeline.load_config()
    validated = tmp_path / 'validated'
    expected, statuses = {}, []
    for i, frame in enumerate(scene['frames']):
        depth = np.full((80, 96), 4 + i * .02, np.float32)
        depth[0, 0] = 80.  # Preserve real values even beyond TSDF/u16 range.
        depth[1, 1] = 0.
        pipeline._save_npy(validated, frame, depth)
        expected[frame['name']] = depth
        statuses.append(dict(image_name=frame['name'], image_id=frame['image_id'],
                             depth_key=frame['key'], status='accepted'))
    selection = dict(final_frames=[f['name'] for f in scene['frames']], frames=statuses,
                     outputs={'depth_dir': str(validated)})
    mesh = tmp_path / 'candidate.ply' if with_mesh else None
    if mesh is not None:
        mesh.write_bytes(b'diagnostic mesh')
    def forbidden(*args, **kwargs):
        pytest.fail('Primary corrected-depth export must not recheck, refit or raycast')
    monkeypatch.setattr(pipeline, '_raycaster', forbidden)
    monkeypatch.setattr(pipeline, '_project', forbidden)
    monkeypatch.setattr(pipeline, '_fuse', forbidden)
    monkeypatch.setattr(quality, 'validate_depths', forbidden)
    output = tmp_path / 'out'
    result = pipeline._export(scene, config, selection, mesh, output / 'stages/export', output)
    assert result['num_final_frames'] == 4 and result['num_dropped_frames'] == 0
    assert result['source'] == 'aligned_per_view_depth'
    assert result['uint16_saturated_pixels'] == 4
    for frame in scene['frames']:
        value = np.load(pipeline._depth_path(output / 'global_depth', frame))
        np.testing.assert_array_equal(value, expected[frame['name']])
        mask = np.asarray(Image.open(output / 'global_depth/valid_mask' / (frame['key'] + '.png')))
        np.testing.assert_array_equal(mask > 0, value > 0)
    assert (output / 'geometry/final_mesh.ply').exists() == with_mesh


def test_optional_mesh_range_never_drops_primary_depth_frames(tmp_path, monkeypatch):
    from ffba.depth.generation.scene import load_scene
    model, images = _scene(tmp_path)
    scene = load_scene(model, images)
    config = pipeline.load_config()
    source = tmp_path / 'depth'
    for frame in scene['frames']:
        pipeline._save_npy(source, frame, np.full((80, 96), 80., np.float32))
    names = [f['name'] for f in scene['frames']]
    selection = {'final_frames': names, 'outputs': {'depth_dir': str(source)}}
    monkeypatch.setattr(pipeline, '_fuse', lambda *a: pytest.fail('No in-range geometry to fuse'))
    result = pipeline._fuse_stage(scene, config, selection, tmp_path / 'mesh')
    assert result['status'] == 'no_in_range_geometry'
    assert result['mesh'] is None and result['omitted_from_mesh'] == names
    assert selection['final_frames'] == names
