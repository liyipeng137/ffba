"""Optional semantic masks are generated before matching and reused on export."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from ffba.config import parse_args
from ffba.dualfisheye.config import parse_args as parse_rig_args


@pytest.mark.parametrize('enabled', [False, True])
@pytest.mark.parametrize('post_ba_drops', [0, 1])
def test_pinhole_pipeline_reuses_masks_from_refinement(tmp_path, monkeypatch, enabled, post_ba_drops):
    from ffba import pipeline

    args = parse_args(['--dataset', 'frames', '--output_dir', str(tmp_path)])
    args.sky_enabled = enabled
    args.drop_zero_observation_frames = bool(post_ba_drops)
    events = []
    monkeypatch.setattr(pipeline, 'torch', SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True)))
    state = SimpleNamespace(
        extrinsic=np.zeros((3, 3, 4)), pairs=np.array([[0, 1], [1, 2]]),
        low_image_size_hw=(28, 28), high_image_size_hw=(64, 64),
        pair_graph_stats={'degree_min': 1, 'degree_median': 1, 'degree_mean': 1,
                          'degree_p90': 1, 'degree_max': 2, 'zero_degree_images': []},
    )
    monkeypatch.setattr(pipeline, 'run_merg3r_coarse_stage', lambda *a: (state, {'seconds': 0}))
    monkeypatch.setattr(pipeline, 'write_stage_a_summary', lambda *a: None)
    sky = {'mask_dir': str(tmp_path / 'skymasks'), 'num_images': 3} if enabled else None

    def refine(*_args):
        events.append('refinement')
        return SimpleNamespace(image_names=['frame_000000.png', 'frame_000002.png'],
                               refined_dir=tmp_path / 'model', virtual_refined_dir=None,
                               stats={'frame_filtering': {'dropped_indices': [1]},
                                      'augmented_refinement': {'zero_observation_frame_filter': {
                                          'enabled': bool(post_ba_drops), 'num_dropped': post_ba_drops}},
                                      'output': {'num_registered_images': 2 - post_ba_drops},
                                      'sky': sky, 'timing': {'total': 0}})

    monkeypatch.setattr(pipeline, 'run_gluemap_spv_refinement', refine)
    monkeypatch.setitem(sys.modules, 'ffba.sky', SimpleNamespace(
        validate_sky_runtime=lambda *a: events.append('preflight'),
        generate_image_sky_masks=lambda *a, **k: pytest.fail('Do not resegment filtered images'),
    ))
    pipeline.run_pipeline(args)
    summary = json.loads((tmp_path / 'pipeline_run_summary.json').read_text())
    assert events == (['preflight', 'refinement'] if enabled else ['refinement'])
    assert summary['sky'] == sky
    assert summary['num_output_images'] == 2 - post_ba_drops
    assert summary['num_dropped_images'] == 1 + post_ba_drops
    assert summary['num_post_ba_dropped_images'] == post_ba_drops


@pytest.mark.parametrize('person', [False, True])
@pytest.mark.parametrize('sky', [False, True])
def test_work_image_masks_combine_options_and_cache(tmp_path, monkeypatch, person, sky):
    from ffba import masks
    from ffba.refinement import _prepare_matching_masks
    from ffba.refinement_config import GluemapSpvRefineConfig

    config = GluemapSpvRefineConfig(person_enabled=person, sky_enabled=sky)
    images = tmp_path / 'images'
    images.mkdir()
    names = ['frame_000000.png', 'frame_000002.png']
    for name in names:
        Image.fromarray(np.zeros((6, 8, 3), np.uint8)).save(images / name)
    calls = []

    def generate(kind, images_dir, image_names, output, **options):
        calls.append(kind)
        assert images_dir == images and image_names == names
        output.mkdir(exist_ok=True)
        paths = []
        for name in image_names:
            mask = np.zeros((6, 8), np.uint8)
            mask[:, :2] = 255 if kind == 'person' else 0
            mask[:2, :] = 255 if kind == 'sky' else mask[:2, :]
            path = output / Path(name).with_suffix('.png')
            Image.fromarray(mask).save(path)
            paths.append(str(path.resolve()))
        return {'mask_dir': str(output), 'mask_paths': paths, 'fingerprint': kind}

    monkeypatch.setattr(masks, 'generate_person_masks', lambda *a, **k: generate('person', *a, **k))
    monkeypatch.setitem(sys.modules, 'ffba.sky', SimpleNamespace(
        generate_image_sky_masks=lambda *a, **k: generate('sky', *a, **k)))
    p, s, feature = _prepare_matching_masks(config, images, names, tmp_path)
    assert calls == (['person'] if person else []) + (['sky'] if sky else [])
    assert bool(p) == person and bool(s) == sky
    if not person and not sky:
        assert feature is None
        return
    assert len(feature['mask_paths']) == 2
    valid = np.asarray(Image.open(feature['mask_paths'][0]))
    assert valid[-1, -1] == 255
    assert valid[-1, 0] == (0 if person else 255)
    assert valid[0, -1] == (0 if sky else 255)
    # Disabling both cannot silently retain matching masks from an earlier run.
    config.person_enabled = config.sky_enabled = False
    with pytest.raises(ValueError, match='another output directory'):
        _prepare_matching_masks(config, images, names, tmp_path)


@pytest.mark.parametrize('enabled', [False, True])
def test_dualfisheye_sky_precedes_matching_and_keeps_ten_slots(tmp_path, monkeypatch, enabled):
    from ffba.dualfisheye import pipeline

    args = parse_rig_args(['--dataset', str(tmp_path / 'frames'), '--output_dir', str(tmp_path / 'run')])
    args.sky_enabled, args.person_enabled = enabled, False
    output = Path(args.output_dir)
    events = []
    monkeypatch.setattr(pipeline, 'resolve_input', lambda *a: (tmp_path, None, {}, {}))
    monkeypatch.setattr(pipeline, 'PortraitMasker', lambda **k: pytest.fail('Person disabled'))
    records = [{'capture_index': 0, 'image_name': f'camera{lens}/{view}/capture_000000.jpg',
                'mask_path': f'masks/camera{lens}/{view}/capture_000000.jpg.png'}
               for lens in (1, 2) for view in ('center', 'left', 'right', 'up', 'down')]
    manifest = {'captures': [0], 'images': records, 'fingerprint': 'prepared'}
    monkeypatch.setattr(pipeline, 'prepare_dataset', lambda *a, **k: manifest)
    initial = {'back_from_rig': np.diag([-1., 1., -1., 1.]), 'capture_indices': [0]}
    monkeypatch.setattr(pipeline, 'initialize_dataset', lambda *a, **k: (initial, {}))

    def combine(images, names, destination, **options):
        events.append('combine')
        assert names == [r['image_name'] for r in records]
        assert len(options['base_masks']) == 10
        assert bool(options['sky_masks']) == enabled
        return {'mask_paths': [str(destination / (n + '.png')) for n in names], 'fingerprint': 'feature'}

    monkeypatch.setattr(pipeline, 'combine_feature_masks', combine)

    def match(stage, *a, **k):
        events.append(stage)
        assert len(k['feature_masks']) == 10 and k['feature_mask_fingerprint'] == 'feature'
        return 'db', {}

    monkeypatch.setattr(pipeline, 'match_sift_dataset', lambda *a, **k: match('sift', *a, **k))
    monkeypatch.setattr(pipeline, 'run_loma_and_merge', lambda *a, **k: match('loma', *a, **k))
    reconstruction = object()

    def refine(*a, **options):
        match('refinement', *a, **options)
        assert options['export_downstream'] is not enabled
        (output / 'reconstruction').mkdir()
        return reconstruction, {'output': 'sparse', 'final_rig': {'back_from_rig': np.eye(4).tolist()}}

    monkeypatch.setattr(pipeline, 'refine_rig_database', refine)

    def generate(images_dir, image_names, destination, **options):
        events.append('sky')
        assert list(image_names) == [r['image_name'] for r in records]
        assert Path(images_dir) == output / 'prepared' / 'images'
        assert options['model_dir'] == args.sky_model_dir
        return {'mask_dir': str(destination), 'fingerprint': 'sky'}

    def export(scene, prepared, destination, **options):
        events.append('export')
        assert scene is reconstruction and options['sky_fingerprint'] == 'sky'
        assert options['sky_dir'] == str(output / 'skymasks')
        return {'output': str(destination)}

    monkeypatch.setitem(sys.modules, 'ffba.sky', SimpleNamespace(
        validate_sky_runtime=lambda *a: events.append('preflight'),
        generate_image_sky_masks=generate,
    ))
    monkeypatch.setattr('ffba.dualfisheye.export.export_downstream_dataset', export)
    summary = pipeline.run_pipeline(args)
    assert events == (['preflight', 'sky', 'combine', 'sift', 'loma', 'refinement', 'export'] if enabled
                      else ['combine', 'sift', 'loma', 'refinement'])
    assert bool(summary['sky']) == enabled
    assert summary['num_formal_images'] == 10


def test_final_observation_audit_uses_stable_names_after_filtering(tmp_path):
    from ffba.refinement import _audit_feature_masks

    mask = np.ones((6, 8), np.uint8) * 255
    mask[:, :2] = 0
    path = tmp_path / 'frame_000002.png.png'
    Image.fromarray(mask).save(path)
    points = [SimpleNamespace(xy=np.array([3.5, 2.5]), has_point3D=lambda: True),
              SimpleNamespace(xy=np.array([0.5, 2.5]), has_point3D=lambda: False)]
    reconstruction = SimpleNamespace(images={1: SimpleNamespace(name='frame_000002.png', points2D=points)})
    report = _audit_feature_masks(reconstruction, {'frame_000002.png': str(path)}, (6, 8))
    assert report == {'observations': 1, 'invalid_observations': 0}
    points[0].xy = np.array([1.99, 2.5])
    with pytest.raises(RuntimeError, match='outside feature_masks'):
        _audit_feature_masks(reconstruction, {'frame_000002.png': str(path)}, (6, 8))
