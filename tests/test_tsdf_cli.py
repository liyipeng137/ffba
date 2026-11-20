"""Real CPU CLI fusion checks names independently of COLMAP ID/order."""

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest


@pytest.mark.parametrize(('voxel_args', 'expected_voxel'), [([], .01), (['--voxel_size', '.02'], .02)])
def test_tsdf_cli_passes_fixed_defaults_and_mesh_filter(tmp_path, monkeypatch, voxel_args, expected_voxel):
    from ffba.depth import fusion
    from scripts.tsdf_colmap import main

    def fake_fusion(*args, **kwargs):
        assert kwargs['voxel_length'] == expected_voxel
        assert kwargs['sdf_trunc'] == .03
        assert kwargs['keep_largest_three'] is True
        return {'num_integrated': 1, 'num_excluded': 0}

    monkeypatch.setattr(fusion, 'fuse_depths', fake_fusion)
    main(['--colmap', 'model', '--depth', 'depth', '--image', 'images',
          '--output', str(tmp_path / 'mesh.ply'), *voxel_args])


@pytest.mark.parametrize('exclude_option', ['--exclude_frame', '--exclude_frames'])
def test_real_tsdf_cli_excludes_named_frame_and_records_invocation(tmp_path, exclude_option):
    pytest.importorskip('open3d')
    model, depth, images = (tmp_path / name for name in ('model', 'depth', 'images'))
    model.mkdir()
    (model / 'cameras.txt').write_text('9 PINHOLE 64 48 60 60 32 24\n')
    # File order, image IDs and numeric filename suffixes deliberately differ.
    # The bad frame has neither RGB nor depth; integrating it must fail.
    (model / 'images.txt').write_text(
        '71 1 0 0 0 -.04 0 0 9 rig_c/frame_000003.png\n\n'
        '5000 1 0 0 0 0 0 -.2 9 rig_b/frame_000007.png\n\n'
        '8 1 0 0 0 .04 0 0 9 rig_a/frame_000500.png\n\n'
    )
    for key in ('rig_a/frame_000500', 'rig_c/frame_000003'):
        rgb = images / (key + '.png')
        rgb.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.full((48, 64, 3), 128, np.uint8)).save(rgb)
        npy = depth / 'depth_npy' / (key + '.npy')
        npy.parent.mkdir(parents=True, exist_ok=True)
        np.save(npy, np.full((48, 64), 2., np.float32))
    excluded_file = tmp_path / 'lists' / 'bad_frames.txt'
    excluded_file.parent.mkdir()
    excluded_file.write_text('# camera names, never image_id - 1\n\nrig_b/frame_000007 # deliberately missing inputs\n')
    relative_output = Path('output') / 'plane.ply'
    arguments = [
        '--colmap', 'model', '--depth', 'depth', '--image', 'images',
        exclude_option, 'lists/bad_frames.txt', '--output', str(relative_output),
        '--voxel_size', '.04', '--sdf_trunc', '.12', '--depth_min', '.05',
        '--depth_max', '4', '--min_valid_pixels', '16', '--num_points', '0',
    ]
    script = Path(__file__).resolve().parents[1] / 'scripts' / 'tsdf_colmap.py'
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
                       OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    result = subprocess.run([sys.executable, str(script), *arguments], cwd=tmp_path,
                            env=environment, text=True, capture_output=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    mesh = tmp_path / relative_output
    summary = json.loads(mesh.with_suffix('.fusion.json').read_text())
    assert mesh.is_file() and summary['vertices'] > 100 and summary['triangles'] > 100
    assert summary['num_integrated'] == 2 and summary['num_excluded'] == 1
    assert (summary['voxel_length'], summary['sdf_trunc']) == (.04, .12)
    assert 1 <= summary['mesh_components']['after'] <= 3
    assert summary['integrated_frames'] == ['rig_a/frame_000500', 'rig_c/frame_000003']
    assert summary['excluded_frames'] == ['rig_b/frame_000007']
    assert {row['key'] for row in summary['frame_stats']} == set(summary['integrated_frames'])
    invocation = summary['cli_invocation']
    assert invocation['argv'] == arguments  # Preserve the actual singular/plural spelling.
    assert invocation['exclude_frames_argument'] == 'lists/bad_frames.txt'
    assert invocation['exclude_frames_source'] == {'kind': 'file', 'path': str(excluded_file)}
    assert invocation['exclude_frames_parsed_keys'] == ['rig_b/frame_000007']
    assert invocation['cwd'] == str(tmp_path)
    assert invocation['refined'] == str(model)
    assert invocation['depth'] == str(depth)
    assert invocation['image'] == str(images)
    assert invocation['script'] == str(script)
    assert 'parsed_keys=1' in result.stdout and str(excluded_file) in result.stdout
    assert 'Fusion complete: integrated=2, excluded=1' in result.stdout
    # Existing summary fields remain available after the CLI adds provenance.
    assert summary['depth_dir'] == 'depth' and summary['depth_convention'] == 'camera_Z'
    assert summary['outputs']['mesh'] == str(relative_output)
