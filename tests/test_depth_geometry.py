"""Real CPU geometry smoke tests and strict frame-selection contracts."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest

from ffba.depth.fusion import fuse_depths
from ffba.depth.projection import (camera_matrix, project_depths, select_images,
                                    zbuffer_project_points)


def _scene(tmp_path):
    model, images, depth = (tmp_path / name for name in ('model', 'images', 'depth'))
    model.mkdir()
    (model / 'cameras.txt').write_text('9 PINHOLE 96 80 70 75 48 40\n'
                                      '12 SIMPLE_PINHOLE 96 80 70 48 40\n')
    # Both trusted cameras observe a world plane Z=2. Bad camera is forward .25.
    (model / 'images.txt').write_text('2 1 0 0 0 .05 0 0 9 camera1/good.jpg\n\n'
                                     '7 1 0 0 0 -.05 0 0 12 camera2/good.jpg\n\n'
                                     '18 1 0 0 0 0 0 -.25 9 camera1/bad.jpg\n\n')
    for key in ('camera1/good', 'camera2/good'):
        rgb = images / (key + '.jpg')
        rgb.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.full((80, 96, 3), 128, np.uint8)).save(rgb)
        path = depth / 'depth_npy' / (key + '.npy')
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, np.full((80, 96), 2., np.float32))
    return model, images, depth


def test_actual_tsdf_plane_excludes_bad_and_projects_camera_z(tmp_path):
    pytest.importorskip('open3d')
    model, images, depth = _scene(tmp_path)
    mesh = tmp_path / 'geometry' / 'plane.ply'
    # Excluded frame deliberately has neither input depth nor RGB.
    summary = fuse_depths(model, depth, images, mesh, excluded_frames=['camera1/bad'],
                          voxel_length=.03, sdf_trunc=.09, depth_min=.05,
                          depth_max=4., min_valid_pixels=16, num_points=0)
    assert summary['num_integrated'] == 2
    assert summary['integrated_frames'] == ['camera1/good', 'camera2/good']
    assert summary['num_excluded'] == 1
    assert summary['vertices'] > 100 and summary['triangles'] > 100
    assert mesh.is_file() and mesh.with_suffix('.fusion.json').is_file()
    # Supply only the requested frame for projection. Neither trusted RGB is read.
    project_rgb = tmp_path / 'project_rgb'
    (project_rgb / 'camera1').mkdir(parents=True)
    Image.fromarray(np.full((80, 96, 3), 100, np.uint8)).save(project_rgb / 'camera1/bad.jpg')
    output = tmp_path / 'projection'
    result = project_depths(model, project_rgb, output, frame_stems=['camera1/bad'],
                             mesh_path=mesh, source='mesh', depth_min=.05, depth_max=4.)
    assert result['num_processed'] == 1
    assert result['frame_keys'] == ['camera1/bad']
    predicted = np.load(output / 'depth_npy/camera1/bad.npy')
    interior = predicted[20:60, 20:76]
    assert np.count_nonzero(interior) == interior.size
    np.testing.assert_allclose(interior, 1.75, atol=.035)
    # Off-axis depth stays Z; interpreting ray range would produce larger edges.
    assert abs(float(predicted[25, 25]) - float(predicted[40, 48])) < .025
    assert (output / 'depth_u16/camera1/bad.png').is_file()
    assert (output / 'depth_vis/camera1/bad.png').is_file()
    assert not (output / 'depth_npy/camera1/good.npy').exists()


def test_missing_trusted_depth_and_no_trusted_frames_fail(tmp_path):
    model, images, depth = _scene(tmp_path)
    Image.fromarray(np.zeros((80, 96, 3), np.uint8)).save(images / 'camera1/bad.jpg')
    with pytest.raises(FileNotFoundError, match='trusted-frame depth'):
        fuse_depths(model, depth, images, tmp_path / 'mesh.ply', excluded_frames=['camera2/good'])
    with pytest.raises(RuntimeError, match='No trusted frames'):
        fuse_depths(model, depth, images, tmp_path / 'mesh.ply',
                    excluded_frames=['camera1/good', 'camera2/good', 'camera1/bad'])
    np.save(depth / 'depth_npy/camera1/good.npy', np.zeros((80, 96), np.float32))
    with pytest.raises(RuntimeError, match='Insufficient trusted depth'):
        fuse_depths(model, depth, images, tmp_path / 'mesh.ply', excluded_frames=['camera1/bad'],
                    num_points=0)


def test_missing_selected_geometry_and_sparse_projection_fail(tmp_path):
    o3d = pytest.importorskip('open3d')
    model, images, _ = _scene(tmp_path)
    with pytest.raises(ValueError, match='mesh_path is required'):
        project_depths(model, images, tmp_path / 'out', frame_stems=['camera1/good'],
                       source='mesh', pcd_path=tmp_path / 'irrelevant.ply')
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.array([[0., 0., 2.]]))
    path = tmp_path / 'one_point.ply'
    assert o3d.io.write_point_cloud(str(path), pcd)
    with pytest.raises(RuntimeError, match='insufficient anchors'):
        project_depths(model, images, tmp_path / 'out', frame_stems=['camera1/good'],
                       source='pcd', pcd_path=path)
    empty = tmp_path / 'empty.ply'
    empty.write_text('ply\nformat ascii 1.0\nelement vertex 0\nproperty float x\n'
                     'property float y\nproperty float z\nelement face 0\n'
                     'property list uchar int vertex_indices\nend_header\n')
    with pytest.raises(RuntimeError, match='no usable triangles'):
        project_depths(model, images, tmp_path / 'out', frame_stems=['camera1/good'], mesh_path=empty)


def test_empty_bad_list_skips_without_geometry_or_colmap(tmp_path):
    result = project_depths('/missing/model', '/missing/rgb', tmp_path / 'out', frame_stems=[])
    assert result['status'] == 'skipped' and result['num_processed'] == 0
    assert json.loads((tmp_path / 'out/projection_summary.json').read_text()) == result
    with pytest.raises(ValueError, match='Explicit frame_stems'):
        project_depths('/missing/model', '/missing/rgb', tmp_path / 'out', frame_stems=None)


def test_frame_selection_preserves_relative_id_and_rejects_ambiguity():
    rows = {4: {'name': 'camera1/frame.jpg'}, 9: {'name': 'camera2/frame.jpg'}}
    assert select_images(rows, ['camera2/frame'])[0]['name'] == 'camera2/frame.jpg'
    with pytest.raises(ValueError, match='ambiguous'):
        select_images(rows, ['frame'])
    with pytest.raises(ValueError, match='unknown'):
        select_images(rows, ['missing'])
    with pytest.raises(ValueError, match='undistorted pinhole'):
        camera_matrix({'model': 'OPENCV', 'params': np.ones(8)})


def test_point_zbuffer_uses_nearest_camera_z_and_filters_nonfinite():
    points = np.array([[.6, 0, 3], [.4, 0, 2], [0, 0, -1], [np.nan, 0, 2], [1e20, 0, 1]])
    depth = zbuffer_project_points(points, np.eye(4), np.array([[10., 0, 5], [0, 10, 4], [0, 0, 1]]),
                                    11, 9, chunk_size=2)
    assert np.count_nonzero(depth) == 1
    assert depth[4, 7] == 2


@pytest.mark.parametrize('script', ['tsdf_colmap.py', 'reproject_bad_frames_lingbot_depth.py'])
def test_legacy_help_does_not_import_optional_runtimes(script):
    root = Path(__file__).resolve().parents[1]
    code = """
import builtins, runpy, sys
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in ('open3d', 'torch', 'mdm'):
        raise AssertionError('Optional runtime imported by --help: ' + name)
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
sys.argv = [sys.argv[1], '--help']
runpy.run_path(sys.argv[0], run_name='__main__')
"""
    result = subprocess.run([sys.executable, '-c', code, str(root / 'scripts' / script)],
                            cwd='/tmp', text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert 'usage:' in result.stdout
