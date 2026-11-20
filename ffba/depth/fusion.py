"""Trusted-frame TSDF fusion of corrected camera-Z depths."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from .projection import camera_matrix, load_rgb, select_images, world_to_camera


def fuse_depths(refined_colmap, depth_dir, image_dir, output_mesh, *,
                excluded_frames=(), voxel_length=.01, sdf_trunc=None,
                depth_min=.1, depth_max=5., depth_scale=1000., max_frames=0,
                min_valid_pixels=1000, pcd_output=None, sampled_pcd_output=None,
                num_points=200_000, random_seed=42, keep_largest_three=False):
    """Fuse good frames only; NPY floating Z is authoritative over PNG.

    PNG values are divided by depth_scale (legacy default millimetres). NPY
    values are never rescaled or quantized. Excluded frames are resolved before
    reading their images/depths and cannot enter the integrator.
    The optional component filter applies to the triangle mesh only.
    """
    from .colmap import depth_key, load_ff_depth, read_colmap_model

    if sdf_trunc is None:
        sdf_trunc = voxel_length * 3
    values = [voxel_length, sdf_trunc, depth_scale, depth_min, depth_max]
    if not np.isfinite(values).all() or voxel_length <= 0 or sdf_trunc <= 0 or depth_scale <= 0:
        raise ValueError('TSDF voxel length, truncation and depth scale must be finite and positive')
    if not (0 <= depth_min < depth_max) or min_valid_pixels < 1 or max_frames < 0 or num_points < 0:
        raise ValueError('Invalid TSDF depth limits, frame limit, sample count or anchor count')
    cameras, images, _ = read_colmap_model(refined_colmap)
    excluded = {depth_key(row['name']) for row in select_images(images, excluded_frames or ())}
    selected = [row for _, row in sorted(images.items()) if depth_key(row['name']) not in excluded]
    if max_frames:
        selected = selected[:max_frames]
    if not selected:
        raise RuntimeError('No trusted frames remain for TSDF fusion')
    # Preflight missing inputs before importing Open3D or allocating a volume.
    from .projection import image_path
    for frame in selected:
        image_path(image_dir, frame['name'])
        camera_matrix(cameras[frame['camera_id']])
        probe = load_ff_depth(depth_dir, depth_key(frame['name']), depth_scale=depth_scale,
                              mmap_mode='r')
        if probe is None:
            raise FileNotFoundError(f"Missing trusted-frame depth: {depth_key(frame['name'])}")
        if np.asarray(probe).ndim != 2:
            raise ValueError(f"Depth must be HxW: {frame['name']}")
    import open3d as o3d

    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=float(voxel_length), sdf_trunc=float(sdf_trunc),
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
    frame_stats = []
    for frame in selected:
        key = depth_key(frame['name'])
        assert key not in excluded
        camera = cameras[frame['camera_id']]
        width, height = int(camera['width']), int(camera['height'])
        k = camera_matrix(camera)
        color = load_rgb(image_dir, frame['name'], width, height)
        depth = np.asarray(load_ff_depth(depth_dir, key, depth_scale=depth_scale), dtype=np.float32)
        if depth.shape != (height, width):
            depth = np.asarray(Image.fromarray(depth).resize((width, height), Image.Resampling.NEAREST))
        valid = np.isfinite(depth) & (depth > depth_min) & (depth < depth_max)
        if int(valid.sum()) < min_valid_pixels:
            raise RuntimeError(f'Insufficient trusted depth for {key}: '
                               f'{int(valid.sum())} < {min_valid_pixels}')
        depth = np.where(valid, depth, 0).astype(np.float32)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(np.ascontiguousarray(color, dtype=np.uint8)),
            o3d.geometry.Image(np.ascontiguousarray(depth)), depth_scale=1.,
            depth_trunc=float(depth_max), convert_rgb_to_intensity=False)
        intrinsic = o3d.camera.PinholeCameraIntrinsic(width, height, k[0, 0], k[1, 1], k[0, 2], k[1, 2])
        volume.integrate(rgbd, intrinsic, world_to_camera(frame))
        frame_stats.append({'key': key, 'valid_pixels': int(valid.sum())})
    mesh = volume.extract_triangle_mesh()
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    if len(mesh.vertices) < 3 or not len(mesh.triangles):
        raise RuntimeError('Trusted TSDF fusion produced an empty mesh; adjust geometry/depth support or voxel settings')
    component_stats = None
    if keep_largest_three:
        labels, counts, _ = mesh.cluster_connected_triangles()
        counts = np.asarray(counts)
        # Break ties by Open3D component index.
        keep = np.argsort(-counts, kind='stable')[:3]
        mesh.remove_triangles_by_mask(~np.isin(np.asarray(labels), keep))
        mesh.remove_unreferenced_vertices()
        component_stats = {'before': len(counts), 'after': len(keep),
                           'retained_triangle_counts': counts[keep].tolist()}
    mesh.compute_vertex_normals()
    output = Path(output_mesh)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not o3d.io.write_triangle_mesh(str(output), mesh):
        raise OSError(f'Could not write TSDF mesh: {output}')
    points = None
    outputs = {'mesh': str(output)}
    if num_points > 0 or pcd_output:
        points = volume.extract_point_cloud()
        if not len(points.points):
            raise RuntimeError('Trusted TSDF mesh has no extractable point cloud')
    if num_points > 0:
        n = min(num_points, len(points.points))
        chosen = np.random.default_rng(random_seed).choice(len(points.points), n, replace=False)
        sampled = points.select_by_index(chosen.tolist())
        path = Path(sampled_pcd_output) if sampled_pcd_output else output.with_name(output.stem + '_points.ply')
        path.parent.mkdir(parents=True, exist_ok=True)
        if not o3d.io.write_point_cloud(str(path), sampled):
            raise OSError(f'Could not write sampled point cloud: {path}')
        outputs['sampled_point_cloud'] = str(path)
    if pcd_output:
        path = Path(pcd_output)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not o3d.io.write_point_cloud(str(path), points):
            raise OSError(f'Could not write point cloud: {path}')
        outputs['point_cloud'] = str(path)
    summary = {'status': 'complete', 'num_integrated': len(selected),
               'num_excluded': len(excluded), 'excluded_frames': sorted(excluded),
               'integrated_frames': [row['key'] for row in frame_stats],
               'frame_stats': frame_stats, 'vertices': len(mesh.vertices),
               'triangles': len(mesh.triangles), 'outputs': outputs,
               'voxel_length': voxel_length, 'sdf_trunc': sdf_trunc,
               'depth_min': depth_min, 'depth_max': depth_max,
               'depth_convention': 'camera_Z', 'depth_dir': str(depth_dir)}
    if component_stats is not None:
        summary['mesh_components'] = component_stats
    output.with_suffix('.fusion.json').write_text(json.dumps(summary, indent=2))
    return summary
