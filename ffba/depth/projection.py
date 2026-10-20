"""Project trusted world geometry to explicitly selected camera-Z depth maps.

Open3D is loaded only when geometry is actually requested. COLMAP parsing and
depth serialization are shared with the other depth stages.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image


def select_images(images, frame_stems):
    """Resolve safe relative depth keys; ambiguous basename aliases are errors."""
    from .colmap import depth_key

    if frame_stems is None:
        raise ValueError('frame_stems must be explicit; use [] to skip projection')
    requested = [frame_stems] if isinstance(frame_stems, (str, Path)) else list(frame_stems)
    records = list(images.values())
    keyed = {}
    for row in records:
        key = depth_key(row['name'])
        if key in keyed:
            raise ValueError(f'Duplicate depth key in COLMAP: {key}')
        keyed[key] = row
    selected, seen = [], set()
    for value in requested:
        token = str(value).replace('\\', '/')
        direct = [r for k, r in keyed.items() if token in (k, r['name'])]
        if not direct:
            direct = [r for k, r in keyed.items()
                      if token in (Path(k).name, Path(r['name']).name)]
        if len(direct) != 1:
            reason = 'ambiguous' if direct else 'unknown'
            raise ValueError(f'{reason} COLMAP frame key: {token}')
        row = direct[0]
        key = depth_key(row['name'])
        if key not in seen:
            selected.append(row)
            seen.add(key)
    return selected


def image_path(image_dir, name):
    """Prefer exact relative image identity; permit a unique flat legacy alias."""
    from .colmap import depth_key

    depth_key(name)  # Reject absolute and parent-traversal image identities.
    root = Path(image_dir)
    direct = root / name
    if direct.is_file():
        return direct
    matches = [p for p in root.rglob(Path(name).name) if p.is_file()]
    if len(matches) != 1:
        raise FileNotFoundError(f'RGB image missing or ambiguous: {name} in {root}')
    return matches[0]


def load_rgb(image_dir, name, width, height):
    with Image.open(image_path(image_dir, name)) as handle:
        image = handle.convert('RGB')
        if image.size != (width, height):
            image = image.resize((width, height), Image.Resampling.LANCZOS)
        return np.asarray(image)


def camera_matrix(camera):
    from .colmap import intrinsics_matrix

    if camera['model'] not in ('SIMPLE_PINHOLE', 'PINHOLE'):
        raise ValueError(f"Depth geometry requires undistorted pinhole cameras: {camera['model']}")
    matrix = np.asarray(intrinsics_matrix(camera), dtype=np.float64)
    if not np.isfinite(matrix).all() or matrix[0, 0] <= 0 or matrix[1, 1] <= 0:
        raise ValueError('Invalid pinhole intrinsics')
    return matrix


def world_to_camera(image):
    from .colmap import qvec2rotmat

    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = qvec2rotmat(image['qvec'])
    matrix[:3, 3] = image['tvec']
    if not np.isfinite(matrix).all():
        raise ValueError(f"Nonfinite COLMAP pose: {image['name']}")
    return matrix


def zbuffer_project_points(points_world, w2c, k, width, height, depth_min=.05,
                           depth_max=50., chunk_size=1_000_000, splat_radius=0):
    if chunk_size < 1 or splat_radius < 0:
        raise ValueError('chunk_size must be positive and splat_radius nonnegative')
    zbuf = np.full(height * width, np.inf, dtype=np.float32)
    offsets = [(du, dv) for dv in range(-splat_radius, splat_radius + 1)
               for du in range(-splat_radius, splat_radius + 1)
               if du * du + dv * dv <= splat_radius * splat_radius]
    for start in range(0, len(points_world), chunk_size):
        points = np.asarray(points_world[start:start + chunk_size], dtype=np.float64)
        cam = points @ w2c[:3, :3].T + w2c[:3, 3]
        valid = np.isfinite(cam).all(1) & (cam[:, 2] > depth_min) & (cam[:, 2] < depth_max)
        cam = cam[valid]
        if not len(cam):
            continue
        xy = cam[:, :2] / cam[:, 2, None]
        xy = xy * [k[0, 0], k[1, 1]] + [k[0, 2], k[1, 2]]
        inside = (xy[:, 0] >= -splat_radius - 1) & (xy[:, 0] <= width + splat_radius)
        inside &= (xy[:, 1] >= -splat_radius - 1) & (xy[:, 1] <= height + splat_radius)
        xy, z = xy[inside], cam[inside, 2].astype(np.float32)
        uv = np.rint(xy).astype(np.int64)
        for du, dv in offsets:
            u, v = uv[:, 0] + du, uv[:, 1] + dv
            good = (u >= 0) & (u < width) & (v >= 0) & (v < height)
            np.minimum.at(zbuf, v[good] * width + u[good], z[good])
    return np.where(np.isfinite(zbuf), zbuf, 0).reshape(height, width)


def raycast_mesh_depth(o3d, scene, w2c, k, width, height, depth_min=.05,
                       depth_max=50., max_normal_angle_deg=0., nthreads=0):
    rays = scene.create_rays_pinhole(
        intrinsic_matrix=o3d.core.Tensor(k.astype(np.float64)),
        extrinsic_matrix=o3d.core.Tensor(w2c.astype(np.float64)),
        width_px=int(width), height_px=int(height))
    hits = scene.cast_rays(rays, nthreads=nthreads)
    t_hit, rays_np = hits['t_hit'].numpy(), rays.numpy()
    valid = np.isfinite(t_hit)
    world = rays_np[..., :3] + rays_np[..., 3:] * np.where(valid, t_hit, 0)[..., None]
    # t_hit is a ray parameter (possibly range), never assume it is camera Z.
    camera = world @ w2c[:3, :3].T + w2c[:3, 3]
    depth = camera[..., 2]
    valid &= np.isfinite(depth) & (depth > depth_min) & (depth < depth_max)
    if max_normal_angle_deg > 0:
        normals = hits['primitive_normals'].numpy()
        direction = rays_np[..., 3:]
        cosine = np.abs(np.sum(normals * direction, -1)) / np.maximum(
            np.linalg.norm(normals, axis=-1) * np.linalg.norm(direction, axis=-1), 1e-12)
        valid &= cosine >= np.cos(np.deg2rad(max_normal_angle_deg))
    return np.where(valid, depth, 0).astype(np.float32)


def summarize_depth(depth):
    values = depth[np.isfinite(depth) & (depth > 0)]
    return {'valid_pixels': int(len(values)), 'valid_ratio': float(len(values) / depth.size),
            'min': float(values.min()) if len(values) else None,
            'median': float(np.median(values)) if len(values) else None,
            'max': float(values.max()) if len(values) else None}


def project_depths(refined_colmap, image_dir, output_dir, *, mesh_path=None,
                   pcd_path=None, frame_stems, source='mesh', depth_min=.05,
                   depth_max=50., sparsify_stride=1, point_chunk_size=1_000_000,
                   splat_radius=0, mesh_max_normal_angle=0., raycast_threads=0,
                   min_valid_pixels=16):
    """Save only requested depths; [] is a no-dependency successful skip."""
    if frame_stems is None:
        raise ValueError('Explicit frame_stems required; [] means no bad frames')
    requested = [frame_stems] if isinstance(frame_stems, (str, Path)) else list(frame_stems)
    if not np.isfinite([depth_min, depth_max, mesh_max_normal_angle]).all() or not (0 <= depth_min < depth_max) or sparsify_stride < 1 or min_valid_pixels < 1:
        raise ValueError('Invalid projection depth limits, stride or minimum anchor count')
    if point_chunk_size < 1 or splat_radius < 0 or raycast_threads < 0 or not 0 <= mesh_max_normal_angle <= 90:
        raise ValueError('Invalid projection chunk size, splat radius, threads or normal angle')
    if source not in ('mesh', 'pcd'):
        raise ValueError(f'Unknown projection source: {source}')
    output = Path(output_dir)
    summary = {'status': 'skipped' if not requested else 'complete', 'source': source,
               'num_processed': 0, 'num_selected': len(requested), 'frame_stats': [],
               'output_dir': str(output), 'depth_npy_dir': str(output / 'depth_npy'),
               'depth_convention': 'camera_Z', 'reason': 'no_bad_frames' if not requested else None}
    if not requested:
        output.mkdir(parents=True, exist_ok=True)
        (output / 'projection_summary.json').write_text(json.dumps(summary, indent=2))
        return summary
    from .colmap import depth_key, read_colmap_model
    from .correction import save_depth_three_formats
    cameras, images, _ = read_colmap_model(refined_colmap)
    selected = select_images(images, requested)
    # Validate all requested RGB identities before geometry/model work.
    for frame in selected:
        image_path(image_dir, frame['name'])
        camera_matrix(cameras[frame['camera_id']])
    geometry_input = mesh_path if source == 'mesh' else pcd_path
    if not geometry_input:
        raise ValueError(f'{source}_path is required for projection source {source}')
    geometry_path = Path(geometry_input)
    if not geometry_path.is_file():
        raise FileNotFoundError(f'Missing {source} geometry: {geometry_path}')
    import open3d as o3d
    if source == 'mesh':
        mesh = o3d.io.read_triangle_mesh(str(geometry_path))
        if len(mesh.vertices) < 3 or not len(mesh.triangles):
            raise RuntimeError(f'Mesh contains no usable triangles: {geometry_path}')
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        points = None
    else:
        points = np.asarray(o3d.io.read_point_cloud(str(geometry_path)).points)
        points = points[np.isfinite(points).all(1)]
        if not len(points):
            raise RuntimeError(f'Point cloud contains no finite points: {geometry_path}')
    for frame in selected:
        camera = cameras[frame['camera_id']]
        width, height = int(camera['width']), int(camera['height'])
        k, w2c = camera_matrix(camera), world_to_camera(frame)
        if source == 'mesh':
            depth = raycast_mesh_depth(o3d, scene, w2c, k, width, height,
                                      depth_min, depth_max, mesh_max_normal_angle, raycast_threads)
        else:
            depth = zbuffer_project_points(points, w2c, k, width, height, depth_min,
                                            depth_max, point_chunk_size, splat_radius)
        if sparsify_stride > 1:
            sparse = np.zeros_like(depth)
            sparse[::sparsify_stride, ::sparsify_stride] = depth[::sparsify_stride, ::sparsify_stride]
            depth = sparse
        stats = summarize_depth(depth)
        key = depth_key(frame['name'])
        if stats['valid_pixels'] < min_valid_pixels:
            raise RuntimeError(f'Projected geometry has insufficient anchors for {key}: '
                               f"{stats['valid_pixels']} < {min_valid_pixels}")
        save_depth_three_formats(depth, key, output)
        summary['frame_stats'].append({'key': key, 'stem': key, 'image_name': frame['name'], **stats})
    summary['num_processed'] = len(selected)
    summary['num_selected'] = len(selected)
    summary['frame_keys'] = [row['key'] for row in summary['frame_stats']]
    output.mkdir(parents=True, exist_ok=True)
    (output / 'projection_summary.json').write_text(json.dumps(summary, indent=2))
    return summary
