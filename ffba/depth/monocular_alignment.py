"""Sparse camera-Z anchors on the final reconstruction grid."""
from collections import defaultdict

import numpy as np

from .colmap import qvec2rotmat
from .projection import camera_matrix


def build_sparse_anchor_index(cameras, images, points, *, min_track_views,
                              max_reprojection_error, grid_size=8):
    """Index unique reciprocal multi-view points at their final projections.

    Several keypoints in one image may name the same 3D point. They count as
    one anchor and one supporting view. The best reciprocal keypoint controls
    the reprojection gate; depth sampling uses the final geometric projection.
    """
    by_image = defaultdict(list)
    for point_id, point in points.items():
        xyz = np.asarray(point['xyz'], dtype=np.float64)
        if xyz.shape != (3,) or not np.isfinite(xyz).all():
            continue
        reciprocal = defaultdict(set)
        for image_id, point2d in zip(point['track_image_ids'],
                                     point['track_p2d_idx'], strict=True):
            image_id, point2d = int(image_id), int(point2d)
            image = images.get(image_id)
            if image is None or not 0 <= point2d < len(image['point3D_ids']):
                continue
            if int(image['point3D_ids'][point2d]) != int(point_id):
                continue
            xy = np.asarray(image['xys'][point2d], dtype=np.float64)
            camera = cameras[image['camera_id']]
            if (xy.shape != (2,) or not np.isfinite(xy).all()
                    or not 0 <= xy[0] < camera['width']
                    or not 0 <= xy[1] < camera['height']):
                continue
            reciprocal[image_id].add(point2d)
        if len(reciprocal) < min_track_views:
            continue
        for image_id, indices in reciprocal.items():
            by_image[image_id].append((int(point_id), xyz, sorted(indices)))

    result = {}
    for image_id, image in images.items():
        camera = cameras[image['camera_id']]
        k = camera_matrix(camera)
        width, height = int(camera['width']), int(camera['height'])
        rotation = qvec2rotmat(image['qvec'])
        translation = np.asarray(image['tvec'], dtype=np.float64)
        if translation.shape != (3,) or not np.isfinite(translation).all():
            raise ValueError(f'Invalid final pose for {image["name"]}')
        candidates = by_image[image_id]
        rows = []
        for point_id, xyz, indices in candidates:
            camera_xyz = rotation @ xyz + translation
            z = float(camera_xyz[2])
            if not np.isfinite(z) or z <= 0:
                continue
            projected = k @ camera_xyz
            uv = projected[:2] / projected[2]
            if (not np.isfinite(uv).all() or not 0 <= uv[0] < width
                    or not 0 <= uv[1] < height):
                continue
            observed = np.asarray(image['xys'], dtype=np.float64)[indices]
            error = float(np.linalg.norm(observed - uv, axis=1).min())
            if error > max_reprojection_error:
                continue
            gx, gy = np.floor(uv * grid_size / [width, height]).astype(int)
            rows.append((point_id, uv, z, gy * grid_size + gx, error))
        rows.sort(key=lambda row: row[0])
        result[image_id] = {
            'image_id': int(image_id), 'image_name': image['name'],
            'width': width, 'height': height,
            'point_ids': np.asarray([row[0] for row in rows], dtype=np.int64),
            'uv': np.asarray([row[1] for row in rows], dtype=np.float64).reshape(-1, 2),
            'target_z': np.asarray([row[2] for row in rows], dtype=np.float64),
            'grid_cells': np.asarray([row[3] for row in rows], dtype=np.int64),
            'reprojection_error': np.asarray([row[4] for row in rows], dtype=np.float64),
            'num_candidate_points': len(candidates),
        }
    return result
