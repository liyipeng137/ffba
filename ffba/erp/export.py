"""Align LoopMap camera-Z to an optimized panorama rig and export a KIRI scene."""

import shutil
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
from pathlib import Path

import cv2
import numpy as np
import pycolmap as pc
from scipy.spatial import cKDTree


def filter_final_points(model):
    """Recheck the 1° angle after BA and remove points farther than 10D from every camera."""
    pc.ObservationManager(model).filter_points3D_with_small_triangulation_angle(
        1.0, set(model.points3D)
    )
    if not model.num_points3D():
        return
    # Include all registered views, even those with no surviving observations.
    centers = np.array([im.projection_center() for im in model.images.values() if im.has_pose])
    if not len(centers):
        return
    if not np.isfinite(centers).all():
        raise ValueError("Expected finite registered camera centers")
    radii = np.linalg.norm(centers - np.median(centers, axis=0), axis=1)
    diameter = 2 * np.quantile(radii, 0.9)
    if diameter <= np.finfo(float).eps * radii.max():
        return
    ids = list(model.points3D)
    xyz = np.array([model.points3D[i].xyz for i in ids])
    nearest = cKDTree(centers).query(xyz)[0]
    for index in np.flatnonzero(nearest > 10 * diameter):
        model.delete_point3D(ids[index])


def _depth_scale(model, depths):
    """Fit FFBA's global log-median scale using distinct rig capture times."""
    images = {i: im for i, im in model.images.items() if im.has_pose}
    observations = defaultdict(list)
    xyz = np.empty((model.num_points3D(), 3))
    for index, (point_id, point) in enumerate(model.points3D.items()):
        if point.track.length() < 3:
            continue
        xyz[index] = point.xyz
        for obs in point.track.elements:
            image = images.get(obs.image_id)
            if image is None or not 0 <= obs.point2D_idx < len(image.points2D):
                continue
            kp = image.point2D(obs.point2D_idx)
            if kp.point3D_id == point_id:
                observations[obs.image_id].append((index, *kp.xy))

    # A point in a face overlap can have two valid projections but only one baseline.
    support = np.zeros(len(xyz), dtype=np.int32)
    samples = {}
    ordered = sorted(images.values(), key=lambda im: (im.frame_id, im.image_id))
    for _, faces in groupby(ordered, key=lambda im: im.frame_id):
        seen = np.zeros(len(xyz), dtype=bool)
        for image in faces:
            rows = np.asarray(observations.pop(image.image_id, []), dtype=float).reshape(-1, 3)
            ids = rows[:, 0].astype(np.int64)
            camera = image.camera
            wh = np.array([camera.width, camera.height])
            pose = image.cam_from_world().matrix()
            local = xyz[ids] @ pose[:, :3].T + pose[:, 3]
            z = local[:, 2]
            with np.errstate(invalid="ignore", divide="ignore"):
                uv = (local @ camera.calibration_matrix().T)[:, :2] / z[:, None]
            valid = (z > 0) & np.isfinite(z)
            valid &= ((uv >= 0) & (uv < wh)).all(axis=1)
            valid &= ((rows[:, 1:] >= 0) & (rows[:, 1:] < wh)).all(axis=1)
            valid &= np.linalg.norm(uv - rows[:, 1:], axis=1) <= 4.0
            unique, first = np.unique(ids[valid], return_index=True)
            seen[unique] = True
            samples[image.image_id] = (unique, uv[valid][first] / wh, z[valid][first])
        support += seen

    reports, ratios, fit = [], [], []
    for image in ordered:
        if image.image_id not in depths:
            continue
        ids, uv, z = samples[image.image_id]
        good = support[ids] >= 3
        depth = depths[image.image_id]
        # COLMAP corners -> low-grid pixel centers: subtract 0.5 then round nearest.
        x, y = np.floor(uv[good] * depth.shape[::-1]).astype(np.int64).T
        pred = depth[y, x].astype(np.float64)
        valid = np.isfinite(pred) & (pred > 0)
        log_ratio = np.log(z[good][valid]) - np.log(pred[valid])
        ratios.append(log_ratio)
        median = float(np.median(log_ratio)) if len(log_ratio) else None
        if len(log_ratio) >= 8:
            fit.append(median)
        reports.append(
            {
                "image_name": image.name,
                "image_id": image.image_id,
                "frame_id": image.frame_id,
                "n_anchors": len(log_ratio),
                "candidate_scale": float(np.exp(median)) if median is not None else None,
                "used_for_scale": len(log_ratio) >= 8,
            }
        )
    if not fit:
        raise ValueError("No face has eight valid depth anchors supported by three rig frames")
    log_scale = float(np.median(fit))
    for report, values in zip(reports, ratios, strict=True):
        signed = median = p90 = None
        if values.size:
            # Per-face residuals relative to the final sparse camera-Z.
            residual = np.expm1(log_scale - values)
            signed = float(np.median(residual))
            median, p90 = np.percentile(np.abs(residual), [50, 90]).tolist()
        report.update(signed_median_rel=signed, median_rel=median, p90_rel=p90)
    return {
        "global_scale": float(np.exp(log_scale)),
        "scale_fit_views": len(fit),
        "num_anchors": sum(map(len, ratios)),
        "frames": reports,
    }


def _aligned_depth(raw, scale):
    return np.where(np.isfinite(raw) & (raw > 0), raw * scale, 0).astype(np.float32)


def _write_view(image, images_dir, output, z):
    shutil.copyfile(images_dir / image.name, output / "images" / image.name)
    if z is not None:
        size = (image.camera.width, image.camera.height)
        full = cv2.resize(z, size, interpolation=cv2.INTER_NEAREST_EXACT)
        np.save(output / "depth" / (Path(image.name).stem + ".npy"), full)


def _fuse(model, images_dir, depths, scale, output, voxel_size, tsdf_points):
    import open3d as o3d

    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel_size,
        sdf_trunc=3 * voxel_size,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )

    def prepare(image):
        path = images_dir / image.name
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        camera = image.camera
        size = (camera.width, camera.height)
        if bgr is None or bgr.shape[1::-1] != size:
            raise ValueError(f"Missing or incorrectly sized work RGB: {path}")
        raw = depths.get(image.image_id)
        z = _aligned_depth(raw, scale) if raw is not None else None
        _write_view(image, images_dir, output, z)
        if z is None:
            return None
        h, w = z.shape
        rgb = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
        k = camera.calibration_matrix()
        k[0] *= w / camera.width
        k[1] *= h / camera.height
        k[:2, 2] -= 0.5
        pose = np.eye(4)
        pose[:3] = image.cam_from_world().matrix()
        return cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB), z, k, pose

    images = sorted((im for im in model.images.values() if im.has_pose), key=lambda im: im.image_id)
    # Keep a bounded number of decoded RGB-D views resident, integrate in frame order.
    with ThreadPoolExecutor(max_workers=4) as workers:
        for start in range(0, len(images), 8):
            for prepared in workers.map(prepare, images[start : start + 8]):
                if prepared is None:
                    continue
                rgb, z, k, pose = prepared
                h, w = z.shape
                z[z <= 0.05] = 0
                rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                    o3d.geometry.Image(rgb),
                    o3d.geometry.Image(z),
                    depth_scale=1.0,
                    depth_trunc=50.0,
                    convert_rgb_to_intensity=False,
                )
                intrinsic = o3d.camera.PinholeCameraIntrinsic(
                    w, h, k[0, 0], k[1, 1], k[0, 2], k[1, 2]
                )
                volume.integrate(rgbd, intrinsic, pose)

    mesh = volume.extract_triangle_mesh()
    if not mesh.has_triangles() or not mesh.has_vertex_colors():
        raise RuntimeError("TSDF fusion produced no colored surface")
    labels, counts, _ = mesh.cluster_connected_triangles()
    mesh.remove_triangles_by_mask(np.asarray(labels) != np.argmax(counts))
    mesh.remove_unreferenced_vertices()
    if len(mesh.vertices) >= tsdf_points:
        selected = np.random.default_rng(0).choice(len(mesh.vertices), tsdf_points, replace=False)
        points = np.asarray(mesh.vertices)[selected]
        colors = np.asarray(mesh.vertex_colors)[selected]
    else:
        o3d.utility.random.seed(0)
        cloud = mesh.sample_points_uniformly(number_of_points=tsdf_points)
        points = np.asarray(cloud.points)
        colors = np.asarray(cloud.colors)
    return points, np.rint(np.clip(colors, 0, 1) * 255).astype(np.uint8)


def _write_ply(model, path):
    """Include zero normals required by the KIRI Gaussian loader."""
    fields = [(key, "<f4") for key in ("x", "y", "z", "nx", "ny", "nz")]
    fields.extend((key, "u1") for key in ("red", "green", "blue"))
    vertices = np.zeros(model.num_points3D(), dtype=fields)
    for i, point in enumerate(model.points3D.values()):
        vertices[i] = (*point.xyz, 0, 0, 0, *point.color)
    header = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {len(vertices)}",
    ]
    for name, kind in fields:
        header.append(f"property {'float' if kind == '<f4' else 'uchar'} {name}")
    with path.open("wb") as file:
        file.write(("\n".join(header) + "\nend_header\n").encode("ascii"))
        vertices.tofile(file)


def _training_model(reconstruction):
    """Keep six camera IDs for MRNF vignetting, with the actual pose of every face."""
    if reconstruction.num_rigs() == 1:
        return pc.Reconstruction(reconstruction)

    # The independent rig sensors in refined/ carry per-capture extrinsics.
    # For training, bake those into the image poses and share K per direction.
    model = pc.Reconstruction()
    for camera_id in range(1, 7):
        model.add_camera_with_trivial_rig(pc.Camera(reconstruction.cameras[camera_id].todict()))
    for idx, src in reconstruction.images.items():
        image = pc.Image(
            image_id=idx, name=src.name, points2D=src.points2D, camera_id=(idx - 1) % 6 + 1
        )
        model.add_image_with_trivial_frame(image, src.cam_from_world())
    for pid, point in reconstruction.points3D.items():
        model.add_point3D_with_id(pid, point)
    return model


def export_scene(
    reconstruction, images_dir, depths, output, *, voxel_size=0.02, tsdf_points=200000,
    backproject=False,
):
    """Keep colored BA tracks and add either TSDF or backprojected surface points."""
    if voxel_size <= 0 or tsdf_points < 1:
        raise ValueError("TSDF voxel size and point budget must be positive")
    output, images_dir = Path(output), Path(images_dir)
    start = time.perf_counter()
    report = _depth_scale(reconstruction, depths)
    aligned = time.perf_counter()
    model = _training_model(reconstruction)
    sparse = output / "sparse" / "0"
    for directory in (output / "images", output / "depth", sparse):
        directory.mkdir(parents=True, exist_ok=True)
    if backproject:
        from sfm_tools.pointcloud.backproject import backproject_point_cloud

        # Only horizontal faces have depth. Keep the real BA tracks on the model.
        maps = {
            Path(model.images[i].name).stem: {"depth": _aligned_depth(raw, report["global_scale"])}
            for i, raw in depths.items()
        }
        xyz, rgb = backproject_point_cloud(model, images_dir, maps)
        method = "backproject"
    else:
        xyz, rgb = _fuse(
            model, images_dir, depths, report["global_scale"], output, voxel_size, tsdf_points
        )
        method = "tsdf"
    fused = time.perf_counter()
    empty = pc.Track()
    for point, color in zip(xyz, rgb, strict=True):
        model.add_point3D(point, empty, color)
    if backproject:
        # Match sfm-tools' ColmapScaleNormalizer after fusion. FFBA writes .npy
        # directly, so apply the same scale to Z before saving the training views.
        transform = model.normalize(
            fixed_scale=False, extent=10.0, min_percentile=0.1, max_percentile=0.9, use_images=True
        )
        scale = float(transform.scale)

        def write_normalized(image):
            entry = maps.get(Path(image.name).stem)
            z = entry["depth"] * scale if entry is not None else None
            _write_view(image, images_dir, output, z)

        with ThreadPoolExecutor(max_workers=4) as workers:
            list(workers.map(write_normalized, model.images.values()))
        details = {"normalization": {"scale": scale, "translation": transform.translation.tolist()}}
    else:
        details = {"voxel_size": voxel_size}
    model.write_binary(str(sparse))
    _write_ply(model, sparse / "points3D.ply")
    return {
        "depth_alignment": report,
        "sparse_points": reconstruction.num_points3D(),
        f"{method}_points": len(xyz),
        **details,
        "total_points": model.num_points3D(),
        "timing": {
            "alignment": aligned - start,
            f"rgb_depth_and_{method}": fused - aligned,
            "merge_and_write": time.perf_counter() - fused,
        },
    }
