"""Spherical bundle adjustment for a central panorama rig with fixed face rotations."""

import gc
import math
import time

import numpy as np


def _observations(reconstruction, sift_counts):
    """Keep separate frame, face and landmark IDs even when COLMAP IDs have gaps."""
    if reconstruction.num_rigs() != 1 or reconstruction.num_cameras() != 6:
        raise ValueError("ERP bundle adjustment requires one six-face rig")
    rig = next(iter(reconstruction.rigs.values()))
    images = dict(reconstruction.images.items())
    face_index, rotations, principal = {}, [], []
    for camera_id, camera in reconstruction.cameras.items():
        if camera.model_name != "SIMPLE_PINHOLE":
            raise ValueError("ERP faces require SIMPLE_PINHOLE cameras")
        rotation = np.eye(3)
        if not rig.is_ref_sensor(camera.sensor_id):
            transform = rig.sensor_from_rig(camera.sensor_id)
            if np.linalg.norm(transform.translation) > 1e-9:
                raise ValueError("ERP faces must share a projection center")
            rotation = transform.rotation.matrix()
        face_index[camera_id] = len(rotations)
        rotations.append(rotation)
        principal.append(camera.params[1:3].copy())

    frame_index, point_ids, xyz, observations = {}, [], [], []
    for point_id, point in reconstruction.points3D.items():
        if not np.isfinite(point.xyz).all():
            continue
        track = []
        for element in point.track.elements:
            image = images[element.image_id]
            uv = image.point2D(element.point2D_idx).xy
            if image.has_pose and np.isfinite(uv).all():
                learned = bool(sift_counts) and element.point2D_idx >= sift_counts[image.image_id]
                track.append((image.frame_id, face_index[image.camera_id], uv[0], uv[1], learned))
        if len({row[0] for row in track}) < 2:
            continue
        for frame_id, face, u, v, learned in track:
            frame = frame_index.setdefault(frame_id, len(frame_index))
            observations.append((frame, len(point_ids), face, u, v, learned))
        point_ids.append(point_id)
        xyz.append(point.xyz)
    if not observations:
        raise ValueError("ERP bundle adjustment requires cross-frame tracks")

    frame_ids = list(frame_index)
    poses = np.stack([reconstruction.frames[i].rig_from_world.params for i in frame_ids])
    # PyCOLMAP stores [qx,qy,qz,qw,tx,ty,tz], PyPose uses [tx,ty,tz,qx,qy,qz,qw].
    poses = np.roll(poses, 3, axis=1)
    rows = np.asarray(observations)
    frames, points, faces = rows[:, :3].astype(np.int64).T
    xy = rows[:, 3:5] - np.asarray(principal)[faces]
    return (
        frame_ids,
        point_ids,
        poses,
        np.asarray(xyz),
        frames,
        points,
        np.asarray(rotations)[faces],
        xy,
        rows[:, 5],
    )


def _gauge(frame_ids, poses, frames, points):
    """Anchor a well-supported pose and one translation DOF per connected component."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial.transform import Rotation

    incidence = csr_matrix((np.ones(len(frames)), (frames, points)))
    incidence.data.fill(1)
    shared = (incidence @ incidence.T).toarray()
    count, labels = connected_components(shared, directed=False)
    rotations = Rotation.from_quat(poses[:, 3:]).as_matrix()
    centers = -np.einsum("nji,nj->ni", rotations, poses[:, :3])
    support = shared.diagonal()
    mask = np.zeros((len(frame_ids), 6), dtype=bool)
    mask[support < 6] = True
    anchors = []
    for component in range(count):
        ids = np.flatnonzero(labels == component)
        first = ids[support[ids].argmax()]
        mask[first] = True
        baseline = centers[first] - centers
        length = np.linalg.norm(baseline, axis=1)
        candidates = ids[(length[ids] > 1e-9) & (shared[first, ids] > 0)]
        if not len(candidates):
            raise ValueError("ERP bundle adjustment requires a nonzero baseline")
        # Prefer a long baseline among rig frames with substantial shared support.
        overlap = shared[first, candidates]
        candidates = candidates[overlap >= 0.5 * overlap.max()]
        second = candidates[length[candidates].argmax()]
        direction = rotations[second] @ baseline[second]
        axis = int(np.abs(direction).argmax())
        mask[second, axis] = True
        anchors.append(
            {
                "fixed_frame": frame_ids[first],
                "scale_frame": frame_ids[second],
                "translation_axis": axis,
            }
        )
    return mask, anchors


def bundle_adjust_rig(
    reconstruction,
    *,
    nominal_focal,
    device="cuda",
    sift_counts=None,
    matrix_free_normal=True,
):
    """Refine registered rig poses and points in place, returning JSON-ready statistics.

    Angular errors use the chord of two unit bearings, scaled by the *nominal*
    focal so changing the fitted focal cannot rescale the robust loss threshold.
    """
    import pycolmap
    import pypose as pp
    import torch
    from bae.optim import LM
    from bae.utils.pysolvers import PCG
    from pypose.autograd.function import psjac

    started = time.perf_counter()
    if torch.device(device).type == "cuda":
        # Release matching and previous solver buffers, including cyclic references.
        gc.collect()
        with torch.cuda.device(device):
            torch.cuda.empty_cache()
    iterations = 20
    huber_px = 2.0
    focal_prior_sigma = 0.01
    frame_ids, point_ids, poses, xyz, frames, points, rotations, xy, learned = _observations(
        reconstruction, sift_counts
    )
    mode = "matrix-free" if matrix_free_normal else "explicit"
    print(f"BAE {mode}: {len(point_ids)} points, {len(frames)} observations", flush=True)
    fixed, anchors = _gauge(frame_ids, poses, frames, points)
    start_focal = next(iter(reconstruction.cameras.values())).focal_length
    # Distribute one global log-focal prior over all observation blocks.
    prior = 1 / (math.sqrt(len(frames)) * focal_prior_sigma)

    @psjac
    def residual_fn(point, pose, log_scale, face_from_rig, centered):
        local = pp.SE3(pose).Act(point)
        predicted = torch.einsum("...ij,...j->...i", face_from_rig, local)
        measured = torch.cat((centered, nominal_focal * log_scale.exp()), dim=-1)
        # Rotating both unit rays into the face leaves the chord length unchanged.
        chord = nominal_focal * (
            torch.nn.functional.normalize(predicted, dim=-1)
            - torch.nn.functional.normalize(measured, dim=-1)
        )
        return torch.cat((chord, log_scale * prior), dim=-1)

    def tensor(array):
        return torch.as_tensor(array, dtype=torch.float64, device=device)

    source_weight = tensor(np.where(learned, 0.2, 1.0))

    class SphericalRig(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.pose = pp.Parameter(tensor(poses), sjac=True)
            self.pose.trim_SE3_grad = True
            self.pose.fixed_dof_mask = torch.as_tensor(fixed, dtype=torch.bool, device=device)
            self.xyz = pp.Parameter(tensor(xyz), sjac=True)
            initial = tensor([[math.log(start_focal / nominal_focal)]])
            self.log_scale = pp.Parameter(initial, sjac=True)

        def raw(self, data):
            return residual_fn(
                self.xyz[data["points"]],
                self.pose[data["frames"]],
                self.log_scale[data["focal_indices"]],
                data["rotations"],
                data["xy"],
            )

        def forward(self, data=None, **kwargs):
            residual = self.raw(kwargs if data is None else data)
            values = residual.tensor().detach()
            norm = torch.linalg.vector_norm(values[..., :3], dim=-1, keepdim=True)
            weight = (source_weight[:, None] * huber_px / norm.clamp_min(huber_px)).sqrt()
            weight = torch.cat((weight.expand(-1, 3), torch.ones_like(weight)), dim=-1)
            return residual * weight

    data = {
        "frames": torch.as_tensor(frames, device=device),
        "points": torch.as_tensor(points, device=device),
        "focal_indices": torch.zeros(len(frames), dtype=torch.long, device=device),
        "rotations": tensor(rotations),
        "xy": tensor(xy),
    }
    model = SphericalRig()
    solver = PCG(tol=1e-4, maxiter=250)
    if matrix_free_normal:
        from ffba.erp.bae_normal import _MatrixFreePCG

        solver = _MatrixFreePCG(solver)
    optimizer = LM(
        model,
        matrix_free_normal=matrix_free_normal,
        strategy=pp.optim.strategy.TrustRegion(up=2.0, down=0.5**4),
        solver=solver,
        reject=30,
    )

    @torch.no_grad()
    def metrics():
        values = model.raw(data).tensor()
        norm = torch.linalg.vector_norm(values[:, :3], dim=1)
        loss = (
            source_weight * norm * norm.clamp_max(huber_px) + values[:, 3:].square().sum(dim=1)
        ).mean()
        return {
            "mean_px": float(norm.mean()),
            "median_px": float(norm.median()),
            "p90_px": float(torch.quantile(norm, 0.9)),
            "loss": float(loss),
        }

    initial = metrics()
    for _ in range(iterations):
        optimizer.step(data)
    final = metrics()
    focal = nominal_focal * math.exp(model.log_scale.item())
    output_poses = model.pose.detach().cpu().numpy()
    output_points = model.xyz.detach().cpu().numpy()
    if not (
        math.isfinite(focal)
        and focal > 0
        and np.isfinite(output_poses).all()
        and np.isfinite(output_points).all()
        and math.isfinite(final["loss"])
    ):
        raise RuntimeError("Spherical BAE returned non-finite geometry")

    for frame_id, pose in zip(frame_ids, output_poses, strict=True):
        rotation = pycolmap.Rotation3d(pose[3:] / np.linalg.norm(pose[3:]))
        reconstruction.frames[frame_id].rig_from_world = pycolmap.Rigid3d(rotation, pose[:3])
    for point_id, coordinates in zip(point_ids, output_points, strict=True):
        reconstruction.points3D[point_id].xyz = coordinates
    for camera in reconstruction.cameras.values():
        camera.focal_length = focal
    reconstruction.update_point_3d_errors()
    return {
        "backend": "bae",
        "matrix_free_normal": matrix_free_normal,
        "residual": "spherical_chord",
        "iterations": int(iterations),
        "loma_observations": int(learned.sum()),
        "num_observations": len(frames),
        "num_points": len(point_ids),
        "num_pose_variables": len(frame_ids),
        "gauge": anchors,
        "fixed_frames": [
            i for i, locked in zip(frame_ids, fixed.all(axis=1), strict=True) if locked
        ],
        "nominal_focal": float(nominal_focal),
        "initial_focal": float(start_focal),
        "focal": float(focal),
        "initial": initial,
        "final": final,
        "seconds": time.perf_counter() - started,
    }
