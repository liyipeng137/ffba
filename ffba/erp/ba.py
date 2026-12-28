"""Rig BA with optionally bounded face centres and small axis-angle corrections."""

import gc
import math
import time

import numpy as np


def _observations(reconstruction, sift_counts, parents):
    """Keep separate frame, face and landmark IDs even when COLMAP IDs have gaps."""
    from ffba.erp.scene import FACE_FROM_RIG

    images = dict(reconstruction.images.items())
    camera = reconstruction.cameras[1]
    center = camera.params[1:3]
    if reconstruction.num_images() != 6 * reconstruction.num_frames():
        raise ValueError("Expected six face images per ERP frame")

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
                track.append((image.frame_id, (image.image_id - 1) % 6, uv[0], uv[1], learned))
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
    poses = np.stack([parents[i - 1].params for i in frame_ids])
    # PyCOLMAP stores [qx,qy,qz,qw,tx,ty,tz], PyPose uses [tx,ty,tz,qx,qy,qz,qw].
    poses = np.roll(poses, 3, axis=1)
    rows = np.asarray(observations)
    frames, points, faces = rows[:, :3].astype(np.int64).T
    xy = rows[:, 3:5] - center
    return (
        frame_ids,
        point_ids,
        poses,
        np.asarray(xyz),
        frames,
        points,
        FACE_FROM_RIG[faces],
        faces,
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
    offsets=None,
    rotate=False,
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
    if rotate and offsets is None:
        raise ValueError("Face rotation needs a soft rig")
    residual = "weighted_pinhole" if rotate else "spherical_chord"
    parents = (
        offsets.parents(reconstruction)
        if offsets is not None
        else [
            reconstruction.frames[i + 1].rig_from_world for i in range(reconstruction.num_frames())
        ]
    )
    frame_ids, point_ids, poses, xyz, frames, points, rotations, faces, xy, learned = _observations(
        reconstruction, sift_counts, parents
    )
    mode = "matrix-free" if matrix_free_normal else "explicit"
    print(f"BAE {mode}: {len(point_ids)} points, {len(frames)} observations", flush=True)
    fixed, anchors = _gauge(frame_ids, poses, frames, points)
    start_focal = next(iter(reconstruction.cameras.values())).focal_length
    # Distribute one global log-focal prior over all observation blocks.
    prior = 1 / (math.sqrt(len(frames)) * focal_prior_sigma)

    def project(predicted, centered, log_scale):
        focal = nominal_focal * log_scale.exp()
        if not rotate:
            measured = torch.cat((centered, focal), dim=-1)
            return nominal_focal * (
                torch.nn.functional.normalize(predicted, dim=-1)
                - torch.nn.functional.normalize(measured, dim=-1)
            )
        z = predicted[..., 2:]
        pixel = predicted[..., :2] * focal / z.clamp_min(1e-6) - centered
        # cos(theta)**1.5, with fixed nominal K so fitting focal cannot reduce the weight.
        radius2 = (centered / nominal_focal).square().sum(-1, keepdim=True)
        pixel = pixel * (1 + radius2).pow(-0.75)
        pixel = torch.where(z > 1e-6, pixel, 1000 * (1 - z))
        return torch.cat((pixel, torch.zeros_like(z)), dim=-1)

    @psjac
    def rigid_residual(point, pose, log_scale, face, centered):
        local = pp.SE3(pose).Act(point)
        predicted = torch.einsum("...ij,...j->...i", face, local)
        return torch.cat((project(predicted, centered, log_scale), log_scale * prior), dim=-1)

    def tensor(array):
        return torch.as_tensor(array, dtype=torch.float64, device=device)

    source_weight = tensor(np.where(learned, 0.2, 1.0))
    count = len(frames)
    if offsets is not None:
        nfaces = len(offsets.values) * 6
        dims = 6 if rotate else 3
        translation = offsets.distance * offsets.translation_limit
        limits = np.array([translation] * 3 + [offsets.rotation_limit] * 3)[:dims]
        normalized = offsets.values.reshape(-1, 6)[:, :dims] / limits
        # Invert the bounded parameterization to preserve the last accepted pose.
        initial_offsets = normalized / np.sqrt(np.maximum(1 - normalized**2, 1e-12))
        face_ids = (np.asarray(frame_ids)[frames] - 1) * 6 + faces
        # Append one 3-vector prior per face and active block, plus one focal prior.
        # Constant dummy inputs keep every row compatible with BAE's block vmap.
        blocks = dims // 3
        extra = blocks * nfaces + 1
        row_type = np.repeat(np.arange(1, blocks + 1), nfaces)
        prior_rows = np.concatenate([np.zeros(count, dtype=int), row_type, [3]])[:, None]
        data_extra = {
            "face_ids": torch.as_tensor(
                np.r_[face_ids, np.tile(np.arange(nfaces), blocks), 0],
                dtype=torch.long,
                device=device,
            ),
            "prior_rows": torch.as_tensor(prior_rows, device=device),
        }

    @psjac
    def soft_residual(point, pose, log_scale, face, centered, raw_delta, row):
        unit = raw_delta * torch.rsqrt(1 + raw_delta.square())
        local = pp.SE3(pose).Act(point) - translation * unit[..., :3]
        if rotate:
            w = unit[..., 3:] * offsets.rotation_limit
            angle = torch.linalg.vector_norm(w, dim=-1, keepdim=True)
            cross = torch.linalg.cross(w, local)
            local = (
                local
                + torch.sinc(angle / math.pi) * cross
                + 0.5 * torch.sinc(angle / (2 * math.pi)).square() * torch.linalg.cross(w, cross)
            )
        predicted = torch.einsum("...ij,...j->...i", face, local)
        obs = project(predicted, centered, log_scale)
        # One Gaussian prior per face and active block, sigma = axis limit / 3.
        penalty = 3 * unit[..., :3]
        if rotate:
            penalty = torch.where(row == 2, 3 * unit[..., 3:], penalty)
        f_penalty = torch.cat((log_scale / focal_prior_sigma, torch.zeros_like(centered)), dim=-1)
        penalty = torch.where(row == 3, f_penalty, penalty)
        return torch.where(row == 0, obs, penalty)

    class RigBA(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.pose = pp.Parameter(tensor(poses), sjac=True)
            self.pose.trim_SE3_grad = True
            self.pose.fixed_dof_mask = torch.as_tensor(fixed, dtype=torch.bool, device=device)
            self.xyz = pp.Parameter(tensor(xyz), sjac=True)
            initial = tensor([[math.log(start_focal / nominal_focal)]])
            self.log_scale = pp.Parameter(initial, sjac=True)
            if offsets is not None:
                self.delta = pp.Parameter(tensor(initial_offsets), sjac=True)

        def raw(self, data):
            args = (
                self.xyz[data["points"]],
                self.pose[data["frames"]],
                self.log_scale[data["focal_indices"]],
                data["rotations"],
                data["xy"],
            )
            if offsets is None:
                return rigid_residual(*args)
            return soft_residual(*args, self.delta[data["face_ids"]], data["prior_rows"])

        def forward(self, data=None, **kwargs):
            result = self.raw(kwargs if data is None else data)
            values = result.tensor().detach()
            norm = torch.linalg.vector_norm(values[:count, :3], dim=1, keepdim=True)
            weight = (source_weight[:, None] * huber_px / norm.clamp_min(huber_px)).sqrt()
            if offsets is not None:
                weight = torch.cat((weight, weight.new_ones((extra, 1))), dim=0)
            else:
                weight = torch.cat((weight.expand(-1, 3), torch.ones_like(weight)), dim=-1)
            return result * weight

    rows = np.arange(count)
    if offsets is not None:
        rows = np.concatenate([rows, np.zeros(extra, dtype=int)])
    data = {
        "frames": torch.as_tensor(frames[rows], device=device),
        "points": torch.as_tensor(points[rows], device=device),
        "focal_indices": torch.zeros(len(rows), dtype=torch.long, device=device),
        "rotations": tensor(rotations[rows]),
        "xy": tensor(xy[rows]),
    }
    if offsets is not None:
        data.update(data_extra)
    model = RigBA()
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
        norm = torch.linalg.vector_norm(values[:count, :3], dim=1)
        penalties = values[count:] if offsets is not None else values[:, 3:]
        loss = (
            (source_weight * norm * norm.clamp_max(huber_px)).sum() + penalties.square().sum()
        ) / count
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
        raise RuntimeError("Rig BAE returned non-finite geometry")

    for frame_id, pose in zip(frame_ids, output_poses, strict=True):
        rotation = pycolmap.Rotation3d(pose[3:] / np.linalg.norm(pose[3:]))
        parents[frame_id - 1] = pycolmap.Rigid3d(rotation, pose[:3])
        if offsets is None:
            reconstruction.frames[frame_id].rig_from_world = parents[frame_id - 1]
    if offsets is not None:
        raw = model.delta.detach().cpu().numpy()
        if not np.all(np.isfinite(raw)):
            raise RuntimeError("BAE returned non-finite local corrections")
        offsets.values.reshape(-1, 6)[:, :dims] = limits * raw / np.sqrt(1 + raw**2)
        offsets.apply(reconstruction, parents)
    for point_id, coordinates in zip(point_ids, output_points, strict=True):
        reconstruction.points3D[point_id].xyz = coordinates
    for camera in reconstruction.cameras.values():
        camera.focal_length = focal
    reconstruction.update_point_3d_errors()
    return {
        "backend": "bae",
        "matrix_free_normal": matrix_free_normal,
        "residual": residual,
        "local_dof": 0 if offsets is None else dims,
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
