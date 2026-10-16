"""BAE with one pose per capture and one optional shared rear-lens SE3."""

import gc
import time
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .geometry import view_rotations
from .scene import audit_rig, sensor_id, update_shared_back_extrinsic


class _ClampedNormalOperator:
    """Match explicit LM's diagonal replacement without materializing J.T @ J.

    The runtime operator already adds cumulative damping times its clamped
    diagonal. Its undamped J.T @ J still needs clamped_diag - raw_diag.
    Fixed gauge columns have zero RHS and no free-column coupling; their
    positive diagonal value cannot affect the free-coordinate solution.
    """

    def __init__(self, operator, correction):
        self.operator = operator
        self.correction = correction
        for name in ("device", "dtype", "layout", "shape", "ndim"):
            setattr(self, name, getattr(operator, name))

    def diagonal(self):
        return self.operator.diagonal()

    def matvec(self, vector):
        vector = vector.to(device=self.device, dtype=self.dtype)
        correction = self.correction if vector.ndim == 1 else self.correction[:, None]
        return self.operator.matvec(vector) + correction * vector

    def __matmul__(self, vector):
        return self.matvec(vector)

    @classmethod
    def __torch_function__(cls, function, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        if function is torch.matmul and len(args) >= 2 and isinstance(args[0], cls):
            result = args[0].matvec(args[1])
            if kwargs.get("out") is not None:
                kwargs["out"].copy_(result)
                return kwargs["out"]
            return result
        return NotImplemented


class _MatrixFreePCG(nn.Module):
    """Apply exact free-coordinate LM diagonal clamping before runtime PCG."""

    def __init__(self, solver, clamp_min=1e-6, clamp_max=1e32):
        super().__init__()
        self.solver = solver
        self.clamp_min, self.clamp_max = clamp_min, clamp_max
        self.correction_history = []

    def forward(self, operator, rhs, x=None, M=None):
        correction = getattr(operator, "_ffba_diagonal_correction", None)
        if correction is None:
            raw_diagonal = operator._compute_diag(operator.J)
            correction = operator._diag - raw_diagonal
            # Cache only the tensor, never a wrapper retaining its parent:
            # retaining J/J.T across LM iterations would waste GPU memory.
            operator._ffba_diagonal_correction = correction
            nonzero = raw_diagonal != 0
            self.correction_history.append({
                "num_parameters": len(raw_diagonal),
                "zero_jacobian_columns": int((~nonzero).sum()),
                "nonzero_columns_clamped_up": int((nonzero & (raw_diagonal < self.clamp_min)).sum()),
                "nonzero_columns_clamped_down": int((nonzero & (raw_diagonal > self.clamp_max)).sum()),
            })
        return self.solver(_ClampedNormalOperator(operator, correction), rhs, x=x, M=M)


def _release_cuda_cache(device, stage):
    if torch.device(device).type != "cuda":
        return None

    def snapshot():
        free, total = torch.cuda.mem_get_info(device)
        return {
            "allocated_bytes": int(torch.cuda.memory_allocated(device)),
            "reserved_bytes": int(torch.cuda.memory_reserved(device)),
            "driver_free_bytes": int(free),
            "total_bytes": int(total),
        }

    torch.cuda.synchronize(device)
    before = snapshot()
    collected = gc.collect()
    # cuSPARSE also allocates outside PyTorch. Return unused matching/Jacobian
    # buffers to the driver before those native allocations, on the chosen GPU.
    with torch.cuda.device(device):
        torch.cuda.empty_cache()
    after = snapshot()
    gib = 1024**3
    print(
        f"[RIG-BAE] CUDA {stage}: "
        f"reserved={before['reserved_bytes'] / gib:.2f} -> "
        f"{after['reserved_bytes'] / gib:.2f} GiB, "
        f"allocated={after['allocated_bytes'] / gib:.2f} GiB, "
        f"driver_free={after['driver_free_bytes'] / gib:.2f} GiB",
        flush=True,
    )
    return {"before": before, "after": after, "gc_collected": collected}


@dataclass
class RigProblem:
    camera_params: np.ndarray
    points_3d: np.ndarray
    camera_indices: np.ndarray
    point_indices: np.ndarray
    points_2d: np.ndarray
    view_rotations: np.ndarray
    rear_mask: np.ndarray
    intrinsics: np.ndarray
    image_ids: list
    real_point_ids: list
    virtual_point_ids: list
    back_params: np.ndarray


def collect_problem(reconstruction):
    from ffba.runtime import _ensure_gluemap_imports

    _ensure_gluemap_imports()
    from gluemap.estimators.bae_solver import _pose_params_pycolmap_to_bae

    point_ids, observations = [], []
    for point_id, point in sorted(reconstruction.points3D.items()):
        if not np.isfinite(point.xyz).all():
            continue
        point_index = len(point_ids)
        point_ids.append(point_id)
        for element in point.track.elements:
            image = reconstruction.images[element.image_id]
            xy = np.asarray(image.points2D[element.point2D_idx].xy)
            if not np.isfinite(xy).all():
                continue
            if not 1 <= image.camera_id <= 10:
                raise ValueError("Unexpected sensor in dual-fisheye rig")
            observations.append((image.frame_id, image.camera_id, point_index, xy))
    if not observations:
        raise ValueError("Rig BAE has no real observations")
    support = {}
    for frame_id, _, point_index, _ in observations:
        support.setdefault(frame_id, set()).add(point_index)
    # A weak/outlying first feedforward pose must be free to recover in BAE.
    # Reordering variables changes only the gauge anchor, never image identity.
    frame_ids = sorted(
        support, key=lambda frame_id: (-len(support[frame_id]), frame_id)
    )
    frame_index = {frame_id: index for index, frame_id in enumerate(frame_ids)}
    rotations = list(view_rotations().values())
    intrinsics = []
    for _, camera_id, _, _ in observations:
        camera = reconstruction.cameras[camera_id]
        if camera.model_name != "SIMPLE_PINHOLE":
            raise ValueError("Rig BAE requires fixed SIMPLE_PINHOLE work cameras")
        f, cx, cy = camera.params
        intrinsics.append([f, f, cx, cy])
    return RigProblem(
        camera_params=np.stack(
            [
                _pose_params_pycolmap_to_bae(
                    reconstruction.frames[i].rig_from_world.params
                )
                for i in frame_ids
            ]
        ),
        points_3d=np.stack([reconstruction.points3D[i].xyz for i in point_ids]),
        camera_indices=np.asarray([frame_index[o[0]] for o in observations]),
        point_indices=np.asarray([o[2] for o in observations]),
        points_2d=np.stack([o[3] for o in observations]),
        view_rotations=np.stack([rotations[(o[1] - 1) % 5].T for o in observations]),
        rear_mask=np.asarray([[o[1] >= 6] for o in observations]),
        intrinsics=np.asarray(intrinsics),
        image_ids=frame_ids,
        real_point_ids=point_ids,
        virtual_point_ids=[],
        back_params=_pose_params_pycolmap_to_bae(
            reconstruction.rigs[1].sensor_from_rig(sensor_id(6)).params
        )[None],
    )


def make_rig_model(runtime, optimize_extrinsics=True, huber_delta=1.0):
    pp = runtime.pp

    @runtime.psjac
    def residual_fn(points, poses, back_pose, rear_mask, rotations, intrinsics, xy):
        points_rig = pp.SE3(poses).Act(points)
        points_back = pp.SE3(back_pose).Act(points_rig)
        points_lens = torch.where(rear_mask, points_back, points_rig)
        points_view = torch.einsum("...ij,...j->...i", rotations, points_lens)
        z = points_view[..., 2:3]
        safe_z = torch.where(z > 1e-6, z, torch.ones_like(z))
        projected = (
            points_view[..., :2] / safe_z * intrinsics[..., :2] + intrinsics[..., 2:4]
        )
        residual = projected - xy
        # Behind-camera observations cannot reduce the objective to zero.
        return torch.where(z > 1e-6, residual, (1000 * (1 - z)).expand_as(residual))

    class RigResidual(nn.Module):
        def __init__(self, poses, points, back_pose):
            super().__init__()
            self.pose = pp.Parameter(poses, sjac=True)
            self.pose.trim_SE3_grad = True
            self.points_3d = pp.Parameter(points, sjac=True)
            if optimize_extrinsics:
                self.back_pose = pp.Parameter(back_pose, sjac=True)
                self.back_pose.trim_SE3_grad = True
            else:
                self.register_buffer("back_pose", back_pose)

        def raw(self, data):
            return residual_fn(
                self.points_3d[data["point_indices"]],
                self.pose[data["camera_indices"]],
                self.back_pose[data["back_indices"]],
                data["rear_mask"],
                data["view_rotations"],
                data["intrinsics"],
                data["points_2d"],
            )

        def forward(self, data=None, **kwargs):
            data = kwargs if data is None else {**data, **kwargs}
            residual = self.raw(data)
            if huber_delta > 0:
                value = (
                    residual.tensor().detach()
                    if hasattr(residual, "tensor")
                    else residual.detach()
                )
                norm = torch.linalg.norm(value, dim=-1, keepdim=True).clamp_min(1e-12)
                weight = torch.minimum(
                    torch.ones_like(norm), torch.sqrt(huber_delta / norm)
                )
                residual = residual * weight
            return residual

    return RigResidual


def bundle_adjust_rig(
    reconstruction,
    iterations=20,
    optimize_extrinsics=True,
    device="cuda",
    huber_delta=1.0,
    matrix_free_normal=False,
):
    memory_before_setup = _release_cuda_cache(device, "before setup")
    if torch.device(device).type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    from ffba.runtime import _ensure_gluemap_imports

    _ensure_gluemap_imports()
    from gluemap.estimators.bae_solver import (
        _attach_fixed_dof_mask,
        _build_bae_gauge_fix,
        _ensure_bae_runtime,
        _rigid3d_from_pycolmap_params,
    )

    problem = collect_problem(reconstruction)
    runtime = _ensure_bae_runtime()
    data = {}
    for name in (
        "camera_indices",
        "point_indices",
        "points_2d",
        "view_rotations",
        "rear_mask",
        "intrinsics",
    ):
        array = getattr(problem, name)
        dtype = (
            torch.bool
            if array.dtype == bool
            else torch.int64
            if name.endswith("indices")
            else torch.float64
        )
        data[name] = torch.as_tensor(array, dtype=dtype, device=device)
    data["back_indices"] = torch.zeros(
        len(problem.points_2d), dtype=torch.int64, device=device
    )
    model_class = make_rig_model(runtime, optimize_extrinsics, huber_delta)
    model = model_class(
        torch.as_tensor(problem.camera_params, dtype=torch.float64, device=device),
        torch.as_tensor(problem.points_3d, dtype=torch.float64, device=device),
        torch.as_tensor(problem.back_params, dtype=torch.float64, device=device),
    )
    pose_mask, point_mask, gauge = _build_bae_gauge_fix(problem, "two_cams")
    if gauge["applied"] != "two_cams":
        raise ValueError("Rig BAE requires a nondegenerate cross-time scale anchor")
    _attach_fixed_dof_mask(model.pose, pose_mask, device)
    _attach_fixed_dof_mask(model.points_3d, point_mask, device)
    strategy = runtime.pp.optim.strategy.TrustRegion(up=2.0, down=0.5**4)
    solver = runtime.PCG(tol=1e-4, maxiter=250)
    if matrix_free_normal:
        solver = _MatrixFreePCG(solver)
    optimizer = runtime.LM(
        model, strategy=strategy, solver=solver, reject=30,
        **({"matrix_free_normal": True} if matrix_free_normal else {}),
    )
    if matrix_free_normal:
        solver.clamp_min = optimizer.param_groups[0]["min"]
        solver.clamp_max = optimizer.param_groups[0]["max"]

    def metrics(model=model, data=data):
        with torch.no_grad():
            residual = model.raw(data)
            value = residual.tensor() if hasattr(residual, "tensor") else residual
            norm = torch.linalg.norm(value, dim=-1)
            weighted = model(data)
            weighted = weighted.tensor() if hasattr(weighted, "tensor") else weighted
            return {
                "mean_pixels": float(norm.mean()),
                "median_pixels": float(norm.median()),
                "p90_pixels": float(torch.quantile(norm, 0.9)),
                "weighted_mse": float((weighted**2).sum(-1).mean()),
            }

    before = metrics()
    history = []
    started = time.time()
    for iteration in range(iterations):
        optimizer.step(data)
        current = metrics()
        history.append(current)
        print(f"[RIG-BAE] {iteration + 1}/{iterations}: {current}", flush=True)
    after = history[-1] if history else before
    poses = model.pose.detach().cpu().numpy()
    for frame_id, pose in zip(problem.image_ids, poses, strict=True):
        reconstruction.frames[frame_id].rig_from_world = _rigid3d_from_pycolmap_params(
            pose
        )
    points = model.points_3d.detach().cpu().numpy()
    for point_id, xyz in zip(problem.real_point_ids, points, strict=True):
        reconstruction.points3D[point_id].xyz = xyz
    back_pose = model.back_pose.detach().cpu().numpy()[0]
    E = np.vstack([_rigid3d_from_pycolmap_params(back_pose).matrix(), [0, 0, 0, 1]])
    update_shared_back_extrinsic(reconstruction, E)
    audit = audit_rig(reconstruction)
    if (
        audit["max_fixed_sensor_transform_error"] > 1e-9
        or audit["max_same_lens_centre_error"] > 1e-8
    ):
        raise ValueError("Rig constraints failed after BAE writeback")
    summary = {
        "backend": "bae",
        "parameterization": "per_capture_pose_plus_shared_back_SE3",
        "optimize_extrinsics": optimize_extrinsics,
        "optimize_intrinsics": False,
        "normal_equations": {
            "mode": "matrix_free" if matrix_free_normal else "explicit",
            "pcg_tolerance": 1e-4, "pcg_max_iterations": 250,
            "dtype": "float64", "observation_subsampling": False,
            "diagonal_clamp_correction": "clamped_diagonal_minus_raw_diagonal" if matrix_free_normal else None,
            "linearizations": solver.correction_history if matrix_free_normal else [],
        },
        "num_pose_variables": len(problem.camera_params),
        "num_shared_lens_variables": int(optimize_extrinsics),
        "num_points": len(problem.points_3d),
        "num_observations": len(problem.points_2d),
        "initial": before,
        "final": after,
        "iterations": history,
        "gauge": gauge,
        "rig": audit,
        "seconds": time.time() - started,
    }
    peak_allocated = peak_reserved = None
    if torch.device(device).type == "cuda":
        peak_allocated = int(torch.cuda.max_memory_allocated(device))
        peak_reserved = int(torch.cuda.max_memory_reserved(device))
    # metrics retains model/data through its default arguments. Delete it as
    # well so the next triangulation/BAE round starts without live solver tensors.
    del optimizer, solver, model, data, metrics
    summary["cuda_memory"] = {
        "before_setup": memory_before_setup,
        "setup_driver_free_bytes": memory_before_setup["after"]["driver_free_bytes"] if memory_before_setup else None,
        "peak_allocated_bytes": peak_allocated,
        "peak_reserved_bytes": peak_reserved,
        "after_release": _release_cuda_cache(device, "after release"),
    }
    return reconstruction, summary
