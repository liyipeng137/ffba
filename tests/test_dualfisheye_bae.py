import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ffba.dualfisheye.geometry import VIEW_NAMES, pinhole_intrinsics, view_rotations
from ffba.dualfisheye.scene import build_rig_reconstruction


def synthetic_scene():
    import pycolmap

    rng = np.random.default_rng(42)
    captures = np.array([0, 10, 20, 30, 40])
    truth_poses = np.repeat(np.eye(4)[None], len(captures), axis=0)
    truth_poses[:, :3, :3] = Rotation.from_euler(
        "xyz",
        [[0, 0, 0], [0, 5, 3], [3, 10, 0], [0, 15, -3], [-3, 20, 2]],
        degrees=True,
    ).as_matrix()
    truth_poses[:, 0, 3] = np.linspace(0, -1, len(captures))
    truth_E = np.eye(4)
    truth_E[:3, :3] = Rotation.from_euler("y", 178, degrees=True).as_matrix()
    truth_E[:3, 3] = [0.03, 0.01, -0.04]
    xyz = rng.normal(size=(100, 3))
    xyz = (
        xyz / np.linalg.norm(xyz, axis=-1, keepdims=True) * rng.uniform(4, 8, (100, 1))
    )
    records, keypoints = [], []
    tracks = [[] for _ in xyz]
    K = pinhole_intrinsics()
    for time_index, capture in enumerate(captures):
        for lens in (0, 1):
            lens_pose = (np.eye(4) if lens == 0 else truth_E) @ truth_poses[time_index]
            for view_index, rotation in enumerate(view_rotations().values()):
                points_lens = xyz @ lens_pose[:3, :3].T + lens_pose[:3, 3]
                points_view = points_lens @ rotation
                z = points_view[:, 2]
                uv = (
                    points_view[:, :2] / np.where(z > 0, z, 1)[:, None] * K[0, 0]
                    + K[:2, 2]
                )
                theta = np.arccos(
                    np.clip(
                        points_lens[:, 2] / np.linalg.norm(points_lens, axis=-1), -1, 1
                    )
                )
                valid = (
                    (z > 0)
                    & (uv >= 1).all(-1)
                    & (uv < 1023).all(-1)
                    & (theta < np.deg2rad(100))
                )
                ids = np.flatnonzero(valid)
                image_id = len(records) + 1
                records.append(
                    {
                        "capture_index": int(capture),
                        "sensor_id": lens * 5 + view_index + 1,
                        "image_id": image_id,
                        "image_name": f"{capture}_{lens}_{VIEW_NAMES[view_index]}.png",
                    }
                )
                keypoints.append(uv[valid])
                for local_index, point_id in enumerate(ids):
                    tracks[point_id].append((image_id, local_index))
    initial_poses = truth_poses.copy()
    initial_poses[1:, 1:3, 3] += rng.normal(scale=0.015, size=(4, 2))
    initial_E = truth_E.copy()
    initial_E[:3, :3] = (
        Rotation.from_euler("xyz", [1, 2, -1], degrees=True).as_matrix()
        @ truth_E[:3, :3]
    )
    initial_E[:3, 3] += [0.02, -0.02, 0.015]
    reconstruction = build_rig_reconstruction(
        records, captures, initial_poses, initial_E, K, 1024, keypoints
    )
    for point, elements in zip(xyz, tracks, strict=True):
        if len(elements) >= 3:
            track = pycolmap.Track()
            for image_id, point2d in elements:
                track.add_element(image_id, point2d)
            reconstruction.add_point3D(point + rng.normal(scale=0.01, size=3), track)
    return reconstruction, truth_E


def test_rig_bae_optimizes_one_shared_lens_transform_and_preserves_binding():
    torch = pytest.importorskip("torch")
    pytest.importorskip("pycolmap")
    if not torch.cuda.is_available():
        pytest.skip("Rig BAE convergence validation requires the test GPU")
    from ffba.dualfisheye.bae import bundle_adjust_rig

    reconstruction, truth_E = synthetic_scene()
    reconstruction, report = bundle_adjust_rig(
        reconstruction, iterations=12, device="cuda", huber_delta=2
    )
    assert report["num_pose_variables"] == 5
    assert report["num_shared_lens_variables"] == 1
    assert report["final"]["mean_pixels"] < report["initial"]["mean_pixels"] * 0.1
    assert report["final"]["median_pixels"] < 0.1
    estimated_E = np.asarray(report["rig"]["back_from_rig"])
    error_angle = Rotation.from_matrix(
        estimated_E[:3, :3] @ truth_E[:3, :3].T
    ).magnitude()
    assert np.rad2deg(error_angle) < 0.15
    assert np.linalg.norm(estimated_E[:3, 3] - truth_E[:3, 3]) < 0.015
    assert report["rig"]["max_same_lens_centre_error"] < 1e-10
    assert report["rig"]["max_fixed_sensor_transform_error"] < 1e-10


def test_rig_bae_can_keep_shared_extrinsic_fixed():
    torch = pytest.importorskip("torch")
    pytest.importorskip("pycolmap")
    if not torch.cuda.is_available():
        pytest.skip("Rig BAE validation requires the test GPU")
    from ffba.dualfisheye.bae import bundle_adjust_rig
    from ffba.dualfisheye.scene import audit_rig

    reconstruction, _ = synthetic_scene()
    before = audit_rig(reconstruction)["back_from_rig"]
    _, report = bundle_adjust_rig(
        reconstruction, iterations=2, optimize_extrinsics=False, device="cuda"
    )
    np.testing.assert_allclose(report["rig"]["back_from_rig"], before, atol=1e-12)
    assert report["num_shared_lens_variables"] == 0


@pytest.mark.parametrize("layout", ["dense", "csr"])
def test_matrix_free_pcg_matches_explicit_clamps_gauge_and_repeated_damping(layout):
    torch = pytest.importorskip("torch")
    from ffba.runtime import _ensure_gluemap_imports

    _ensure_gluemap_imports()
    from bae.utils.linear_operator import NormalMatVec
    from bae.utils.pysolvers import PCG

    from ffba.reconstruction.bae_normal import _ClampedNormalOperator, _MatrixFreePCG

    jacobian = torch.tensor([
        [1e-5, 0, 0, 0, 2], [0, 1, 1, 0, 1], [0, 0, 1, 0, 0],
        [0, 0, 0, 10, 0], [5e-6, 0, 0, 0, 1], [0, 0, 0, 0, 1],
    ], dtype=torch.float64)
    free = torch.tensor([True, True, True, True, False])
    masked = jacobian * free
    J = masked if layout == "dense" else masked.to_sparse_csr()
    minimum, maximum = 0.05, 10.0
    diagonal = masked.square().sum(0).clamp(minimum, maximum)
    operator = NormalMatVec(J, diag=diagonal)
    solver = _MatrixFreePCG(PCG(tol=1e-12, maxiter=100), clamp_min=minimum, clamp_max=maximum)
    rhs = torch.tensor([[0.2], [-1], [0.5], [0.7], [0]], dtype=torch.float64)
    vector = torch.tensor([[0.4], [-0.1], [0.2], [0.3], [0]], dtype=torch.float64)
    cumulative = 1.0
    for damping in (0.001, 0.1, 0.2):
        cumulative *= 1 + damping
        operator.set_damping(cumulative - 1)
        actual = solver(operator, rhs)
        explicit = jacobian.T @ jacobian
        explicit[~free, :] = 0
        explicit[:, ~free] = 0
        explicit[~free, ~free] = 1
        explicit.diagonal().copy_(explicit.diagonal().clamp(minimum, maximum) * cumulative)
        expected = torch.linalg.solve(explicit, rhs)
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
        assert actual[-1] == 0
        corrected = _ClampedNormalOperator(operator, operator._ffba_diagonal_correction)
        output = torch.empty_like(vector)
        assert torch.matmul(corrected, vector, out=output) is output
        torch.testing.assert_close(output, explicit @ vector, rtol=1e-12, atol=1e-12)
    assert len(solver.correction_history) == 1  # Same Jacobian across rejected-step retries.
    assert solver.correction_history[0]["zero_jacobian_columns"] == 1
    assert solver.correction_history[0]["nonzero_columns_clamped_up"] == 1
    assert solver.correction_history[0]["nonzero_columns_clamped_down"] == 1


def test_matrix_free_rig_bae_matches_explicit_convergence_and_preserves_binding():
    torch = pytest.importorskip("torch")
    pytest.importorskip("pycolmap")
    if not torch.cuda.is_available():
        pytest.skip("Explicit/matrix-free rig convergence comparison requires the test GPU")
    from ffba.dualfisheye.bae import bundle_adjust_rig

    results = []
    for matrix_free in (False, True):
        scene, _truth = synthetic_scene()
        scene, report = bundle_adjust_rig(scene, iterations=12, device="cuda", huber_delta=2,
                                         matrix_free_normal=matrix_free)
        assert report["final"]["mean_pixels"] < report["initial"]["mean_pixels"] * 0.1
        assert report["final"]["median_pixels"] < 0.1
        assert report["rig"]["max_same_lens_centre_error"] < 1e-10
        assert report["rig"]["max_fixed_sensor_transform_error"] < 1e-10
        assert report["cuda_memory"]["setup_driver_free_bytes"] > 0
        assert report["cuda_memory"]["peak_allocated_bytes"] > 0
        assert report["cuda_memory"]["peak_reserved_bytes"] >= report["cuda_memory"]["peak_allocated_bytes"]
        results.append((scene, report))
    explicit_scene, explicit = results[0]
    implicit_scene, implicit = results[1]
    assert explicit["num_observations"] == implicit["num_observations"]
    assert explicit["num_points"] == implicit["num_points"]
    assert explicit["gauge"] == implicit["gauge"]
    assert explicit["normal_equations"]["mode"] == "explicit"
    assert implicit["normal_equations"]["mode"] == "matrix_free"
    assert len(implicit["normal_equations"]["linearizations"]) == 12
    for metric in ("mean_pixels", "median_pixels", "p90_pixels", "weighted_mse"):
        assert implicit["final"][metric] == pytest.approx(explicit["final"][metric], rel=1e-4, abs=2e-5)
    np.testing.assert_allclose(implicit["rig"]["back_from_rig"], explicit["rig"]["back_from_rig"], atol=2e-5)
    for frame_id in explicit_scene.frames:
        np.testing.assert_allclose(implicit_scene.frames[frame_id].rig_from_world.matrix(),
                                   explicit_scene.frames[frame_id].rig_from_world.matrix(), atol=2e-5)


def test_bae_returns_idle_cache_to_driver_without_releasing_live_tensors():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA allocator regression requires the test GPU")
    from ffba.dualfisheye.bae import _release_cuda_cache

    torch.cuda.empty_cache()
    live = torch.ones(1024, device="cuda")
    cache_bytes = 256 * 1024**2
    scratch = torch.empty(cache_bytes, dtype=torch.uint8, device="cuda")
    del scratch
    memory = _release_cuda_cache("cuda", "test matching transition")

    assert memory["before"]["reserved_bytes"] - memory["after"]["reserved_bytes"] >= cache_bytes
    assert memory["after"]["driver_free_bytes"] - memory["before"]["driver_free_bytes"] >= cache_bytes // 2
    assert memory["after"]["allocated_bytes"] == memory["before"]["allocated_bytes"]
    torch.testing.assert_close(live, torch.ones_like(live))


def test_sparse_rig_jacobian_matches_finite_lie_updates_for_both_lenses():
    torch = pytest.importorskip("torch")
    from ffba.runtime import _ensure_gluemap_imports

    _ensure_gluemap_imports()
    from bae.autograd.graph import jacobian
    from gluemap.estimators.bae_solver import _ensure_bae_runtime

    from ffba.dualfisheye.bae import make_rig_model

    runtime = _ensure_bae_runtime()
    pp = runtime.pp
    poses = (
        pp.se3(
            torch.tensor(
                [
                    [0.1, 0.2, 0.3, 0.01, 0.02, 0.03],
                    [-0.2, 0.1, -0.1, -0.02, 0.01, 0.0],
                ],
                dtype=torch.float64,
            )
        )
        .Exp()
        .tensor()
    )
    E = torch.tensor([[0.02, -0.01, -0.03, 0.0, 1.0, 0.0, 0.0]], dtype=torch.float64)
    points = torch.tensor([[0.2, 0.1, 4.0], [-0.2, 0.2, -4.0]], dtype=torch.float64)
    model = make_rig_model(runtime, huber_delta=0)(poses, points, E)
    data = {
        "camera_indices": torch.tensor([0, 0, 1, 1]),
        "point_indices": torch.tensor([0, 1, 0, 1]),
        "back_indices": torch.zeros(4, dtype=torch.int64),
        "rear_mask": torch.tensor([[False], [True], [False], [True]]),
        "view_rotations": torch.tensor(
            np.stack(
                [
                    np.eye(3),
                    np.eye(3),
                    view_rotations()["left"].T,
                    view_rotations()["right"].T,
                ]
            ),
            dtype=torch.float64,
        ),
        "intrinsics": torch.tensor(
            [[200.0, 200.0, 256.0, 256.0]] * 4, dtype=torch.float64
        ),
        "points_2d": torch.zeros(4, 2, dtype=torch.float64),
    }
    parameters = list(model.parameters())
    sparse = jacobian(model.raw(data), parameters)
    assert len(sparse) == 3
    for parameter, analytic in zip(parameters, sparse, strict=True):
        base = parameter.detach().clone()
        step_dim = 3 if parameter is model.points_3d else 6
        numeric = []
        for index in range(len(parameter)):
            for dimension in range(step_dim):
                values = []
                for sign in (-1.0, 1.0):
                    with torch.no_grad():
                        parameter.copy_(base)
                        step = torch.zeros(step_dim, dtype=torch.float64)
                        step[dimension] = sign * 1e-6
                        updated = (
                            base[index] + step
                            if step_dim == 3
                            else (pp.se3(step).Exp() @ pp.SE3(base[index])).tensor()
                        )
                        parameter[index].copy_(updated)
                        residual = model.raw(data)
                        values.append(residual.tensor().detach().reshape(-1).clone())
                numeric.append((values[1] - values[0]) / 2e-6)
        with torch.no_grad():
            parameter.copy_(base)
        np.testing.assert_allclose(
            analytic.to_dense().detach().numpy(),
            torch.stack(numeric, dim=-1).numpy(),
            atol=2e-5,
            rtol=2e-6,
        )
