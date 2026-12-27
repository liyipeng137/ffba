"""Regression test for LM diagonal clamping on matrix-free rig solves."""

import pytest


def test_matrix_free_pcg_matches_clamped_explicit_system_on_retry():
    torch = pytest.importorskip("torch")
    NormalMatVec = pytest.importorskip("bae.utils.linear_operator").NormalMatVec
    PCG = pytest.importorskip("bae.utils.pysolvers").PCG
    from ffba.erp.bae_normal import _MatrixFreePCG

    # A weak column, a coupled pair, a large column and a fixed gauge column.
    jacobian = torch.tensor(
        [[1e-5, 0, 0, 0, 0], [0, 1, 1, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 10, 0]],
        dtype=torch.float64,
    )
    normal = jacobian.T @ jacobian
    diagonal = normal.diagonal().clamp(0.05, 10)
    operator = NormalMatVec(jacobian.to_sparse_csr(), diag=diagonal)
    solver = _MatrixFreePCG(PCG(tol=1e-12, maxiter=100))
    rhs = torch.tensor([[0.2], [-1], [0.5], [0.7], [0]], dtype=torch.float64)
    for damping in (0.001, 0.2):
        operator.set_damping(damping)
        normal.diagonal().copy_(diagonal * (1 + damping))
        expected = torch.linalg.solve(normal, rhs)
        torch.testing.assert_close(solver(operator, rhs), expected, rtol=1e-10, atol=1e-10)
