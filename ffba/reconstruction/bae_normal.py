"""Shared matrix-free normal-equation corrections for ordinary and rig BAE.

BAE's runtime supplies J.T @ (J @ x) and damping, while explicit LM also
replaces the undamped diagonal with its clamped value. Keep that correction
identical for both reconstruction paths without materializing J.T @ J.
"""

import torch
from torch import nn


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


