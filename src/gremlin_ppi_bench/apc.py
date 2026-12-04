"""Average product correction — the single implementation.

Both predictors reduce a coupling tensor to an L x L matrix and then APC-correct it.
The analysis project carried two copies of this (`gremlin.py:contacts_from_w` and
`glm2_jacobian.py:apc_correct`); they agreed, but keeping one means they cannot drift.

Matches `jac_to_contact(..., diag="remove", apc=True)` in TattaBio's
`categorical_jacobian_gLM2.ipynb`: zero the diagonal, subtract the average product,
zero the diagonal again.
"""
from __future__ import annotations

import numpy as np

__all__ = ["apc_correct", "frobenius_reduce"]


def apc_correct(raw: np.ndarray) -> np.ndarray:
    """APC-correct a square coupling matrix. Diagonal is zeroed before and after."""
    if raw.ndim != 2 or raw.shape[0] != raw.shape[1]:
        raise ValueError(f"expected a square matrix, got {raw.shape}")
    out = raw - np.diag(np.diag(raw))
    total = out.sum()
    if total == 0:
        return out
    ap = out.sum(0, keepdims=True) * out.sum(1, keepdims=True) / total
    out = out - ap
    return out - np.diag(np.diag(out))


def frobenius_reduce(jac: np.ndarray, *, center: bool = True,
                     symmetrise: bool = True) -> np.ndarray:
    """(L, A, L, A) coupling tensor -> (L, L) matrix.

    Centres over all four axes, then takes the Frobenius norm over the two
    alphabet axes. This is `jac_to_contact`'s reduction, kept separate from the
    APC step so each can be tested on its own.

    Reduction is done row by row: the tensor reaches 3.4 GB at L = 1452 and
    squaring it whole would double that.
    """
    if jac.ndim != 4:
        raise ValueError(f"expected (L, A, L, A), got {jac.shape}")
    x = jac
    if center:
        for ax in range(4):
            if x.shape[ax] > 1:
                x = x - x.mean(ax, keepdims=True)
    n = x.shape[0]
    raw = np.empty((n, n), dtype=np.float64)
    for i in range(n):
        raw[i] = (x[i].astype(np.float64) ** 2).sum((0, 2))
    raw = np.sqrt(raw)
    if symmetrise:
        raw = (raw + raw.T) / 2
    return raw
