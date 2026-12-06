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

def _symmetrise_tensor(x: np.ndarray, block: int = 64) -> np.ndarray:
    """x[i,a,j,b] <- (x[i,a,j,b] + x[j,b,i,a]) / 2, in place, block by block.

    Akiyama et al.'s `jac_to_con` symmetrises the 4-D tensor *before* centering::

        X = (X + X.transpose(2,3,0,1))/2

    which is not the same operation as symmetrising the reduced L x L matrix
    afterwards. Done naively the transpose doubles peak memory (3.4 GB at
    L = 1452); pairing blocks keeps the temporaries block-sized.

    The input is modified in place.
    """
    n = x.shape[0]
    for s1 in range(0, n, block):
        e1 = min(s1 + block, n)
        for s2 in range(s1, n, block):
            e2 = min(s2 + block, n)
            m = (x[s1:e1, :, s2:e2, :] + x[s2:e2, :, s1:e1, :].transpose(2, 3, 0, 1)) / 2
            x[s1:e1, :, s2:e2, :] = m
            x[s2:e2, :, s1:e1, :] = m.transpose(2, 3, 0, 1)
    return x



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
                     symmetrise: str | bool = "matrix") -> np.ndarray:
    """(L, A, L, A) coupling tensor -> (L, L) matrix.

    Centres over all four axes, then takes the Frobenius norm over the two
    alphabet axes. Kept separate from the APC step so each can be tested alone.

    `symmetrise` selects *where* the symmetrisation happens, and the two choices
    are not equivalent:

    ``"matrix"``
        symmetrise the reduced L x L matrix. TattaBio's `jac_to_contact`.
    ``"tensor"``
        symmetrise the 4-D tensor before centering, and skip the matrix step.
        Akiyama et al.'s `jac_to_con`, which takes this branch whenever both
        alphabet axes are length 20. Modifies `jac` in place.
    ``"none"``
        neither.

    Reduction is done row by row: the tensor reaches 3.4 GB at L = 1452 and
    squaring it whole would double that.
    """
    if jac.ndim != 4:
        raise ValueError(f"expected (L, A, L, A), got {jac.shape}")
    if symmetrise is True:
        symmetrise = "matrix"
    elif symmetrise is False or symmetrise is None:
        symmetrise = "none"
    if symmetrise not in ("matrix", "tensor", "none"):
        raise ValueError(f"symmetrise must be matrix/tensor/none, got {symmetrise!r}")
    x = jac
    if symmetrise == "tensor":
        x = _symmetrise_tensor(x)
    if center:
        for ax in range(4):
            if x.shape[ax] > 1:
                x = x - x.mean(ax, keepdims=True)
    n = x.shape[0]
    raw = np.empty((n, n), dtype=np.float64)
    for i in range(n):
        raw[i] = (x[i].astype(np.float64) ** 2).sum((0, 2))
    raw = np.sqrt(raw)
    if symmetrise == "matrix":
        raw = (raw + raw.T) / 2
    return raw
