"""Precision metrics — the single implementation.

The analysis project grew four independent scorers (`gremlin/scripts/score.py`,
`taxa_exp/scripts/score_exp.py`, `glm2_contacts/scripts/score_jac.py`,
`glm2_contacts/scripts/score_all.py`). This replaces all of them.

Two metrics, because two different things are being measured:

`score_interface`  the benchmark metric. The La x Lb inter-chain block, k = C = the
                   number of true inter-chain contacts. No diagonal or symmetry
                   exclusion: two different chains share no backbone diagonal.
                   Equivalent to MSA_Pairformer's `get_p_at_k(..., upper_triangle=False)`.

`score_chain`      the structure control. One chain's own intra-chain map, upper
                   triangle only, |i-j| >= minsep, k = that chain's mapped length.
                   Equivalent to `get_p_at_l(..., upper_triangle=True)` with
                   k = shape[0].

Both restrict ranking to `eligible` — query positions that align to a resolved PDB
residue. Without it a prediction can be charged for a position the structure cannot
adjudicate (1W85 A and 2VPZ A/B each lose one residue).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

__all__ = ["InterfaceScore", "ChainScore", "precision_at_k",
           "score_interface", "score_chain", "MINSEPS", "DEFAULT_MINSEP"]

#: 24 is the convention behind the published numbers. It is not inferable from the
#: reference table (which carries interface P@C only), but Akiyama et al.'s own
#: analysis notebook settles it -- Figure2_MSAPairformer.ipynb scores monomers with
#: `get_p_at_k(..., minsep=24, upper_triangle=True)` and the interface with
#: `minsep=0, upper_triangle=False`. 6 is still reported alongside, because their
#: `utils.compute_precision` uses it and it costs nothing to carry both.
#:
#: NOTE this affects the per-chain P@L control ONLY. Interface P@C uses the full
#: La x Lb block with no separation filter, so no value here changes it.
DEFAULT_MINSEP = 24
MINSEPS = (24, 6)


@dataclass(frozen=True)
class InterfaceScore:
    stem: str
    len_a: int
    len_b: int
    n_eligible: int
    C: int
    p_at_c: float
    random_baseline: float
    enrichment: float

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ChainScore:
    stem: str
    chain: str
    which: str          # "A" or "B"
    length: int         # mapped length == k
    minsep: int
    n_pairs: int
    n_true: int
    p_at_l: float

    def as_dict(self) -> dict:
        return asdict(self)


def precision_at_k(scores: np.ndarray, truth: np.ndarray, k: int) -> float:
    """Fraction of the top-k entries of `scores` that are true.

    Exactly k are taken. MSA_Pairformer's `get_top_L_pairs` thresholds with
    `vals >= cutoff`, which returns more than k whenever the k-th value ties; this
    does not.
    """
    scores = np.asarray(scores).ravel()
    truth = np.asarray(truth).ravel()
    if scores.shape != truth.shape:
        raise ValueError(f"shape mismatch: {scores.shape} vs {truth.shape}")
    k = int(min(k, scores.size))
    if k <= 0:
        return float("nan")
    order = np.argsort(-scores, kind="stable")[:k]
    return float(truth[order].mean())


def score_interface(stem: str, pred_inter: np.ndarray, truth_inter: np.ndarray,
                    valid_a: np.ndarray, valid_b: np.ndarray) -> InterfaceScore:
    """P@C over the inter-chain block."""
    len_a, len_b = len(valid_a), len(valid_b)
    if pred_inter.shape != (len_a, len_b):
        raise ValueError(f"{stem}: prediction is {pred_inter.shape}, "
                         f"expected {(len_a, len_b)}")
    if truth_inter.shape != (len_a, len_b):
        raise ValueError(f"{stem}: truth is {truth_inter.shape}, "
                         f"expected {(len_a, len_b)}")
    elig = valid_a[:, None] & valid_b[None, :]
    s, t = pred_inter[elig], truth_inter[elig]
    C = int(t.sum())
    p = precision_at_k(s, t, C)
    base = float(t.mean()) if t.size else float("nan")
    return InterfaceScore(
        stem=stem, len_a=len_a, len_b=len_b, n_eligible=int(elig.sum()), C=C,
        p_at_c=p, random_baseline=base,
        enrichment=(p / base) if base else float("nan"))


def score_chain(stem: str, chain: str, which: str, pred_intra: np.ndarray,
                truth_intra: np.ndarray, valid: np.ndarray,
                *, minsep: int = DEFAULT_MINSEP) -> ChainScore:
    """P@L over one chain's own intra-chain map, k = the chain's mapped length."""
    n = len(valid)
    if pred_intra.shape != (n, n) or truth_intra.shape != (n, n):
        raise ValueError(f"{stem}/{which}: expected ({n}, {n}), got "
                         f"{pred_intra.shape} and {truth_intra.shape}")
    i, j = np.indices((n, n))
    elig = valid[:, None] & valid[None, :] & (j - i >= minsep)
    s, t = pred_intra[elig], truth_intra[elig]
    k = int(valid.sum())
    return ChainScore(
        stem=stem, chain=chain, which=which, length=k, minsep=minsep,
        n_pairs=int(elig.sum()), n_true=int(t.sum()),
        p_at_l=precision_at_k(s, t, k))
