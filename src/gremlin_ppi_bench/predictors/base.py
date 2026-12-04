"""The adapter a third party implements to plug a model into the benchmark.

Narrow on purpose. A predictor sees sequences and never sees the truth, so label
leakage is structurally impossible; eligibility masking and scoring belong to the
harness.
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from ..dataset import Complex

__all__ = ["ContactPredictor", "BasePredictor"]


@runtime_checkable
class ContactPredictor(Protocol):
    """Scores for residue pairs, higher meaning more likely to be in contact."""

    name: str

    def predict_full(self, cx: Complex) -> np.ndarray:
        """(L, L) over the concatenated A+B query, L = len_a + len_b."""
        ...

    def predict(self, cx: Complex) -> np.ndarray:
        """(len_a, len_b) inter-chain block."""
        ...


class BasePredictor:
    """Implement `predict_full`; the inter-chain slice comes for free.

    Returning the inter-chain block rather than the full map is deliberate: P@C is an
    inter-chain metric, and handing the scorer a full map invites the silent error of
    letting intra-chain pairs compete for the top-C budget.
    """

    name: str = "base"
    #: set True if the model cannot run without an alignment
    requires_msa: bool = False

    def predict_full(self, cx: Complex) -> np.ndarray:
        raise NotImplementedError

    def predict(self, cx: Complex) -> np.ndarray:
        full = self.predict_full(cx)
        L = cx.len_a + cx.len_b
        if full.shape != (L, L):
            raise ValueError(f"{self.name}/{cx.stem}: predict_full returned "
                             f"{full.shape}, expected {(L, L)}")
        return full[:cx.len_a, cx.len_a:]

    def check_inputs(self, cx: Complex) -> None:
        if self.requires_msa and cx.msa is None:
            raise ValueError(
                f"{self.name} needs an alignment: pass --msa-dir so {cx.stem} "
                f"resolves to a paired FASTA")
        if self.requires_msa and not cx.msa.exists():
            raise FileNotFoundError(f"{self.name}/{cx.stem}: no MSA at {cx.msa}")
