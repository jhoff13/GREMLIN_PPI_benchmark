"""The Akiyama et al. (2026) evaluation frame.

The benchmark's own `dataset`/`truth` modules build everything from mmCIF: the
query is the resolved chain, and unresolved residues are simply absent. The
published gLM2 column was not produced that way, so reproducing it needs the
authors' frame, which differs in three ways.

**The query is the MSA query, not the structure.** `Figure2_GLM2_categorical_jacobian.ipynb`
reads it straight out of the alignment::

    with open(msa_file, "r") as oFile:
        query_seq = oFile.readlines()[1].strip()

That string is the model input, so it is upstream of everything. It is neither
SEQRES nor the resolved chain -- for 2ONK the three are 524, 501 and 492 residues.

**Scoring intersects; it does not pad.** There are two masks in two different
frames, and `cif_mask.sum() == msa_mask.sum()` always::

    pred  = pred_full[msa_mask][:, msa_mask]      # query frame   -> common
    truth = contacts [cif_mask][:, cif_mask]      # crystal frame -> common

Positions present in only one frame are *deleted from both sides*, never padded
with zeros. Padding the truth up to the query frame instead leaves the unpaired
positions in the ranking pool carrying real predicted scores and a truth of 0 by
construction, which can only ever displace a hit -- a weakly downward-biased
estimate of the same quantity.

**The reduction symmetrises the 4-D tensor**, before centering, rather than the
reduced matrix after. See `apc.frobenius_reduce`.

`scripts/build_akiyama_frame.py` extracts `data/akiyama_frame` from the authors'
`target_data.pkl`. The mask-construction code is not published; the masks are
recorded as given. They were verified to be the two halves of one global
alignment: `query_seq[msa_mask] == cif_seq[cif_mask]` exactly on 21 of 30
targets, and within 1-4 substitutions out of several hundred residues on the
rest, consistent with an aligner that tolerates mismatches between the MSA query
and the crystallised construct.
"""
from __future__ import annotations

import pathlib
from dataclasses import dataclass

import numpy as np

from .metrics import precision_at_k

__all__ = ["AkiyamaTarget", "load_targets", "score_interface"]

DATA = pathlib.Path(__file__).resolve().parents[2] / "data" / "akiyama_frame"


@dataclass(frozen=True)
class AkiyamaTarget:
    key: str
    query_seq: str
    cif_seq: str
    chain_break: int
    chains: tuple[str, str]
    contacts: np.ndarray      # (Lc, Lc) bool, crystal frame
    cif_mask: np.ndarray      # (Lc,) bool
    msa_mask: np.ndarray      # (Lq,) bool

    @property
    def seq_a(self) -> str:
        return self.query_seq[:self.chain_break]

    @property
    def seq_b(self) -> str:
        return self.query_seq[self.chain_break:]

    @property
    def chain_break_pos(self) -> int:
        """The chain break in the common (masked) frame."""
        return int(self.msa_mask[:self.chain_break].sum())

    def masked_truth(self) -> np.ndarray:
        return self.contacts[self.cif_mask][:, self.cif_mask]


def load_targets(data: pathlib.Path | str = DATA) -> dict[str, AkiyamaTarget]:
    out = {}
    for path in sorted(pathlib.Path(data).glob("*.npz")):
        z = np.load(path)
        out[path.stem] = AkiyamaTarget(
            key=path.stem,
            query_seq=str(z["query_seq"]),
            cif_seq=str(z["cif_seq"]),
            chain_break=int(z["chain_break"]),
            chains=tuple(str(c) for c in z["chains"]),
            contacts=z["contacts"],
            cif_mask=z["cif_mask"],
            msa_mask=z["msa_mask"],
        )
    return out


def score_interface(pred_full: np.ndarray, t: AkiyamaTarget) -> tuple[float, int, int]:
    """P@C for one target. `pred_full` is (Lq, Lq) in the query frame.

    Returns (p_at_c, C, hits). Mirrors the authors' call::

        get_p_at_k(contacts_a[cb:, :cb], pred_cons[cb:, :cb],
                   minsep=0, upper_triangle=False)

    which is the B x A block. Both matrices are symmetric, so that is the
    transpose of A x B and scores the same set of pairs.
    """
    lq = len(t.query_seq)
    if pred_full.shape != (lq, lq):
        raise ValueError(f"{t.key}: prediction is {pred_full.shape}, "
                         f"expected ({lq}, {lq}) in the query frame")
    pred = pred_full[t.msa_mask][:, t.msa_mask]
    truth = t.masked_truth()
    cb = t.chain_break_pos
    tb = truth[cb:, :cb].ravel()
    pb = pred[cb:, :cb].ravel()
    c = int(tb.sum())
    if c == 0:
        return float("nan"), 0, 0
    hits = int(tb[np.argsort(-pb)[:c]].sum())
    return hits / c, c, hits
