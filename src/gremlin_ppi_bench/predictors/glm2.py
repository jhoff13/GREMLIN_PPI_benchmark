"""gLM2 contact maps by categorical Jacobian.

    J[i,a,j,b] = logits_{j,b}( x with x_i := a )  -  logits_{j,b}( x )

centred over all four axes, reduced by the Frobenius norm over the (a,b) block,
symmetrised, then APC-corrected. That is TattaBio's `jac_to_contact` from
`categorical_jacobian_gLM2.ipynb`, and `tests/reference_impl.py` asserts the
equivalence.

Input context is the pair itself, in gLM2's mixed-modality format:
`<+>ChainA<+>ChainB`. Cost is 20*L forward passes -- the exact ("slow") Jacobian,
their `fast=False`. The `fast=True` variant perturbs only the mask token and is a
different, cheaper estimator; it is not what the published numbers used.

Two departures from the notebook, both deliberate:
  * it runs over every token including the two `<+>` markers and zeroes them with a
    modality mask, leaving zero rows that need index surgery before scoring. This
    restricts the Jacobian to amino-acid positions, so the map is exactly L x L over
    residues.
  * it substitutes all 24 tokens (4 nucleotide + 20 amino acid) and masks the
    cross-modality block afterwards. For a protein-only input the nucleotide
    substitutions are discarded, so this substitutes the 20 amino acids only --
    identical result, 20/24 of the compute.
"""
from __future__ import annotations

import numpy as np

from ..apc import apc_correct, frobenius_reduce
from ..dataset import Complex
from .base import BasePredictor

__all__ = ["GLM2Predictor", "AA_LO", "AA_HI"]

#: gLM2 token ids 4..23 are the 20 standard amino acids; 33/34 are `<+>`/`<->`.
AA_LO, AA_HI = 4, 24


class GLM2Predictor(BasePredictor):
    """Any gLM2-architecture checkpoint, local directory or HuggingFace id."""

    requires_msa = False

    def __init__(self, checkpoint: str = "tattabio/gLM2_650M", *,
                 revision: str | None = None, device: str | None = None,
                 budget: int = 30_000, dtype: str = "bfloat16",
                 reduction: str = "matrix"):
        import torch
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        self.name = checkpoint.rstrip("/").split("/")[-1]
        self.checkpoint = checkpoint
        self.revision = revision
        self.budget = budget
        # "matrix" is TattaBio's reduction; "tensor" is Akiyama et al.'s, which
        # symmetrises the 4-D tensor before centering. See `apc.frobenius_reduce`.
        self.reduction = reduction
        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # `trust_remote_code` executes modeling code from the checkpoint, and an
        # unpinned hub id silently picks up whatever that code is today. Pin a
        # revision for anything whose numbers you intend to quote.
        kw = {"trust_remote_code": True}
        if revision:
            kw["revision"] = revision
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, **kw)
        self.model = AutoModelForMaskedLM.from_pretrained(
            checkpoint, torch_dtype=getattr(torch, dtype), **kw
        ).to(self.device).eval()

    # ------------------------------------------------------------------ utils
    def _encode(self, cx: Complex):
        """Token ids for `<+>A<+>B`, plus the amino-acid positions within them."""
        torch = self._torch
        text = f"<+>{cx.seq_a}<+>{cx.seq_b}"
        ids = torch.tensor(self.tokenizer(text)["input_ids"]).unsqueeze(0).to(self.device)
        flat = ids[0].detach().cpu().numpy()
        aa_pos = np.where((flat >= AA_LO) & (flat < AA_HI))[0]
        if len(aa_pos) != cx.len_a + cx.len_b:
            raise ValueError(f"{cx.stem}: {len(aa_pos)} amino-acid tokens for "
                             f"{cx.len_a + cx.len_b} residues")
        round_a = "".join(self.tokenizer.convert_ids_to_tokens(
            flat[aa_pos[:cx.len_a]].tolist()))
        if round_a != cx.seq_a:
            raise ValueError(f"{cx.stem}: chain A does not round-trip through the "
                             f"tokenizer")
        return ids, aa_pos

    # --------------------------------------------------------------- predict
    def predict_full(self, cx: Complex) -> np.ndarray:
        torch = self._torch
        ids, aa_pos = self._encode(cx)
        n, T = len(aa_pos), ids.shape[1]
        per_batch = max(1, min(8, self.budget // (20 * T)))
        f = lambda x: self.model(x).logits[:, :, AA_LO:AA_HI]            # noqa: E731
        amp = self.device.startswith("cuda")

        with torch.no_grad(), torch.amp.autocast("cuda", enabled=amp):
            fx = f(ids)[0, aa_pos].float().cpu().numpy()                 # (n, 20)

        jac = np.empty((n, 20, n, 20), dtype=np.float32)
        aa_ids = torch.arange(AA_LO, AA_HI, device=ids.device)
        for s in range(0, n, per_batch):
            blk = aa_pos[s:s + per_batch]
            x = ids.repeat(len(blk) * 20, 1)
            for k, p in enumerate(blk):
                x[k * 20:(k + 1) * 20, p] = aa_ids
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=amp):
                lg = f(x)[:, aa_pos].float().cpu().numpy()
            jac[s:s + len(blk)] = lg.reshape(len(blk), 20, n, 20)
        jac -= fx                                       # broadcast over (j, b)

        return apc_correct(
            frobenius_reduce(jac, symmetrise=self.reduction)
        ).astype(np.float32)
