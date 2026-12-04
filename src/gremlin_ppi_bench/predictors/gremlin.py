"""GREMLIN (Potts model by pseudo-likelihood) as an optional MSA baseline.

NOT "GREMLIN as published". This is a PyTorch port of the GREMLIN_TF reference
notebook with substantive differences:

  * Adam with a cosine schedule, not L-BFGS-B
  * 150 steps at lr 0.05 (the reference runs to convergence)
  * sequences beyond --max-depth 50000 are dropped
  * the 80%-identity reweighting counts gap-gap matches as matches

Any of those can move P@C. Quote it as "a pseudo-likelihood Potts baseline", never as
GREMLIN. It is here so the benchmark has a coevolution reference arm, not to reproduce
the 2014 method.

The defaults below are the values actually used for the published comparison; the
analysis project's CLI defaulted to 100 steps at lr 0.01, which is not what produced
any number anyone has quoted.
"""
from __future__ import annotations

import numpy as np

from ..apc import apc_correct
from ..dataset import Complex
from .base import BasePredictor

__all__ = ["GremlinPredictor"]

GAP, STATES = 20, 21
AA = "ACDEFGHIKLMNPQRSTVWY"


def load_paired_msa(cx: Complex) -> np.ndarray:
    """Read a paired FASTA into an (N, L) int8 MSA, row 0 being the query.

    Expects the alignment already projected onto query coordinates, i.e. every record
    exactly len_a + len_b characters with insertions dropped -- the a3m convention.
    """
    idx = {c: i for i, c in enumerate(AA)}
    L = cx.len_a + cx.len_b
    rows, buf = [], []
    def flush():
        if buf:
            s = "".join(buf)
            if len(s) != L:
                raise ValueError(f"{cx.stem}: record of length {len(s)}, expected {L}; "
                                 f"the MSA must be in query coordinates")
            rows.append([idx.get(ch, GAP) for ch in s])
    for line in cx.msa.read_text().splitlines():
        if line.startswith(">"):
            flush(); buf.clear()
        elif line:
            buf.append(line.strip())
    flush()
    return np.asarray(rows, dtype=np.int8)


class GremlinPredictor(BasePredictor):
    """Fits a Potts model to the complex's paired MSA. Needs `--msa-dir`."""

    requires_msa = True
    name = "gremlin"

    def __init__(self, *, steps: int = 150, lr: float = 0.05,
                 max_depth: int = 50_000, seed: int = 0, device: str | None = None,
                 reweight_cutoff: float = 0.8, lam_v: float = 0.01):
        import torch
        self._torch = torch
        self.steps, self.lr = steps, lr
        self.max_depth, self.seed = max_depth, seed
        self.reweight_cutoff, self.lam_v = reweight_cutoff, lam_v
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    # ------------------------------------------------------------------ fit
    def _seq_weights(self, msa_t):
        """1 / (number of sequences within `reweight_cutoff` identity).

        Note this counts gap-gap matches as matches, which inflates the weight of
        sparsely-covered rows. It is what produced the published comparison, so it is
        reproduced rather than corrected.
        """
        torch = self._torch
        N, L = msa_t.shape
        oh = torch.nn.functional.one_hot(msa_t.long(), STATES).to(torch.float16)
        oh = oh.reshape(N, L * STATES)
        counts = torch.zeros(N, device=msa_t.device)
        thresh = self.reweight_cutoff * L
        for i in range(0, N, 2048):
            blk = oh[i:i + 2048]
            counts[i:i + 2048] = ((blk @ oh.T) > thresh).sum(1).float()
        return 1.0 / counts

    def fit(self, msa: np.ndarray, *, verbose: bool = False) -> tuple[np.ndarray, dict]:
        """Fit the Potts model to an (N, L) int8 MSA; returns the APC map and info."""
        torch = self._torch
        if self.max_depth and len(msa) > self.max_depth:
            rng = np.random.default_rng(self.seed)
            keep = np.concatenate([[0], 1 + rng.choice(len(msa) - 1,
                                                       self.max_depth - 1,
                                                       replace=False)])
            msa = np.ascontiguousarray(msa[np.sort(keep)])
        N, L = msa.shape
        dev = self.device
        msa_t = torch.from_numpy(msa).to(dev)
        w = self._seq_weights(msa_t)
        neff = w.sum()

        V = torch.zeros(L, STATES, device=dev, requires_grad=True)
        Wp = torch.zeros(L, STATES, L, STATES, device=dev, requires_grad=True)
        opt = torch.optim.Adam([V, Wp], lr=self.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=self.steps, eta_min=self.lr * 0.05)
        eye = torch.eye(L, device=dev)[:, None, :, None]
        lam_w = self.lam_v * (L - 1) * 20.0
        # sized by activation memory, not by the coupling tensor
        chunk = int(np.clip(2.0e8 / (L * STATES * 4 * 3), 512, N))

        hist = []
        for step in range(self.steps):
            opt.zero_grad(set_to_none=True)
            W = Wp * (1 - eye)
            W = 0.5 * (W + W.permute(2, 3, 0, 1))
            total = 0.0
            for i in range(0, N, chunk):
                sl = slice(i, min(i + chunk, N))
                oh = torch.nn.functional.one_hot(msa_t[sl].long(), STATES).float()
                logits = V + torch.tensordot(oh, W, dims=([1, 2], [0, 1]))
                cce = -(oh * torch.log_softmax(logits, -1)).sum(-1).sum(-1)
                # normalised by Neff *and* L: a constant rescale that leaves the
                # optimum alone but puts one learning rate on scale across lengths
                part = (w[sl] * cce).sum() / (neff * L)
                part.backward(retain_graph=True)
                total += part.item()
            reg = (self.lam_v * (V ** 2).sum()
                   + lam_w * (Wp ** 2).sum() * 0.5) / (neff * L)
            reg.backward()
            opt.step(); sched.step()
            hist.append(total + reg.item())
            if verbose and (step % 25 == 0 or step == self.steps - 1):
                print(f"  step {step:>4}  loss {hist[-1]:.5f}", flush=True)

        with torch.no_grad():
            W = Wp * (1 - eye)
            W = 0.5 * (W + W.permute(2, 3, 0, 1))
            raw = torch.sqrt((W[:, :20, :, :20] ** 2).sum((1, 3))).cpu().numpy()
        return apc_correct(raw), {"neff": float(neff), "N": int(N), "L": int(L),
                                  "loss_first": hist[0], "loss_last": hist[-1]}

    def predict_full(self, cx: Complex) -> np.ndarray:
        self.check_inputs(cx)
        msa = load_paired_msa(cx)
        apc, _info = self.fit(msa)
        return apc.astype(np.float32)
