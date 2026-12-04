"""The benchmark set: complexes, sequences, contact truth and eligibility masks.

Everything here reads from the repo's own `data/` directory, which is under 1 MB and
ships in git. No network, no GPU, no cluster paths.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

__all__ = ["Complex", "DATA_DIR", "load_complexes", "load_sequences",
           "load_truth", "load_masks", "load_reference_scores", "benchmark"]

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"


@dataclass(frozen=True)
class Complex:
    """One benchmark entry. `msa` is set only when a predictor needs an alignment."""
    stem: str                 # "2ONK_AC"
    pdb: str                  # "2ONK"
    chain_a: str              # "A"
    chain_b: str              # "C"
    seq_a: str
    seq_b: str
    n_contacts: int           # C, the inter-chain contact count
    ref_key: str | None       # row key in reference_scores.tsv
    msa: Path | None = None

    @property
    def len_a(self) -> int:
        return len(self.seq_a)

    @property
    def len_b(self) -> int:
        return len(self.seq_b)

    @property
    def scorable(self) -> bool:
        """False for 1IXR_AC: its chains never come within 8 A, so P@C is undefined."""
        return self.n_contacts > 0


def _read_fasta(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    head, buf = None, []
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            if head is not None:
                out[head] = "".join(buf)
            head, buf = line[1:].split()[0], []
        elif line:
            buf.append(line.strip())
    if head is not None:
        out[head] = "".join(buf)
    return out


@lru_cache(maxsize=1)
def load_sequences(data_dir: Path = DATA_DIR) -> dict[str, str]:
    """53 unique query chains, keyed `<PDB>_<CHAIN>`."""
    return _read_fasta(Path(data_dir) / "sequences.faa")


@lru_cache(maxsize=1)
def load_masks(data_dir: Path = DATA_DIR) -> dict[str, dict[str, np.ndarray]]:
    """Per-chain boolean 'this query position maps to a resolved PDB residue'."""
    raw = json.loads((Path(data_dir) / "query_masks.json").read_text())
    return {stem: {k: np.asarray(v, dtype=bool) for k, v in rec.items()}
            for stem, rec in raw.items()}


def load_truth(stem: str, data_dir: Path = DATA_DIR) -> dict[str, np.ndarray]:
    """Contact truth for one complex: `contact` (LxL), `inter` (La x Lb), lengths."""
    z = np.load(Path(data_dir) / "contacts" / f"{stem}.npz")
    return {k: z[k] for k in z.files}


@lru_cache(maxsize=1)
def load_complexes(data_dir: Path = DATA_DIR) -> tuple[Complex, ...]:
    """All 31 complexes, sorted by stem. 30 are scorable."""
    recs = json.loads((Path(data_dir) / "complexes.json").read_text())
    seqs = load_sequences(data_dir)
    out = []
    for r in recs:
        a, b = f"{r['pdb']}_{r['chain_a']}", f"{r['pdb']}_{r['chain_b']}"
        cx = Complex(stem=r["stem"], pdb=r["pdb"],
                     chain_a=r["chain_a"], chain_b=r["chain_b"],
                     seq_a=seqs[a], seq_b=seqs[b],
                     n_contacts=r["n_contacts"], ref_key=r["ref_key"])
        if (cx.len_a, cx.len_b) != (r["len_a"], r["len_b"]):
            raise ValueError(
                f"{cx.stem}: sequence lengths {(cx.len_a, cx.len_b)} disagree with "
                f"the recorded {(r['len_a'], r['len_b'])}")
        out.append(cx)
    return tuple(out)


def load_reference_scores(data_dir: Path = DATA_DIR):
    """The published per-method interface P@C table, indexed by `ref_key`.

    Interface P@C only — there is no published P@L in this file. MSA Transformer is
    blank on four rows (1B70, 1BXR, 1RM6_AB, 1IXR) and every other method on 1IXR,
    so means must be taken over the non-null subset per column, not over all rows.
    """
    import pandas as pd
    return pd.read_csv(Path(data_dir) / "reference_scores.tsv", sep="\t",
                       index_col="ref_key")


def benchmark(scorable_only: bool = True, msa_dir: Path | None = None
              ) -> tuple[Complex, ...]:
    """The evaluation set. Defaults to the 30 complexes with a defined P@C."""
    cx = load_complexes()
    if scorable_only:
        cx = tuple(c for c in cx if c.scorable)
    if msa_dir is not None:
        md = Path(msa_dir)
        cx = tuple(Complex(**{**c.__dict__, "msa": md / f"{c.stem}.paired.faa"})
                   for c in cx)
    return cx
