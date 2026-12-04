"""Contact ground truth from mmCIF.

Two residues are in contact when their C-beta atoms (C-alpha for glycine, or where CB
is absent) are within 8 A. Interface contacts are the inter-chain subset.

PROVENANCE: this rule was not taken from the paper -- it was reverse-engineered and
then validated. It reproduces the published contact denominators exactly on 2ONK (55),
1EP3 (91), 4HR7 (20) and 2D1P (40), and 1IXR A-C's zero inter-chain contacts explain
why the published table is blank for that row under every method.

Query sequences are the resolved PDB chains, but the mapping is established by explicit
global alignment rather than assumed, so a residue the structure is missing is handled
instead of silently shifting every downstream index. That alignment also yields the
eligibility masks: a query position with no resolved partner cannot be adjudicated and
is excluded from ranking.

Differences from MSA_Pairformer's `utils.get_distance_matrix`, both deliberate:
  * it requires CB on every non-glycine residue and would silently drop one that lacks
    it, changing L; this falls back to CA.
  * it selects chains by whitespace column index (`l.split()[6] == chain_id`), which
    breaks when auth and label asym ids disagree; this uses Bio.PDB.
"""
from __future__ import annotations

import os
import urllib.request
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
from Bio import Align                                              # noqa: E402
from Bio.PDB import MMCIFParser                                    # noqa: E402
from Bio.PDB.Polypeptide import is_aa, three_to_index, index_to_one  # noqa: E402

__all__ = ["CUTOFF", "default_cache", "fetch_cif", "chain_residues", "seq_of",
           "cb_coord", "map_query", "build_truth"]

#: Contacts are `distance <= CUTOFF`. MSA_Pairformer uses `<=`; the shipped truth was
#: built with `<`. On this set the two agree exactly -- no C-beta pair lies at 8.000 A
#: -- so the boundary is immaterial here, but `<=` is the convention to match.
CUTOFF = 8.0


def default_cache() -> Path:
    """Where fetched mmCIFs are kept. Override with $GPB_PDB_CACHE."""
    env = os.environ.get("GPB_PDB_CACHE")
    if env:
        return Path(env)
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "gpb" / "pdb"


def fetch_cif(pdb: str, cache: Path | None = None) -> Path:
    """Return a local mmCIF for `pdb`, downloading from RCSB on first use."""
    cache = Path(cache) if cache is not None else default_cache()
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{pdb.upper()}.cif"
    if not path.exists() or path.stat().st_size == 0:
        urllib.request.urlretrieve(
            f"https://files.rcsb.org/download/{pdb.upper()}.cif", path)
    return path


def chain_residues(model, chain: str) -> list:
    """Standard amino acids of `chain` that have a usable centre."""
    out = []
    for r in model[chain]:
        if not is_aa(r, standard=True):
            continue
        if "CA" not in r:
            continue
        out.append(r)
    return out


def cb_coord(residue) -> np.ndarray:
    """C-beta, falling back to C-alpha for glycine or a missing CB."""
    return residue["CB"].coord if "CB" in residue else residue["CA"].coord


def seq_of(residues) -> str:
    chars = []
    for r in residues:
        try:
            chars.append(index_to_one(three_to_index(r.get_resname())))
        except Exception:
            chars.append("X")
    return "".join(chars)


def map_query(query: str, pdbseq: str) -> tuple[np.ndarray, float]:
    """query index -> PDB residue index (-1 where unmapped), by global alignment."""
    al = Align.PairwiseAligner(mode="global", open_gap_score=-10,
                               extend_gap_score=-0.5, substitution_matrix=None,
                               match_score=2, mismatch_score=-1)
    aln = al.align(query, pdbseq)[0]
    m = np.full(len(query), -1, dtype=int)
    for (qs, qe), (ts, _te) in zip(aln.aligned[0], aln.aligned[1]):
        for k in range(qe - qs):
            m[qs + k] = ts + k
    return m, aln.score


def build_truth(pdb: str, chain_a: str, chain_b: str, seq_a: str, seq_b: str,
                *, cutoff: float = CUTOFF, cache: Path | None = None) -> dict:
    """Contact truth and eligibility masks for one complex.

    Returns `contact` (LxL bool, query coordinates), `inter` (La x Lb), `len_a`,
    `len_b`, `valid_a`, `valid_b`, and the mapped counts.
    """
    model = next(MMCIFParser(QUIET=True)
                 .get_structure(pdb, fetch_cif(pdb, cache)).get_models())
    RA, RB = chain_residues(model, chain_a), chain_residues(model, chain_b)
    ma, _ = map_query(seq_a, seq_of(RA))
    mb, _ = map_query(seq_b, seq_of(RB))

    La, Lb = len(seq_a), len(seq_b)
    X = np.concatenate([np.array([cb_coord(r) for r in RA]),
                        np.array([cb_coord(r) for r in RB])])
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    close = D <= cutoff

    idx = np.concatenate([np.where(ma >= 0, ma, -1),
                          np.where(mb >= 0, mb + len(RA), -1)])
    full = np.zeros((La + Lb, La + Lb), dtype=bool)
    vi = np.where(idx >= 0)[0]
    full[np.ix_(vi, vi)] = close[np.ix_(idx[vi], idx[vi])]
    np.fill_diagonal(full, False)

    return dict(contact=full, inter=full[:La, La:], len_a=La, len_b=Lb,
                valid_a=(ma >= 0), valid_b=(mb >= 0),
                mapped_a=int((ma >= 0).sum()), mapped_b=int((mb >= 0).sum()),
                pdb_res_a=len(RA), pdb_res_b=len(RB))
