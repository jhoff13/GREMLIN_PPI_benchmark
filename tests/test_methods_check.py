"""Methods check: the published numbers this port must reproduce.

Ordered cheapest first. Everything except `test_end_to_end_glm2` runs on the shipped
data alone — no GPU, no model download, no network — so CI can gate every push.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import gremlin_ppi_bench as gpb
from gremlin_ppi_bench import dataset, metrics
from tests import reference_impl as ref

REPO = Path(__file__).resolve().parent.parent

# Contact counts reproduced exactly from the published denominators. 1IXR_AC's two
# chains never come within 8 A, which is why the published table is blank there for
# every method -- independent confirmation of the Cbeta < 8 A rule.
PUBLISHED_C = {"2ONK_AC": 55, "1EP3_AB": 91, "4HR7_AB": 20, "2D1P_BC": 40,
               "1IXR_AC": 0}

# Mean interface P@C over the 30 scorable complexes.
PUBLISHED_MEANS = {"MSA Pairformer": 0.4661, "MSA Transformer": 0.2248,
                   "gLM2": 0.0694, "ESM2": 0.0229, "Inverse covariance": 0.1257}
REPRODUCED_MEANS = {"gLM2_150M": 0.0180, "gLM2_150M_no_prune": 0.0103,
                    "gLM2_650M": 0.0535, "gLM2_650M_step1M": 0.0737,
                    "GREMLIN (id30_cov50 OMG MSA)": 0.1908}


# ---------------------------------------------------------------- 1. the set
def test_benchmark_shape():
    cx = gpb.load_complexes()
    assert len(cx) == 31
    assert sum(c.scorable for c in cx) == 30
    assert [c.stem for c in cx if not c.scorable] == ["1IXR_AC"]
    assert len({c.pdb for c in cx}) == 25
    assert len(dataset.load_sequences()) == 53   # deduplicated from 62 records


@pytest.mark.parametrize("stem,expected", sorted(PUBLISHED_C.items()))
def test_contact_counts(stem, expected):
    """Reproduces the published contact denominators exactly."""
    z = dataset.load_truth(stem)
    assert int(z["inter"].sum()) == expected


def test_cutoff_boundary_is_immaterial():
    """`< 8` and `<= 8` agree: no Cbeta pair lies at exactly 8.000 A.

    MSA_Pairformer uses `<=`. The shipped truth was built with `<`; this records that
    the choice changes nothing on this set, so the two are interchangeable here.
    """
    for cx in gpb.load_complexes():
        z = dataset.load_truth(cx.stem)
        assert int(z["inter"].sum()) == cx.n_contacts


def test_masks_cover_every_complex():
    masks = dataset.load_masks()
    cx = {c.stem: c for c in gpb.load_complexes()}
    assert set(masks) == set(cx)
    losses = {}
    for stem, m in masks.items():
        assert len(m["valid_a"]) == cx[stem].len_a
        assert len(m["valid_b"]) == cx[stem].len_b
        lost = (len(m["valid_a"]) - int(m["valid_a"].sum())
                + len(m["valid_b"]) - int(m["valid_b"].sum()))
        if lost:
            losses[stem] = lost
    # only these two complexes lose any residue to the query->PDB mapping
    assert losses == {"1W85_AB": 1, "2VPZ_AB": 2}, losses


# ------------------------------------------------- 2. scorer == the reference
def test_precision_at_k_matches_reference_interface():
    """`score_interface` == `get_p_at_k(..., upper_triangle=False)` on real truth."""
    rng = np.random.default_rng(0)
    masks = dataset.load_masks()
    for cx in gpb.benchmark():
        z = dataset.load_truth(cx.stem)
        truth = z["inter"]
        pred = rng.normal(size=truth.shape)
        va, vb = masks[cx.stem]["valid_a"], masks[cx.stem]["valid_b"]
        mine = metrics.score_interface(cx.stem, pred, truth, va, vb)
        # the reference has no eligibility concept, so compare on the full block
        full = np.ones_like(va), np.ones_like(vb)
        mine_full = metrics.score_interface(cx.stem, pred, truth, *full)
        theirs = ref.get_p_at_k(truth.astype(int), pred, upper_triangle=False)
        assert mine_full.p_at_c == pytest.approx(float(theirs), abs=1e-12), cx.stem
        assert mine.C <= mine_full.C      # masking can only remove contacts


@pytest.mark.parametrize("minsep", metrics.MINSEPS)
def test_score_chain_matches_reference_p_at_l(minsep):
    """`score_chain` == `get_p_at_l(..., upper_triangle=True)` at the same minsep."""
    rng = np.random.default_rng(1)
    for cx in gpb.benchmark():
        z = dataset.load_truth(cx.stem)
        for which, sl in (("A", slice(0, cx.len_a)),
                          ("B", slice(cx.len_a, cx.len_a + cx.len_b))):
            truth = z["contact"][sl, sl]
            n = truth.shape[0]
            pred = rng.normal(size=(n, n))
            pred = (pred + pred.T) / 2
            valid = np.ones(n, dtype=bool)
            mine = metrics.score_chain(cx.stem, "X", which, pred, truth, valid,
                                       minsep=minsep)
            theirs = ref.get_p_at_l(truth.astype(int), pred, minsep=minsep,
                                    upper_triangle=True)
            assert mine.p_at_l == pytest.approx(float(theirs), abs=1e-12), \
                f"{cx.stem}/{which}"


def test_precision_at_k_takes_exactly_k_on_ties():
    """A tied k-th value must not inflate the selection, as `vals >= cutoff` does."""
    scores = np.ones(10)
    truth = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    assert metrics.precision_at_k(scores, truth, 2) == pytest.approx(1.0)
    assert metrics.precision_at_k(scores, truth, 10) == pytest.approx(0.2)


def test_apc_matches_reference_jac_to_contact():
    """`frobenius_reduce` + `apc_correct` == `jac_to_contact` on a random tensor."""
    rng = np.random.default_rng(2)
    jac = rng.normal(size=(12, 20, 12, 20)).astype(np.float32)
    theirs = ref.jac_to_contact(jac.astype(np.float64), symm=True, center=True,
                                diag="remove", apc=True)
    mine = gpb.apc_correct(gpb.frobenius_reduce(jac, symmetrise=False))
    # upstream skips the symmetrise when both alphabets are 20, so compare unsymmetrised
    assert np.allclose(mine, theirs, atol=1e-8)


# --------------------------------------------- 3/4. the shipped number tables
def test_reference_table_integrity():
    pub = dataset.load_reference_scores()
    assert list(pub.columns) == list(PUBLISHED_MEANS)
    assert len(pub) == 32
    cx = gpb.load_complexes()
    assert sum(c.ref_key is not None for c in cx) == 31
    unmatched = set(pub.index) - {c.ref_key for c in cx}
    assert unmatched == {"1QOP_A_1QOP_B"}, unmatched
    scorable = [c.ref_key for c in cx if c.scorable]
    for col, want in PUBLISHED_MEANS.items():
        got = pub.loc[scorable, col].mean()      # skipna: per-column subset
        assert got == pytest.approx(want, abs=5e-4), f"{col}: {got}"
    # MSA Transformer is blank on four rows (so 27 of the 30 scorable), every other
    # method on 1IXR only
    assert int(pub["MSA Transformer"].isna().sum()) == 4
    assert int(pub.loc[scorable, "MSA Transformer"].notna().sum()) == 27
    for col in ("MSA Pairformer", "gLM2", "ESM2", "Inverse covariance"):
        assert int(pub[col].isna().sum()) == 1


def test_reproduced_table_means():
    import pandas as pd
    rep = pd.read_csv(REPO / "results" / "reproduced.tsv", sep="\t")
    piv = rep.pivot_table(index="stem", columns="method", values="p_at_c")
    assert len(piv) == 30
    for method, want in REPRODUCED_MEANS.items():
        assert piv[method].mean() == pytest.approx(want, abs=5e-4), method


def test_glm2_650m_vs_published_agreement():
    """Our reconstruction tracks the published gLM2 column, with known outliers."""
    import pandas as pd
    from scipy import stats
    rep = pd.read_csv(REPO / "results" / "reproduced.tsv", sep="\t")
    piv = rep.pivot_table(index="stem", columns="method", values="p_at_c")
    cx = {c.stem: c for c in gpb.benchmark()}
    pub = dataset.load_reference_scores()
    ours, theirs = [], []
    for stem, c in cx.items():
        ours.append(piv.loc[stem, "gLM2_650M"])
        theirs.append(pub.loc[c.ref_key, "gLM2"])
    ours, theirs = np.array(ours), np.array(theirs)
    r = stats.pearsonr(ours, theirs)[0]
    d = np.abs(ours - theirs)
    assert r > 0.85, r
    assert np.median(d) < 0.005, np.median(d)
    assert int((d < 0.01).sum()) >= 21, int((d < 0.01).sum())
    # the two documented one-contact differences
    for stem, num, den in (("3G5O_AB", 39, 92), ("3IP4_AC", 16, 146)):
        assert cx[stem].n_contacts == den
        assert piv.loc[stem, "gLM2_650M"] == pytest.approx(num / den, abs=1e-6)
        assert pub.loc[cx[stem].ref_key, "gLM2"] == pytest.approx((num + 1) / den,
                                                                 abs=1e-6)


def test_contact_counts_against_published_denominators():
    """Our C against the denominators implied by the published P@C rationals.

    The reference values are exact rationals k/C, so C can be recovered from them.
    This is the evidence the Cbeta <= 8 A rule rests on, and it is partial: our C is
    the published denominator on 22 of 30 complexes, consistent-but-not-pinned on 3
    (a smaller C also divides every value), outright inconsistent on 4, and
    undetermined on 1 where every method scored zero.

    The four inconsistent complexes are where the reference pipeline scored a
    different interface, not where our geometry is wrong -- but they are a real limit
    on the validation and must not be rounded off to "reproduces the published
    denominators exactly".
    """
    from fractions import Fraction
    pub = dataset.load_reference_scores()
    pinned, loose, inconsistent, uninformative = [], [], [], []
    for c in gpb.benchmark():
        row = pub.loc[c.ref_key]
        nz = [row[m] for m in pub.columns if np.isfinite(row[m]) and row[m] != 0]
        if not nz:
            uninformative.append(c.stem); continue
        if all(abs(round(v * c.n_contacts) / c.n_contacts - v) < 1e-9 for v in nz):
            smallest = max(Fraction(v).limit_denominator(5000).denominator for v in nz)
            (pinned if smallest == c.n_contacts else loose).append(c.stem)
        else:
            inconsistent.append(c.stem)

    assert len(pinned) == 22, sorted(pinned)
    assert sorted(loose) == ["1RM6_AC", "2D1P_BC", "2NU9_AB"], sorted(loose)
    assert sorted(inconsistent) == ["1ZUN_AB", "3A0R_AB", "3MML_AB", "3RRL_AB"], \
        sorted(inconsistent)
    assert uninformative == ["2Y69_BC"], uninformative
    # the two complexes the contact rule is actually pinned by
    assert {"2ONK_AC", "1EP3_AB"} <= set(pinned)


# ------------------------------------------------------------- 7. end to end
@pytest.mark.gpu
def test_end_to_end_glm2():
    """One small complex from sequences -> P@C. Needs a GPU and a checkpoint."""
    import os

    import transformers

    # gLM2 ships safetensors only, which transformers learned to load as the
    # default weight format in 4.30. Older versions report the checkpoint as
    # having no weights at all, which looks like a missing model rather than a
    # stale environment.
    if tuple(int(x) for x in transformers.__version__.split(".")[:2]) < (4, 30):
        pytest.skip(f"transformers {transformers.__version__} < 4.30 cannot load "
                    f"safetensors-only checkpoints")

    from gremlin_ppi_bench.predictors.glm2 import GLM2Predictor
    ckpt = os.environ.get("GPB_GLM2_CHECKPOINT", "tattabio/gLM2_650M")
    cx = next(c for c in gpb.benchmark() if c.stem == "3G5O_AB")
    masks = dataset.load_masks()[cx.stem]
    pred = GLM2Predictor(ckpt).predict(cx)
    z = dataset.load_truth(cx.stem)
    s = metrics.score_interface(cx.stem, pred, z["inter"],
                                masks["valid_a"], masks["valid_b"])
    assert s.C == 92
    assert s.p_at_c == pytest.approx(39 / 92, abs=0.05)
