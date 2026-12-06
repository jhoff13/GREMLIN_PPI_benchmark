"""Methods check for the Akiyama et al. evaluation frame.

These assert the frame's internal structure and its agreement with the published
table. They are CPU-only: nothing here runs gLM2. The end-to-end value check
lives in `test_akiyama_glm2_values`, which is skipped unless scores are present.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from gremlin_ppi_bench import akiyama
from gremlin_ppi_bench.apc import _symmetrise_tensor, frobenius_reduce

REPO = Path(__file__).resolve().parent.parent

#: The published table labels this row A_B; its denominator is the A-D count.
ALIAS = {"3A0R_A_3A0R_D": "3A0R_A_3A0R_B"}


@pytest.fixture(scope="module")
def targets():
    return akiyama.load_targets()


@pytest.fixture(scope="module")
def reference():
    out = {}
    path = REPO / "data" / "reference_scores.tsv"
    for row in csv.DictReader(path.open(), delimiter="\t"):
        vals = [float(v) for v in list(row.values())[1:] if v.strip()]
        out[row["ref_key"]] = vals
    return out


def test_thirty_targets(targets):
    assert len(targets) == 30
    # Our mmCIF split has 31; these are the set differences.
    assert "3A0R_A_3A0R_D" in targets          # we build A-B
    assert "1QOP_A_1QOP_B" in targets          # absent from our split
    assert "1IXR_A_1IXR_C" not in targets      # C = 0, unscorable
    assert "2Y69_B_2Y69_C" not in targets


def test_masks_meet_in_a_common_frame(targets):
    """The two masks live in different frames but select the same count."""
    for key, t in targets.items():
        assert len(t.msa_mask) == len(t.query_seq), key
        assert len(t.cif_mask) == len(t.cif_seq) == t.contacts.shape[0], key
        assert t.cif_mask.sum() == t.msa_mask.sum(), key
        assert 0 < t.chain_break_pos < int(t.msa_mask.sum()), key


def test_masks_are_two_halves_of_one_alignment(targets):
    """query_seq[msa_mask] should equal cif_seq[cif_mask], up to substitutions.

    Exact on 21 of 30. The rest differ by a handful of residues out of several
    hundred -- point substitutions between the MSA query and the crystallised
    construct that the authors' aligner tolerates.
    """
    exact = 0
    for key, t in targets.items():
        a = np.array(list(t.query_seq))[t.msa_mask]
        b = np.array(list(t.cif_seq))[t.cif_mask]
        assert len(a) == len(b), key
        mismatches = int((a != b).sum())
        assert mismatches <= 4, f"{key}: {mismatches} mismatches"
        assert mismatches / len(a) < 0.01, key
        exact += mismatches == 0
    assert exact == 21


def test_query_is_gap_free_uppercase(targets):
    """The query is the model input, so it must be a bare protein sequence."""
    for key, t in targets.items():
        assert t.query_seq.isalpha() and t.query_seq.isupper(), key
        assert len(t.seq_a) + len(t.seq_b) == len(t.query_seq), key


def test_contact_counts_match_published_denominators(targets, reference):
    """C x published P@C must be an integer for every method, on every target.

    This is the check that the frame is the published one: it resolves all four
    targets where our independent mmCIF build disagreed with the published
    denominators (1ZUN 140 not 145, 3MML 116 not 109, 3RRL 161 not 148,
    3A0R 34 not 29) -- in every case in favour of this frame.
    """
    checked = 0
    for key, t in sorted(targets.items()):
        vals = reference.get(ALIAS.get(key, key))
        if not vals:
            continue
        truth = t.masked_truth()
        cb = t.chain_break_pos
        c = int(truth[cb:, :cb].sum())
        assert c > 0, key
        for v in vals:
            hits = v * c
            assert abs(hits - round(hits)) < 2e-7 * c, f"{key}: C={c} vs P@C={v}"
        checked += 1
    assert checked == 30      # every target keys into the table, 3A0R via ALIAS


@pytest.mark.parametrize("stem,expected", [
    ("2ONK_A_2ONK_C", 55), ("1EP3_A_1EP3_B", 91), ("4HR7_A_4HR7_B", 20),
    ("2D1P_B_2D1P_C", 40), ("1ZUN_A_1ZUN_B", 140), ("3MML_A_3MML_B", 116),
    ("3RRL_A_3RRL_B", 161), ("3A0R_A_3A0R_D", 34),
])
def test_pinned_contact_counts(targets, stem, expected):
    t = targets[stem]
    truth = t.masked_truth()
    cb = t.chain_break_pos
    assert int(truth[cb:, :cb].sum()) == expected


def test_interface_block_is_transpose_symmetric(targets):
    """The authors score the B x A block; we must get the same pairs as A x B."""
    for key, t in targets.items():
        truth = t.masked_truth()
        assert np.array_equal(truth, truth.T), key


# ---------------------------------------------------------------- reduction
@pytest.mark.parametrize("n", [5, 64, 70, 129])
def test_blockwise_tensor_symmetrisation_matches_naive(n):
    rng = np.random.default_rng(0)
    x = rng.standard_normal((n, 20, n, 20)).astype(np.float32)
    naive = (x + x.transpose(2, 3, 0, 1)) / 2
    assert np.allclose(_symmetrise_tensor(x.copy()), naive, atol=1e-6)


def test_tensor_reduction_needs_no_matrix_symmetrisation():
    """Akiyama's branch skips the matrix step because the result is already symmetric."""
    rng = np.random.default_rng(1)
    x = rng.standard_normal((40, 20, 40, 20)).astype(np.float32)
    m = frobenius_reduce(x.copy(), symmetrise="tensor")
    assert np.allclose(m, m.T, atol=1e-9)


def test_tensor_and_matrix_reductions_differ():
    """If these agreed, the distinction would not matter. They do not agree."""
    rng = np.random.default_rng(2)
    x = rng.standard_normal((30, 20, 30, 20)).astype(np.float32)
    a = frobenius_reduce(x.copy(), symmetrise="tensor")
    b = frobenius_reduce(x.copy(), symmetrise="matrix")
    assert not np.allclose(a, b, atol=1e-3)
