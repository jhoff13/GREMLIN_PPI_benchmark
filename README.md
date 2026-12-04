# GREMLIN_PPI_benchmark

Inter-chain contact prediction on the GREMLIN protein-complex set, with a
model-agnostic scorer and a working gLM2 evaluator.

The point of this repo is one thing: **score your model on a fixed benchmark and get a
number comparable to the published ones.** It is not for training a coevolution model.

```bash
pip install -e ".[glm2]"
gpb score --model glm2 --checkpoint tattabio/gLM2_650M --out results/mine.tsv
gpb compare results/mine.tsv
```

Because gLM2-class models are alignment-free, the benchmark needs only sequences plus
structural truth — so all of it is **under 1 MB and ships in git**. No downloads, no MSAs.

## The benchmark set

31 chain-pairs over 25 PDB entries. **30 are scorable**: 1IXR A-C's two chains never come
within 8 Å, so its P@C is undefined, which is also why the published reference table
leaves that row blank for every method.

| file | what |
|---|---|
| `data/complexes.json` | the 31 entries: stem, PDB, chains, lengths, `n_contacts`, `ref_key` |
| `data/sequences.faa` | 53 unique query chains, keyed `<PDB>_<CHAIN>` |
| `data/contacts/<STEM>.npz` | ground truth: `contact` (L×L), `inter` (La×Lb) |
| `data/query_masks.json` | which query positions map to a resolved PDB residue |
| `data/reference_scores.tsv` | the published per-method interface P@C |
| `results/reproduced.tsv` | our four gLM2 checkpoints plus a Potts baseline |

## Metrics

**P@C** (the benchmark metric) — precision among the top *C* predicted inter-chain pairs,
*C* = the number of true inter-chain contacts. The La×Lb block only; two different chains
share no backbone diagonal, so nothing is excluded. Equivalent to MSA Pairformer's
`get_p_at_k(..., upper_triangle=False)`.

**P@L** (a structure control) — each chain scored on its own intra-chain map, upper
triangle only, `|i−j| ≥ minsep`, *k* = that chain's mapped length. **minsep defaults to
24**, the convention behind the published numbers; 6 is reported alongside.

`minsep` affects P@L only. Interface P@C uses the full La×Lb block with no separation
filter, so no choice here changes it.

Ranking is restricted to query positions that align to a resolved PDB residue (1W85 A and
2VPZ A/B each lose one). Ties take exactly *k* — MSA Pairformer's `get_top_L_pairs`
thresholds with `vals >= cutoff` and can return more than *k*.

## Adding your model

Implement one method. Your predictor never sees the truth, so label leakage is
structurally impossible.

```python
from gremlin_ppi_bench.predictors.base import BasePredictor

class MyPredictor(BasePredictor):
    name = "mine"
    def predict_full(self, cx):            # cx.seq_a, cx.seq_b, cx.stem, ...
        return my_model(cx.seq_a, cx.seq_b)   # (L, L), higher = more likely contact
```

`predict()` slices the inter-chain block for you. If your scores are lower-is-better, pass
`--invert`. If your model needs an alignment, set `requires_msa = True` and the harness
will populate `cx.msa` from `--msa-dir`.

## Contact definition, and where it came from

Two residues are in contact when their Cβ atoms (Cα for glycine or a missing CB) are
within 8 Å; interface contacts are the inter-chain subset.

**This rule was reverse-engineered, not taken from either paper**, and the evidence for it
is partial. The published P@C values are exact rationals `k / C`, so C can be recovered
from them. Measured across all 30 scorable complexes and all five methods:

| | complexes | meaning |
|---|---|---|
| pinned | **22** | our C is exactly the published denominator |
| consistent, not pinned | 3 | every value divides by our C, but a smaller C also works: 1RM6 A-C (156, 78 also fits), 2D1P B-C (40 / 20), 2NU9 A-B (144 / 48) |
| **inconsistent** | **4** | our C cannot produce the published values: 1ZUN A-B (ours 145, theirs 140), 3A0R A-B (29 / 34), 3MML A-B (109 / 116), 3RRL A-B (148 / 161) |
| undetermined | 1 | 2Y69 B-C, where every method scored zero |

So the rule is well supported but not proven: on four complexes the reference pipeline
scored a *different interface*, and 2D1P does not pin C = 40 as was once claimed (0.6 is
12/20 as readily as 24/40). `tests/test_methods_check.py` asserts this exact partition so
it cannot quietly drift.

1IXR A-C's zero inter-chain contacts independently explain its blank row under every
method. `gpb build-truth` rebuilds `data/contacts/` from **freshly downloaded** mmCIF —
25 structures from RCSB into an empty cache — and reproduces all 31 shipped files
bit-for-bit, with 2ONK 55, 1EP3 91, 4HR7 20, 2D1P 40 and 1IXR 0.

MSA Pairformer uses `<= 8`; this uses `<= 8` too. The shipped truth was originally built
with `< 8`, and on this set the two agree exactly — no Cβ pair lies at 8.000 Å.

## Caveats — please read before quoting a number

**P@L separation: 24.** The reference table carries interface P@C only, so the
convention cannot be inferred from it — but Akiyama et al.'s own analysis notebook
settles it. `Cell_2026_analysis_notebooks/Figure2/Figure2_MSAPairformer.ipynb` scores
monomers with `get_p_at_k(..., minsep=24, upper_triangle=True)` and the interface with
`minsep=0, upper_triangle=False`. This repo defaults to 24 and matches their interface
treatment exactly; 6 is reported alongside because their `utils.compute_precision` uses
it. Always say which separation a P@L used.

**The Potts baseline is not "GREMLIN as published."** `predictors/gremlin.py` is a PyTorch
pseudo-likelihood port using Adam rather than L-BFGS-B, 150 steps at lr 0.05, a
50,000-sequence depth cap, and reweighting that counts gap–gap matches. Call it a
pseudo-likelihood Potts baseline.

**Our gLM2 numbers are a reconstruction, not the published column.** The published table
gives one number per method and no maps, so the maps were rebuilt by categorical Jacobian.
Agreement is close but not exact: **15 of 30 are bit-identical, 23 of 30 agree within a
single contact**, median |Δ| = 0.0020, r = 0.89 (0.98 once the four different-interface
complexes are removed). Means: ours 0.0535, published 0.0694 — a gap driven mostly by
3A0R alone (0 vs 8 contacts of 29).

Three causes were investigated, and they are listed with what the evidence actually shows:

1. **Different query sequences (confirmed, and the best-supported cause).** Their repo
   ships the paired MSAs for 2ONK and 1B70. 1B70's query matches ours exactly (1040
   residues), but **2ONK's is 501 residues against our 492** — it starts with our chain A,
   matches for all 492, then carries nine more C-terminal residues. Their pipeline predicts
   on the longer construct and masks down to resolved positions afterwards (`cif_mask_a`,
   `pred_mask_a`); this repo predicts on the resolved chain directly. gLM2 is
   context-sensitive, so predict-then-mask and mask-then-predict are different
   computations. This also explains why the discrepancy is erratic rather than systematic:
   it depends how much extra sequence each construct carries.
2. **Different contact truth (confirmed on four complexes).** See the contact-definition
   table above.
3. **Tensor vs matrix symmetrisation (tested, ruled out).** Their `jac_to_con` symmetrises
   the 4-D Jacobian before centering; this repo symmetrises the 2-D matrix after reduction,
   as TattaBio's notebook does. Recomputing six complexes both ways moves results by only
   1–2 contacts, does not improve agreement overall (mean |Δ| 0.0325 vs 0.0342), and breaks
   2ONK, which currently matches exactly. The default is unchanged.

Note their published `utils.get_distance_matrix` cannot have produced the maps: line 95
reads `... == chain_id) and th`, which raises `NameError` at runtime. The ground truth is
loaded from `data/Figure2_heterooligomer_contact_prediction/target_data.pkl`, which is not
in their repo, so their contact maps cannot be reproduced from public code and a direct
map-to-map diff is not possible.

Both columns ship side by side; don't average across them.

**Reference coverage is partial.** MSA Transformer is blank on four rows (1B70, 1BXR,
1RM6 A-B, 1IXR), every other method on 1IXR alone. Take column means over the non-null
subset, not over all rows.

**The set has not been reconciled against the paper.** The eLife abstract describes "the
50S ribosomal unit and 28 additional bacterial protein complexes"; this repo holds 31
chain-pairs over 25 entries and the reference table has 32 keys (`1QOP_A_1QOP_B` has no
sequence here). These are not obviously the same set. Treat it as "the set the reference
table covers", not as a verified reproduction of the paper's benchmark.

## Methods check

`tests/test_methods_check.py` asserts the port against known numbers, with MSA Pairformer's
scorers transcribed into `tests/reference_impl.py` as the comparison target.

```bash
pytest -m "not gpu"      # no GPU, no model, no network
pytest -m gpu            # one complex end to end, needs a GPU and a checkpoint
```

Verified end to end against `tattabio/gLM2_650M` loaded from the hub: 2ONK A-C 0.2909,
3G5O A-B 0.4239 (39/92), 3IP4 A-C 0.1096 (16/146) — the recorded values exactly.

**Pin the revision for anything you quote.** `trust_remote_code=True` executes modeling
code from the checkpoint, so an unpinned hub id runs whatever that code is today; the hub
copy of `modeling_glm2.py` has already changed once relative to the local copy these
numbers were produced with. Pass `--revision <sha>`.

It checks the contact counts, that `score_interface`/`score_chain` match `get_p_at_k`/
`get_p_at_l` to 1e-12, the APC reduction against `jac_to_contact`, the reference table's
integrity and per-method means, and the headline means of every baseline.

## Reference baselines

| method | mean P@C (30 complexes) |
|---|---|
| MSA Pairformer (published) | 0.4661 |
| MSA Transformer (published, n=27) | 0.2248 |
| Potts baseline on contig-paired OMG MSAs | 0.1908 |
| Inverse covariance (published) | 0.1257 |
| gLM2 650M step1M | 0.0737 |
| gLM2 650M (published column) | 0.0694 |
| gLM2 650M (this reconstruction) | 0.0535 |
| ESM2 (published) | 0.0229 |
| gLM2 150M | 0.0180 |
| gLM2 150M no-prune | 0.0103 |

The Potts arm is fitted to a deep contig-paired MSA per complex, which the gLM2 arms never
see. That comparison measures how much alignment signal a genomic language model carries
implicitly; it is not like-for-like.

## Citation

**Benchmark set** — Ovchinnikov S, Kamisetty H, Baker D. *Robust and accurate prediction
of residue-residue interactions across protein interfaces using evolutionary information.*
eLife 2014;3:e02030. [doi:10.7554/eLife.02030](https://doi.org/10.7554/eLife.02030)

**Reference values** in `data/reference_scores.tsv` — Akiyama Y, Zhang Z, Tang O, Kim RS,
Mirdita M, Steinegger M, Ovchinnikov S. *Expanding the scope of protein language modeling
to protein-protein interactions with MSA Pairformer.* Cell 2026;189(16):4964-4979.e8.
[doi:10.1016/j.cell.2026.06.029](https://doi.org/10.1016/j.cell.2026.06.029), PMID 42480528.
Every per-method interface P@C in this repo comes from that paper; the 2014 paper is the
source of the complex set, not of the scores.

**Reference implementations** consulted and tested against:
[MSA_Pairformer](https://github.com/yoakiyama/MSA_Pairformer) by Yo Akiyama
(`get_contacts`, `get_p_at_k`, `get_p_at_l`, `download_rcsb_pdb`) and
[gLM2](https://github.com/TattaBio/gLM2) (`categorical_jacobian_gLM2.ipynb`).
Both are transcribed into `tests/reference_impl.py` as the comparison target.
