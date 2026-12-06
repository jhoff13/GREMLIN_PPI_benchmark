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

That scores the 30 complexes in the frame the published numbers were computed in. Add
`--frame default` for this repo's independent mmCIF build — see below.

Because gLM2-class models are alignment-free, the benchmark needs only sequences plus
structural truth — so all of it is **under 1 MB and ships in git**. No downloads, no MSAs.

**[docs/METHOD.md](docs/METHOD.md)** gives the full computation as pseudocode: categorical
Jacobian, APC reduction, contact truth, frame reconciliation and P@C — including the three
places this is easy to get wrong.

## The benchmark set

**30 chain-pairs** over 25 PDB entries, as scored by default.

The independent `--frame default` build has 31: it adds 1IXR A-C and 2Y69 B-C, drops
1QOP A-B, and pairs 3A0R as A-B rather than A-D. 1IXR A-C is unscorable either way — its
two chains never come within 8 Å, so P@C is undefined, which is why the published
reference table leaves that row blank for every method.

| file | what |
|---|---|
| `data/complexes.json` | the 31 entries: stem, PDB, chains, lengths, `n_contacts`, `ref_key` |
| `data/sequences.faa` | 53 unique query chains, keyed `<PDB>_<CHAIN>` |
| `data/contacts/<STEM>.npz` | ground truth: `contact` (L×L), `inter` (La×Lb) |
| `data/query_masks.json` | which query positions map to a resolved PDB residue |
| `data/reference_scores.tsv` | the published per-method interface P@C |
| `data/akiyama_frame/<KEY>.npz` | the default scoring frame: 30 targets, as the authors defined them |
| `results/reproduced.tsv` | our four gLM2 checkpoints plus a Potts baseline |
| `results/akiyama_650M_*.tsv` | gLM2 650M in the authors' frame, bfloat16 and float32 |

## The second frame

`gpb score` uses the authors' evaluation frame by default, because that is the one whose
numbers are comparable to the published table — gLM2 650M reaches **28/30 exact** in it.

A second, independent frame built from mmCIF by this repo ships alongside it under
`--frame default`. It is self-contained and regenerable from RCSB, which is how the
placeholder-coordinate inflation in the published maps was caught, but it reaches only
15/30 against the published column and disagrees with the paper on four contact
denominators. Use it to audit the ground truth, not to quote comparable numbers.

The frames differ in the model input, the scoring frame, the Jacobian reduction and the
complex list. [docs/METHOD.md](docs/METHOD.md) has the full computation; the caveats below
have the evidence. **Don't average across them.**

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

Full pseudocode for both metrics, and for everything upstream of them, is in
[docs/METHOD.md](docs/METHOD.md).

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

**This rule was reverse-engineered, not taken from either paper.** The published P@C
values are exact rationals `k / C`, so C can be recovered from them. Measured across the
30 scorable complexes of this split and all five methods:

| | complexes | meaning |
|---|---|---|
| pinned | **22** | our C is exactly the published denominator |
| consistent, not pinned | 3 | every value divides by our C, but a smaller C also works: 1RM6 A-C (156, 78 also fits), 2D1P B-C (40 / 20), 2NU9 A-B (144 / 48) |
| **inconsistent** | **4** | our C cannot produce the published values: 1ZUN A-B (ours 145, theirs 140), 3A0R A-B (29 / 34), 3MML A-B (109 / 116), 3RRL A-B (148 / 161) |
| undetermined | 1 | 2Y69 B-C, where every method scored zero |

Note 2D1P does not pin C = 40 as was once claimed (0.6 is 12/20 as readily as 24/40).

**All four inconsistencies are resolved, and they were ours.** The authors' own frame
(`data/akiyama_frame`, see below) gives 1ZUN 140, 3MML 116, 3RRL 161 and 3A0R 34 — the
published denominator in every case — and `C x published P@C` is an integer for all 30
targets across all five methods, with no exceptions. The cause is structural: this split
deletes unresolved residues before measuring distances, while the reference pipeline keeps
them and masks afterwards, so on these four complexes the two measure a *different
interface*. Both partitions are asserted in the test suite
(`test_methods_check.py`, `test_akiyama_frame.py`) so neither can quietly drift.

One finding worth recording: the published table's **3A0R row is keyed `3A0R_A_3A0R_B`
but its denominator is 34, the A-D contact count** — x34 yields integer hit counts for all
five methods, x29 yields none, and the authors' own data keys it A-D. Same complex,
mislabelled chain. This split builds A-B, which is why 3A0R was its single worst
disagreement.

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
In this split's own frame, agreement is close but not exact: **15 of 30 are bit-identical,
23 of 30 agree within a single contact**, median |D| = 0.0020, r = 0.89. Means: ours
0.0535, published 0.0694.

That gap is now explained, and it was never the method. Three differences were
investigated:

1. **The query sequence (confirmed, and the dominant cause).** Their
   `Figure2_GLM2_categorical_jacobian.ipynb` reads the query straight out of the
   alignment -- `query_seq = oFile.readlines()[1].strip()` -- and that string is the model
   input. It is neither SEQRES nor the resolved chain: for 2ONK the three are 524, 501 and
   492 residues. This split predicts on the resolved chain, so gLM2 is seeing a different
   protein, and nothing downstream can undo that.
2. **Scoring intersects rather than pads (confirmed).** Their scoring applies two masks in
   two different frames -- `pred[msa_mask][:, msa_mask]` and `truth[cif_mask][:, cif_mask]`
   -- which always select equal counts. Positions present in only one frame are deleted
   from *both sides*. Padding the truth up to the query frame instead leaves those
   positions in the ranking pool carrying real predicted scores against a truth of 0 by
   construction, which can only displace a hit: a weakly downward-biased estimate of the
   same quantity.
3. **Tensor vs matrix symmetrisation (confirmed, a real difference).** Their `jac_to_con`
   symmetrises the 4-D Jacobian *before* centering and then skips the matrix step; this
   split symmetrises the 2-D matrix after reduction, as TattaBio's notebook does. The two
   are not equivalent. An earlier revision of this file called this "tested, ruled out" on
   the strength of a six-complex trial; that was wrong -- 1B70, which has an identical
   query *and* an identical denominator, resolves only under tensor symmetrisation.

`data/akiyama_frame` applies all three, and that **reproduces the published column: 28 of
30 exact, mean 0.0688 against the published 0.0694** (this split's own frame: 15 of 30,
mean 0.0535). See `src/gremlin_ppi_bench/akiyama.py`; score with `scripts/score_akiyama.py`
and compare with `scripts/three_way_table.py`.

The residuals are rank-ordering noise at the P@C cutoff, not a remaining difference in
method, and the clearest evidence is that **running in float32 does not improve the count**.

| | exact | mean | residuals |
|---|---|---|---|
| bfloat16 weights | 28/30 | 0.0688 | 1RM6 B-C, 3MML A-B |
| float32 weights | 28/30 | 0.0689 | 1RM6 B-C, 2Y69 A-C |
| published | -- | 0.0694 | -- |

Switching dtype moves **exactly two scores, one in each direction**: 3MML A-B goes 2 -> 3
hits (correct) and 2Y69 A-C goes 9 -> 8 (incorrect). Net zero. float32 is the authors'
configuration and is therefore the more faithful default, but it is not more accurate here
-- it reshuffles which narrow-margin complex lands wrong.

Ranking each interface block by predicted score and measuring the relative gap between
rank C and rank C+1 shows why. Every disagreement, under either dtype, falls among the 12
narrowest-margin complexes of 30:

| fragility rank | relative gap | wrong under |
|---|---|---|
| 5. 1RM6 B-C | 3.97e-05 | both |
| 6. 3MML A-B | 4.21e-05 | bfloat16 |
| 12. 2Y69 A-C | 1.82e-04 | float32 |

Ranks 13-30, everything with a gap above ~3e-4, are exact under both. A difference in
method would scatter errors across the range rather than confine them to the tail.
Jacobian batch size (160 rows per forward pass against the notebook's 20) was also tested
and moves nothing at all; tokenization is byte-identical. What remains is GPU kernel and
library-version numerics, which are not portable between stacks. Use `--dtype` and
`--budget` to vary either.

Note their published `utils.get_distance_matrix` cannot have produced the maps: line 95
reads `... == chain_id) and th`, which raises `NameError` at runtime. The ground truth
comes from `target_data.pkl`, which is not in their repo, so the published contact maps
cannot be reproduced from public code alone.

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
