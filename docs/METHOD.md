# Method

How interface contact precision (P@C) is computed, end to end.

This is the **Akiyama frame** (`data/akiyama_frame`), the configuration that reproduces
the published gLM2 column. The repo's default split differs in three ways, all noted
below; see the README's caveats for why both ship.

Implemented in [`akiyama.py`](../src/gremlin_ppi_bench/akiyama.py),
[`apc.py`](../src/gremlin_ppi_bench/apc.py) and
[`predictors/glm2.py`](../src/gremlin_ppi_bench/predictors/glm2.py).

## Inputs

Per complex, from the authors' `target_data.pkl`:

| | | |
|---|---|---|
| `query_seq` | concatenated query, gap-free, uppercase | length `Lq` |
| `chain_break` | index into `query_seq` splitting chain A from B | |
| `contacts` | `Lc × Lc` boolean, crystal frame | length `Lc` |
| `cif_mask` | boolean over the crystal frame | `Σ = n` |
| `msa_mask` | boolean over the query frame | `Σ = n` |

**Invariant:** `cif_mask.sum() == msa_mask.sum() == n`. The two masks are the two halves
of one global alignment between `query_seq` and the concatenated crystal sequences; they
select the residues present in *both* frames.

```
seq_A = query_seq[:chain_break]
seq_B = query_seq[chain_break:]
```

## Stage 1 — categorical Jacobian (20·Lq forward passes)

```
x     <- tokenize("<+>" + seq_A + "<+>" + seq_B)
P     <- positions in x holding amino-acid tokens          |P| = Lq

fx[j,b] <- logits(x)[P[j], b]                      for b in the 20 AAs

for i in 0 .. Lq-1:
    for a in 0 .. 19:
        x'         <- x with x[P[i]] := token(a)
        J[i,a,j,b] <- logits(x')[P[j], b] - fx[j,b]        for all j,b

# J is (Lq, 20, Lq, 20)
```

This is the exact ("slow") Jacobian. The cheaper `fast=True` variant perturbs only the
mask token and is a different estimator; it is not what the published numbers used.

## Stage 2 — reduce to a contact map

```
# (a) symmetrise the 4-D TENSOR, before centering
J[i,a,j,b] <- ( J[i,a,j,b] + J[j,b,i,a] ) / 2

# (b) centre over all four axes, sequentially
for axis in 0,1,2,3:
    J <- J - mean(J, over=axis, keepdims)

# (c) Frobenius norm over the two alphabet axes
raw[i,j] <- sqrt( sum_a sum_b J[i,a,j,b]^2 )

# NO matrix-level symmetrisation here: step (a) already made raw
# symmetric. Doing both is not the same operation as either.

# (d) average product correction
diag(raw)  <- 0
ap[i,j]    <- rowsum(raw)[i] * colsum(raw)[j] / total(raw)
pred       <- raw - ap
diag(pred) <- 0

# pred is (Lq, Lq), in the QUERY frame
```

## Stage 3 — ground truth

```
d[i,j]        <- || CB(i) - CB(j) ||       (CA for glycine / absent CB)
contacts[i,j] <- d[i,j] <= 8.0 A
```

Built over the **full crystal frame, unresolved residues included**. Those carry
placeholder coordinates and are spuriously in contact, so the raw map must never be read
without masking: 1W85 raw `C = 445` masks down to 121; 2VPZ raw 1047 masks to 119.

## Stage 4 — project both sides into the common frame

```
pred  <- pred    [msa_mask][:, msa_mask]           # (n, n)
truth <- contacts[cif_mask][:, cif_mask]           # (n, n)

cb    <- count of True in msa_mask[:chain_break]   # break, remapped
```

**Delete unpaired positions from both sides. Do not pad.** Padding `truth` up to `Lq`
instead keeps query-only positions in the ranking pool carrying real predicted scores
against a truth of 0 by construction. Those can only ever displace a hit, giving a weakly
downward-biased estimate of the same quantity.

## Stage 5 — interface precision

```
T <- truth[cb:, :cb]        # the B x A block, flattened
S <- pred [cb:, :cb]        # same block of the prediction

C    <- sum(T)                          # number of true contacts
if C == 0: return undefined             # e.g. 1IXR A-C
top  <- indices of the C largest values of S
hits <- sum(T[top])

P@C  <- hits / C
```

The **full block**. Two different chains share no backbone diagonal, so there is no
`|i-j|` separation filter and no upper-triangle restriction. Those apply only to the
intra-chain P@L control, where `minsep = 24`.

Both matrices are symmetric, so scoring the `B × A` block (as the authors do) and the
`A × B` block give the same set of pairs and the same score.

## Three things that are easy to get wrong

1. **The query is the MSA query** — `readlines()[1]` of the alignment — not SEQRES and not
   the resolved chain. For 2ONK those are 501, 524 and 492 residues. It is the model
   input, so it is upstream of everything; nothing downstream recovers from getting it
   wrong. *(The default split uses the resolved chain.)*
2. **Symmetrise the tensor, not the matrix.** Doing it after reduction is a different
   operation. 1B70 resolves only under the tensor form. *(The default split symmetrises
   the matrix, following TattaBio's notebook.)*
3. **Intersect, don't pad** — stage 4. *(The default split has no unresolved positions to
   reconcile, having dropped them before measuring distances.)*

## Numerics

The pseudocode is exact; the arithmetic is not.

- **Load weights in float32** with fp16 autocast, as the authors' notebook does. This is
  the faithful setting, but note it is not the *more accurate* one: against the published
  column both float32 and bfloat16 score 28/30, and switching between them moves exactly
  two complexes, one in each direction. Use `--dtype`.
- **Ties at rank C are resolved arbitrarily.** This matters only when the relative score
  gap between rank `C` and rank `C+1` is around 1e-4 or less. Ten of the thirty complexes
  sit in that band, and every disagreement with the published column falls inside it.
- Jacobian **batch size** changes GPU reduction order but was tested and does not move any
  score on this set. Use `--budget` to vary it.
