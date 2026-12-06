"""Score a gLM2 checkpoint in the Akiyama et al. frame. See `akiyama.py`."""
from __future__ import annotations

import argparse
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from gremlin_ppi_bench.akiyama import load_targets, score_interface  # noqa: E402
from gremlin_ppi_bench.dataset import Complex                        # noqa: E402
from gremlin_ppi_bench.predictors.glm2 import GLM2Predictor          # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="tattabio/gLM2_650M")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--reduction", default="tensor", choices=["tensor", "matrix"])
    ap.add_argument("--targets", nargs="*", default=None, help="keys; default all 30")
    ap.add_argument("--out", required=True)
    ap.add_argument("--maps", default=None, help="optional dir for full query-frame maps")
    # The authors tile to exactly 20 rows per forward pass (one position at a
    # time). Batching more positions changes GPU reduction order and perturbs
    # logits by ~1e-5 relative, which can reorder near-ties at the P@C cutoff.
    ap.add_argument("--budget", type=int, default=30_000)
    # Their notebook loads default (float32) weights and runs fp16 autocast;
    # this repo defaults to bfloat16 weights, an 8-bit mantissa against 23.
    ap.add_argument("--dtype", default="bfloat16")
    a = ap.parse_args()

    targets = load_targets()
    keys = a.targets or sorted(targets)
    missing = [k for k in keys if k not in targets]
    if missing:
        raise SystemExit(f"unknown targets: {missing}")
    # smallest first, so a truncated run still reports something
    keys.sort(key=lambda k: len(targets[k].query_seq))

    pred = GLM2Predictor(a.checkpoint, revision=a.revision, reduction=a.reduction,
                         budget=a.budget, dtype=a.dtype)
    maps = pathlib.Path(a.maps) if a.maps else None
    if maps:
        maps.mkdir(parents=True, exist_ok=True)

    # Preemptable queues requeue from scratch, so resume rather than truncate:
    # keep whatever rows already landed and skip those targets.
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        with out.open() as fh:
            done = {line.split("\t", 1)[0] for line in fh.read().splitlines()[1:] if line.strip()}
    with out.open("a" if done else "w") as fh:
        if not done:
            fh.write("key\tL\tC\thits\tp_at_c\tseconds\n")
        for key in keys:
            if key in done:
                print(f"{key:22s} (already done, skipping)", flush=True)
                continue
            t = targets[key]
            pdb_a, ch_a, pdb_b, ch_b = key.split("_")
            cx = Complex(stem=key, pdb=pdb_a, chain_a=ch_a, chain_b=ch_b,
                         seq_a=t.seq_a, seq_b=t.seq_b, n_contacts=0, ref_key=key)
            t0 = time.time()
            full = pred.predict_full(cx)
            dt = time.time() - t0
            if maps:
                np.save(maps / f"{key}.npy", full)
            p, c, hits = score_interface(full, t)
            fh.write(f"{key}\t{len(t.query_seq)}\t{c}\t{hits}\t{p:.10f}\t{dt:.1f}\n")
            fh.flush()
            print(f"{key:22s} L={len(t.query_seq):5d} C={c:5d} "
                  f"P@C={p:.4f} ({dt:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
