"""Command line: score a model, compare to the published numbers, rebuild the truth."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from . import dataset, metrics
from .dataset import Complex

__all__ = ["main"]


def _load_predictor(args):
    if args.model == "glm2":
        from .predictors.glm2 import GLM2Predictor
        # The two frames differ in the Jacobian reduction, so the frame picks it:
        # "akiyama" symmetrises the 4-D tensor, "default" the reduced matrix.
        frame = getattr(args, "frame", "akiyama")
        return GLM2Predictor(args.checkpoint, revision=args.revision,
                             device=args.device,
                             reduction="tensor" if frame == "akiyama" else "matrix",
                             dtype=getattr(args, "dtype", "float32"))
    if args.model == "gremlin":
        from .predictors.gremlin import GremlinPredictor
        return GremlinPredictor(device=args.device)
    raise SystemExit(f"unknown --model {args.model!r}; add an adapter under "
                     f"gremlin_ppi_bench/predictors/ and register it here")


def _score_one(cx: Complex, pred_full: np.ndarray, masks) -> tuple[dict, list[dict]]:
    """One complex -> the interface record and the two per-chain records."""
    z = dataset.load_truth(cx.stem)
    va, vb = masks["valid_a"], masks["valid_b"]
    inter = pred_full[:cx.len_a, cx.len_a:]
    rec = metrics.score_interface(cx.stem, inter, z["inter"], va, vb).as_dict()

    chains = []
    for which, chain, sl, valid in (("A", cx.chain_a, slice(0, cx.len_a), va),
                                    ("B", cx.chain_b,
                                     slice(cx.len_a, cx.len_a + cx.len_b), vb)):
        for minsep in metrics.MINSEPS:
            chains.append(metrics.score_chain(
                cx.stem, chain, which, pred_full[sl, sl], z["contact"][sl, sl],
                valid, minsep=minsep).as_dict())
    return rec, chains


def _cmd_score_akiyama(args) -> int:
    """Score in the authors' frame -- the one comparable to the published table."""
    import pandas as pd

    from .akiyama import load_targets, score_interface

    predictor = _load_predictor(args)
    targets = load_targets()
    if args.only:
        want = set(args.only.split(","))
        targets = {k: v for k, v in targets.items() if k in want}
    keys = sorted(targets, key=lambda k: len(targets[k].query_seq))
    print(f"{predictor.name}: {len(keys)} complexes (akiyama frame)", file=sys.stderr)

    rows = []
    for i, key in enumerate(keys, 1):
        t = targets[key]
        pdb_a, ch_a, _, ch_b = key.split("_")
        cx = Complex(stem=key, pdb=pdb_a, chain_a=ch_a, chain_b=ch_b,
                     seq_a=t.seq_a, seq_b=t.seq_b, n_contacts=0, ref_key=key)
        full = predictor.predict_full(cx)
        if args.invert:
            full = -full
        p, c, hits = score_interface(full, t)
        rows.append({"stem": key, "pdb": pdb_a, "method": predictor.name,
                     "C": c, "hits": hits, "p_at_c": p,
                     "len_a": len(t.seq_a), "len_b": len(t.seq_b)})
        print(f"  [{i}/{len(keys)}] {key:<22} C={c:>4} P@C={p:.4f}",
              file=sys.stderr, flush=True)
        if args.save_maps:
            Path(args.save_maps).mkdir(parents=True, exist_ok=True)
            np.save(Path(args.save_maps) / f"{key}.npy", full)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, sep="\t", index=False)
    finite = [r["p_at_c"] for r in rows if np.isfinite(r["p_at_c"])]
    print(f"\nmean P@C = {np.mean(finite):.4f} over {len(finite)} complexes",
          file=sys.stderr)
    print(f"-> {out}", file=sys.stderr)
    return 0


def cmd_score(args) -> int:
    if getattr(args, "frame", "akiyama") == "akiyama":
        return _cmd_score_akiyama(args)
    import pandas as pd
    predictor = _load_predictor(args)
    masks = dataset.load_masks()
    cx_all = dataset.benchmark(scorable_only=not args.include_unscorable,
                               msa_dir=args.msa_dir)
    if args.only:
        want = set(args.only.split(","))
        cx_all = tuple(c for c in cx_all if c.stem in want)
    print(f"{predictor.name}: {len(cx_all)} complexes", file=sys.stderr)

    inter_rows, chain_rows = [], []
    for i, cx in enumerate(cx_all, 1):
        full = predictor.predict_full(cx)
        if args.invert:
            full = -full
        rec, chains = _score_one(cx, full, masks[cx.stem])
        rec["method"] = predictor.name
        for c in chains:
            c["method"] = predictor.name
        inter_rows.append(rec); chain_rows.extend(chains)
        print(f"  [{i}/{len(cx_all)}] {cx.stem:<10} C={rec['C']:>4} "
              f"P@C={rec['p_at_c']:.4f}", file=sys.stderr, flush=True)
        if args.save_maps:
            Path(args.save_maps).mkdir(parents=True, exist_ok=True)
            np.savez_compressed(Path(args.save_maps) / f"{cx.stem}.npz",
                                apc=full, len_a=cx.len_a, len_b=cx.len_b)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(inter_rows).to_csv(out, sep="\t", index=False)
    chain_out = out.with_name(out.stem + "_per_chain.tsv")
    pd.DataFrame(chain_rows).to_csv(chain_out, sep="\t", index=False)

    finite = [r["p_at_c"] for r in inter_rows if np.isfinite(r["p_at_c"])]
    print(f"\nmean P@C = {np.mean(finite):.4f} over {len(finite)} complexes",
          file=sys.stderr)
    print(f"-> {out}\n-> {chain_out}", file=sys.stderr)
    return 0


def cmd_compare(args) -> int:
    import pandas as pd
    mine = pd.read_csv(args.results, sep="\t")
    if "p_at_c" not in mine.columns:
        raise SystemExit(f"{args.results}: no 'p_at_c' column; expected the output of "
                         f"`gpb score`")
    cx = {c.stem: c for c in dataset.load_complexes()}
    pub = dataset.load_reference_scores()

    # a results file may hold one method (from `gpb score`) or several
    # (results/reproduced.tsv); treat both as long format
    if "method" not in mine.columns:
        mine = mine.assign(method="(this run)")
    wide = mine.pivot_table(index="stem", columns="method", values="p_at_c")
    wide = wide.join(pd.DataFrame(
        {c: {s: pub.loc[cx[s].ref_key, c] for s in wide.index} for c in pub.columns}))
    print(wide.round(4).to_string())
    print()
    print(f"{'method':<30}{'mean P@C':>10}{'n':>5}")
    for c in wide.columns:
        v = wide[c].dropna()
        tag = "  (published)" if c in pub.columns else ""
        print(f"{c:<30}{v.mean():>10.4f}{len(v):>5}{tag}")
    return 0


def cmd_build_truth(args) -> int:
    from . import truth
    out = Path(args.out); (out / "contacts").mkdir(parents=True, exist_ok=True)
    masks, diffs = {}, []
    for cx in dataset.load_complexes():
        t = truth.build_truth(cx.pdb, cx.chain_a, cx.chain_b, cx.seq_a, cx.seq_b,
                              cache=args.pdb_cache)
        np.savez_compressed(
            out / "contacts" / f"{cx.stem}.npz",
            contact=t["contact"], inter=t["inter"], len_a=t["len_a"],
            len_b=t["len_b"], mapped_a=t["mapped_a"], mapped_b=t["mapped_b"])
        masks[cx.stem] = {"valid_a": t["valid_a"].astype(int).tolist(),
                          "valid_b": t["valid_b"].astype(int).tolist()}
        n = int(t["inter"].sum())
        if n != cx.n_contacts:
            diffs.append((cx.stem, cx.n_contacts, n))
        print(f"{cx.stem:<10} C={n:>4}"
              + ("" if n == cx.n_contacts else f"  (recorded {cx.n_contacts})"))
    (out / "query_masks.json").write_text(json.dumps(masks))
    print(f"\n-> {out}")
    if diffs:
        print(f"WARNING: {len(diffs)} contact counts differ from complexes.json: {diffs}")
        return 1
    print("all contact counts match complexes.json")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="gpb", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("score", help="score a model on the benchmark")
    s.add_argument("--model", required=True, help="glm2 | gremlin | your adapter")
    s.add_argument("--checkpoint", default="tattabio/gLM2_650M",
                   help="local dir or HuggingFace id (gLM2 only)")
    s.add_argument("--revision", default=None,
                   help="pin the checkpoint revision; trust_remote_code means an "
                        "unpinned hub id runs whatever modeling code is current")
    s.add_argument("--msa-dir", type=Path, default=None,
                   help="directory of <STEM>.paired.faa, for MSA-based models")
    s.add_argument("--frame", default="akiyama", choices=["akiyama", "default"],
                   help="akiyama (default): the authors' frame, comparable to the "
                        "published table. default: this repo's mmCIF build.")
    s.add_argument("--dtype", default="float32",
                   help="gLM2 weight dtype; float32 matches the published setup")
    s.add_argument("--out", required=True)
    s.add_argument("--device", default=None)
    s.add_argument("--only", default=None, help="comma-separated stems, for testing")
    s.add_argument("--save-maps", default=None, help="also write the predicted maps")
    s.add_argument("--invert", action="store_true",
                   help="negate the scores, if your model is lower-is-better")
    s.add_argument("--include-unscorable", action="store_true",
                   help="keep 1IXR_AC, whose P@C is undefined (C=0)")
    s.set_defaults(func=cmd_score)

    c = sub.add_parser("compare", help="compare a results TSV to the published table")
    c.add_argument("results")
    c.set_defaults(func=cmd_compare)

    b = sub.add_parser("build-truth", help="rebuild contacts/ and masks from mmCIF")
    b.add_argument("--out", default="data", type=Path)
    b.add_argument("--pdb-cache", default=None, type=Path)
    b.set_defaults(func=cmd_build_truth)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
