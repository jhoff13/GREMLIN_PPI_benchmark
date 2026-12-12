"""Build a portable, offline contact-map explorer from the benchmark artifacts."""
import argparse
import base64
import csv
import json
import sys
from pathlib import Path

import numpy as np

SITE = Path(__file__).resolve().parent
ROOT = SITE.parent
sys.path.insert(0, str(ROOT / "src"))
from gremlin_ppi_bench.metrics import score_chain
from gremlin_ppi_bench import dataset
from gremlin_ppi_bench.akiyama import load_targets


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def encoded(array):
    return base64.b64encode(array.tobytes()).decode("ascii")


def build(args):
    results = ROOT / "results"
    references = {r.pop("ref_key"): r for r in rows(ROOT / "data/reference_scores.tsv")}
    genes = {(r["pdb"], r["chain"]): r for r in rows(SITE / "data/chain_genes.tsv")}
    targets = {"Default": {}, "Akiyama": {}}

    map_scores = {}

    def add(frame, key, ref, seqs, chains, mask, truth):
        available = references.get(ref, {})
        scores = {m + " · published": float(v) for m, v in available.items() if v}
        split = len(seqs[0])
        cut = int(mask[:split].sum())
        block = truth[:cut, cut:]
        # The Akiyama 3A0R assembly labels the second copy of author chain B as B-2.
        annotations = [genes[(key.split("_")[0], c.split("-")[0])] for c in chains]
        target = dict(chains=chains, genes=annotations, seq="".join(seqs), split=split, cut=cut,
                      index=np.flatnonzero(mask).tolist(), C=int(block.sum()),
                      truth=encoded(np.packbits(truth)), scores=scores, chain_scores={}, maps={})
        targets[frame][key] = target
        for protocol, method, directory in args.maps:
            if protocol.lower() != frame.lower():
                continue
            path = Path(directory) / (key + (".npz" if frame == "Default" else ".npy"))
            if not path.exists():
                continue
            if frame == "Default":
                with np.load(path) as data:
                    full = data["apc"]
            else:
                full = np.load(path)
            if full.shape != (mask.size, mask.size) or not np.isfinite(full).all():
                raise ValueError(f"Invalid map shape or non-finite values in {path}")
            pred = full[mask][:, mask]
            if frame == "Default":
                chain_scores = []
                for which, raw, mapped in (("A", slice(0, split), slice(0, cut)),
                                           ("B", slice(split, None), slice(cut, None))):
                    valid = mask[raw]
                    truth_chain = np.zeros((valid.size, valid.size), dtype=bool)
                    truth_chain[np.ix_(valid, valid)] = truth[mapped, mapped]
                    score = score_chain(key, chains[len(chain_scores)], which, full[raw, raw],
                                        truth_chain, valid, minsep=24).p_at_l
                    chain_scores.append(float(score) if np.isfinite(score) else None)
                target["chain_scores"][method] = chain_scores
                top = np.argsort(-pred[:cut, cut:].ravel(), kind="stable")[:target["C"]]
            else:
                order = np.argsort(-pred[cut:, :cut].ravel())[:target["C"]]
                top = (order % cut) * block.shape[1] + order // cut
            hits = int(block.ravel()[top].sum())
            display_scores = pred.astype("<f4")
            map_scores[frame, key, method] = display_scores.ravel()
            target["maps"][method] = dict(values=encoded(display_scores),
                                          top=top.tolist(), hits=hits, source=path.name)
            if target["C"]:
                scores[method] = hits / target["C"]

    for cx in dataset.load_complexes():
        masks = dataset.load_masks()[cx.stem]
        mask = np.r_[masks["valid_a"], masks["valid_b"]].astype(bool)
        truth = dataset.load_truth(cx.stem)["contact"][mask][:, mask]
        add("Default", cx.stem, cx.ref_key, [cx.seq_a, cx.seq_b],
            [cx.chain_a, cx.chain_b], mask, truth)
    for t in load_targets().values():
        ref = "3A0R_A_3A0R_B" if t.key == "3A0R_A_3A0R_D" else t.key
        add("Akiyama", t.key, ref, [t.seq_a, t.seq_b], t.chains, t.msa_mask, t.masked_truth())
    for r in rows(results / "reproduced.tsv"):
        if r["method"] != "gLM2 published":
            targets["Default"][r["stem"]]["scores"].setdefault(r["method"], float(r["p_at_c"]))
    for r in rows(results / "akiyama_650M_tensor.tsv"):
        targets["Akiyama"][r["key"]]["scores"].setdefault("gLM2_650M", float(r["p_at_c"]))
    for r in rows(SITE / "data/explorer_per_chain.tsv"):
        t = targets["Default"][r["stem"]]
        if r["method"] not in t["maps"]:
            pair = t["chain_scores"].setdefault(r["method"], [None, None])
            pair[0 if r["which"] == "A" else 1] = float(r["p_at_l"])
    pooled = np.concatenate(list(map_scores.values())) if map_scores else np.empty(0)
    low = max(0.0, float(np.percentile(pooled, 5))) if pooled.size else 0.0
    above_low = pooled[pooled > low]
    high = float(np.percentile(above_low, 99.5)) if above_low.size else low
    return dict(targets=targets, scale=dict(low=low, high=high))


def main(default_output=SITE / "dist/ppi_contact_analysis.html"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps", nargs=3, action="append", default=[],
                        metavar=("PROTOCOL", "METHOD", "DIRECTORY"))
    parser.add_argument("--out", type=Path, default=default_output)
    args = parser.parse_args()
    bundled = SITE / "data/explorer"
    args.maps = [("Default", name, bundled / name)
                 for name in ("gLM2_150M", "gLM2_150M_no_prune")] + args.maps
    for protocol, method, directory in args.maps:
        suffix = "*.npz" if protocol.lower() == "default" else "*.npy"
        if protocol.lower() not in ("default", "akiyama") or not any(Path(directory).glob(suffix)):
            parser.error(f"Check protocol and map directory: {protocol} {directory}")
    template = SITE / "ppi_contact_analysis_template.html"
    payload = json.dumps(build(args), separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(template.read_text().replace('"__BENCHMARK_DATA__"', payload))
    print(args.out.resolve())


if __name__ == "__main__":
    main()
