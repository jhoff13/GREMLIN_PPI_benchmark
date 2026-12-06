"""old mmCIF frame vs new Akiyama frame vs the published gLM2 column."""
from __future__ import annotations

import csv
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from gremlin_ppi_bench.akiyama import load_targets  # noqa: E402

ALIAS = {"3A0R_A_3A0R_D": "3A0R_A_3A0R_B"}


def main() -> None:
    pub = {}
    for r in csv.DictReader(open("data/reference_scores.tsv"), delimiter="\t"):
        if r["gLM2"].strip():
            pub[r["ref_key"]] = float(r["gLM2"])

    old = {}
    for r in csv.DictReader(open("results/reproduced.tsv"), delimiter="\t"):
        if r["method"] == "gLM2_650M":
            p, ch = r["stem"].rsplit("_", 1)
            old[f"{p}_{ch[0]}_{p}_{ch[1]}"] = (float(r["p_at_c"]), int(r["C"]))

    # The canonical run only -- not the *_batch20 / *_fp32 control runs.
    new = {}
    for r in csv.DictReader(open("results/akiyama_650M_tensor.tsv"), delimiter="\t"):
        new[r["key"]] = (float(r["p_at_c"]), int(r["C"]), int(r["hits"]))

    head = (f"{'target':22s} {'old P@C':>9s} {'old C':>6s} | "
            f"{'new P@C':>9s} {'new C':>6s} {'hits':>5s} | {'published':>9s}")
    print(head)
    print("-" * len(head))
    exact = scored = 0
    for k in sorted(load_targets()):
        o, n, y = old.get(k), new.get(k), pub.get(ALIAS.get(k, k))
        os_ = f"{o[0]:9.4f} {o[1]:6d}" if o else f"{'-':>9s} {'-':>6s}"
        mark = ""
        if n:
            ns = f"{n[0]:9.4f} {n[1]:6d} {n[2]:5d}"
            if y is not None:
                d = abs(n[0] - y)
                mark = "exact" if d < 1e-9 else f"off {round(d * n[1])}"
                exact += d < 1e-9
                scored += 1
        else:
            ns = f"{'pending':>9s} {'':>6s} {'':>5s}"
        ys = f"{y:9.4f}" if y is not None else f"{'-':>9s}"
        print(f"{k:22s} {os_} | {ns} | {ys}  {mark}")
    print(f"\nscored {scored}/30   exact vs published: {exact}/{scored}")
    if scored:
        import statistics as st
        ks = [k for k in new if pub.get(ALIAS.get(k, k)) is not None]
        print(f"mean new = {st.mean(new[k][0] for k in ks):.4f}   "
              f"mean published (same targets) = "
              f"{st.mean(pub[ALIAS.get(k, k)] for k in ks):.4f}")


if __name__ == "__main__":
    main()
