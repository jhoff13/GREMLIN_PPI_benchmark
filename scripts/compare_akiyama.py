"""Join Akiyama-frame scores against the published gLM2 column."""
from __future__ import annotations

import argparse
import csv
import pathlib
import sys


#: The published table labels the 3A0R row A_B, but its denominator is 34 --
#: the A-D contact count (x34 gives integer hit counts for all five methods,
#: x29 gives none). The authors' own `target_data.pkl` keys it A_D. Same
#: complex, mislabelled chain in the table.
ALIAS = {"3A0R_A_3A0R_D": "3A0R_A_3A0R_B"}


def published() -> dict[str, float]:
    path = pathlib.Path(__file__).resolve().parents[1] / "data" / "reference_scores.tsv"
    out = {}
    for row in csv.DictReader(path.open(), delimiter="\t"):
        v = row["gLM2"].strip()
        if v:
            out[row["ref_key"]] = float(v)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scores", nargs="+")
    a = ap.parse_args()

    ref = published()
    rows = []
    for path in a.scores:
        for r in csv.DictReader(open(path), delimiter="\t"):
            key = ALIAS.get(r["key"], r["key"])
            if key not in ref:
                print(f"  (no published value for {key})", file=sys.stderr)
                continue
            got, want, c = float(r["p_at_c"]), ref[key], int(r["C"])
            rows.append((key, c, got, want, abs(got - want), int(r["hits"])))

    rows.sort(key=lambda x: -x[4])
    print(f"{'target':22s} {'C':>5s} {'hits':>5s} {'ours':>8s} {'published':>10s} {'|d|':>8s}")
    for key, c, got, want, d, hits in rows:
        flag = "" if d < 1e-9 else ("  <-- off by %d" % round(d * c) if round(d * c) else "  <--")
        print(f"{key:22s} {c:5d} {hits:5d} {got:8.4f} {want:10.4f} {d:8.4f}{flag}")
    n = len(rows)
    exact = sum(1 for r in rows if r[4] < 1e-9)
    one = sum(1 for r in rows if round(r[4] * r[1]) <= 1)
    print(f"\nn={n}  exact={exact}  within-one-contact={one}  "
          f"mean|d|={sum(r[4] for r in rows)/n:.4f}")
    print(f"mean ours={sum(r[2] for r in rows)/n:.4f}  "
          f"mean published={sum(r[3] for r in rows)/n:.4f}")


if __name__ == "__main__":
    main()
