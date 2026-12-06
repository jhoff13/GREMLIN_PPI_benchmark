"""Extract the Akiyama et al. evaluation frame from the authors' `target_data.pkl`.

That pickle is 112 MB and is the authors' working artifact, not a distributable
dataset. This pulls out only what scoring needs, per target:

    query_seq   the MSA query (already gap-free and uppercase), the model input
    chain_break index into query_seq splitting chain A from chain B
    contacts    L x L bool, crystal frame, L = len(concatenated chain sequences)
    cif_mask    bool over the crystal frame
    msa_mask    bool over the query frame

The two masks are the two halves of one global alignment between `query_seq` and
the concatenated crystal sequences; `cif_mask.sum() == msa_mask.sum()` always.
The mask-construction code is not published, so this records the masks as given.
"""
from __future__ import annotations

import pathlib
import pickle
import sys

import numpy as np

SRC = ("/orcd/data/so3/001/yo/MSA_Pairformer_paper_data/"
       "Figure2_heterooligomer_contact_prediction/target_data.pkl")


def main(src: str = SRC, out: str = "data/akiyama_frame") -> None:
    outdir = pathlib.Path(out)
    outdir.mkdir(parents=True, exist_ok=True)
    with open(src, "rb") as fh:
        targets = pickle.load(fh)

    for key in sorted(targets):
        e = targets[key]
        cif_mask = np.asarray(e["cif_mask"], dtype=bool)
        msa_mask = np.asarray(e["msa_mask"], dtype=bool)
        contacts = np.asarray(e["contacts_a"]).astype(bool)
        query = e["query_seq"]
        cif_seq = "".join(e["chain_data_d"][c]["sequence"] for c in e["chains"])

        assert len(query) == len(msa_mask), key
        assert contacts.shape == (len(cif_mask), len(cif_mask)), key
        assert len(cif_seq) == len(cif_mask), key
        assert cif_mask.sum() == msa_mask.sum(), key

        np.savez_compressed(
            outdir / f"{key}.npz",
            query_seq=np.array(query),
            cif_seq=np.array(cif_seq),
            chain_break=np.array(e["chain_break"]),
            chains=np.array(list(e["chains"])),
            contacts=contacts,
            cif_mask=cif_mask,
            msa_mask=msa_mask,
        )
    print(f"wrote {len(targets)} targets to {outdir}")


if __name__ == "__main__":
    main(*sys.argv[1:])
