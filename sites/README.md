# Results explorer

From this directory, run:

```bash
python build.py
python -m http.server 8765 --bind 127.0.0.1 --directory dist
```

Open [the local explorer](http://localhost:8765/) or open `dist/index.html`
directly in a browser. The standalone file includes both benchmark
protocols, per-target scores, structural contact maps, and two example predictions.
The explorer opens on the overview. Target 3G5O A–B has full maps for gLM2 150M and 150M no-prune.
These were generated with the default scorer using the local released and no-prune
checkpoint exports. Their interface scores match the bundled baseline table.

Check methods to show their maps beside ground truth. Hover or tap to inspect a pair. Double-click a map to zoom all
panels around the same residue pair. Each map shows the full complex with the chain boundary
marked on both axes. Residue labels are one-based query positions
within each chain. The overview averages over targets shared by the selected
methods. Published columns display reference values for the associated targets.

To embed more predictions, repeat `--maps PROTOCOL METHOD DIRECTORY` and rebuild.
For example:

```bash
python build.py --maps default my-run path/to/saved-maps
```

Use `default` with `gpb score --save-maps` exports or `akiyama` with
`scripts/score_akiyama.py --maps` exports. Map scores are calculated from the
matrix in the selected protocol; the method label identifies the run in the
overview. Use a distinct label when comparing runs. The artifact grows with
the number and size of the embedded prediction matrices.

The overview reports interface P@C and mean intra-chain P@L (minimum sequence
separation 24) over the shared target set. Each available chain contributes one
P@L observation. The default protocol includes per-chain results from local
gLM2 650M, 150M, and 150M no-prune scorer runs in
`data/explorer_per_chain.tsv`, with source filenames recorded. Imported
default-protocol maps use the benchmark chain scorer directly. The target
table can display P@C or the mean P@L of the available chains per target.
Click a score or its method heading to sort, and click again to reverse order.

Edit `template.html` to change the interface. The builder reads the shared
benchmark inputs from the repository’s `data/` and `results/` directories.
Explorer-specific annotations, chain scores, and example maps live in this
directory’s `data/` folder. Rebuild to refresh the served page.
