# Peak analysis: notes (2026-12-16)

Code (not pushed to GitHub): modules/peak_analysis.py, scripts/run_peak_analysis.py, visualization/plot.py.
Run: `python -m scripts.run_peak_analysis --limit 50 --plot 12`

## Findings (jarvis-tools STEMConv simulator; assumed, not confirmed, to match the dataset)
- Images do not depend on atom height z at all (max pixel difference 0 after changing z).
- Same-element atoms stacked in one column look like a single atom (MoS2 S+S has the brightness of one S).
- Image rows correspond to Cartesian x, columns to y.
- The projected 2D cell can be smaller than the 3D cell in the answer (e.g. phosphorene-like).

## Test status
14 synthetic images (7 structures, clean and noisy): all expected columns found, no false ones. Blur or contrast (gamma) changes can lose faint S next to W or add false columns. Not yet run on the real dataset.

## Proposed model
Periodic GNN on the columns of one cell; per column predict atom count, elements, z (in Angstrom, up/down flip invariant); then flow matching for z. Baseline first: nearest-neighbour retrieval. Split by material id.
