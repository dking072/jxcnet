# Manuscript

The manuscript (`main.tex`, `main.pdf`, the reference list and the figure files) is not under the licence of the
code ([`LICENSE`](../../LICENSE)); its copyright stays with the authors.

- `main.tex` → `main.pdf`: the manuscript (revtex4-2, two columns).
- `figures/`: the nine figures (Figs. 1–4 of the main text: `fig1_method.pdf`, `fig2_accuracy.pdf`, `fig3_water.pdf`,
  `fig4_molecular.pdf`; Methods Figs. 5–9: `fig8_grids.pdf`, `fig_mlip_cost.pdf`, `fig_label_controls.pdf`,
  `fig6_basis.pdf`, `fig7_esipt.pdf`).
- `bibliography.tex`: the reference list; `tools/bib.py` writes `refs_main.tex` from it in order of first citation.

## Build

    make            # reference list and main.pdf (tectonic)
    make figures    # the figures of scripts/plot_paper_figures.py, from committed data

The figures read the `expected/` files of `test-suite/` and the extracts in `figures/data/`;
`figures/data/numbers.json` holds every number the figures show.
[`docs/reproducing.md`](../../docs/reproducing.md) maps every figure and table to its test.
