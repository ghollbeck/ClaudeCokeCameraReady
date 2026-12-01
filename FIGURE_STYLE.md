# Manuscript figure style

The 14 statistical plots share `scripts/plot_style.py` and currently occupy
13 vector figures, with prior-use history and ethical framing paired in one
row. Each PDF has a
5.5-inch canvas, matching the NeurIPS text width, and is included at
`\linewidth`. This keeps text and stroke sizes constant across the paper.

- Times, rendered by LaTeX to match the manuscript; 8 pt for tick labels,
  axis labels, panel titles, annotations, and legends. Titles use bold weight.
- A 0.6 pt border on all four sides of each plot; 1.0 pt data lines, light
  0.4 pt grids, 3 pt markers. Uncertainty and secondary metrics use thinner lines.
- Model colors: GPT-4.1-mini blue `#0072B2`, Gemini-3-Flash amber `#E69F00`,
  Haiku green `#009E73`, GPT-5.2/GPT-5.4 sky blue `#56B4E9`,
  Gemini-3.1-Pro vermilion `#D55E00`, Sonnet purple `#CC79A7`.
  Version differences remain explicit in labels. A shared family color does
  not imply that different model versions are the same configuration.
- Outcomes: completed green, refused amber, capability failure slate gray.
  Other variables (roles, configurations, solvency) use their own legends.
  Markers, line patterns, hollow symbols, or hatching supplement color.
- Neutral category labels; no yellow or pink tool names on white backgrounds.
- Provider logos (Claude, OpenAI, Google; 6.5 pt, vector) mark model names in
  the outcome-breakdown y labels and the moral-payoff legend. The source SVGs
  are in `figures/logos/`; `scripts/prepare_logos.py` freezes them as paths in
  `figures/data/logo_paths.json`, which is all the plotting script reads.
- Vector PDF for LaTeX. The plotting script also writes 300 dpi PNG previews
  and audit files under `output/`, which is not tracked.

The failure gallery and six-panel overview align their visible labels and
plots to the text edges, with only a 0.35 pt allowance to retain the full border stroke. Their canvas
width, 8 pt text, and stroke sizes stay fixed. The overview's panel gaps are
fitted around the actual label bounds instead of reserving large empty gaps.
The solvency legend is below the moral-payoff figure. The pressure-framing
sweep uses lines only; the refusal and vision figures are centered by their
visible content, including category labels.

`scripts/context_pair.py` preserves the original prior-use three-line encoding
beside the selected ethical-framing reduction plot in one row; both panels retain 8 pt text. The experiment
pipeline uses native 8 pt labels and padded stage cards, and all four storefront
screenshots have a common 4.8 cm display height with their aspect ratios intact.

The conceptual diagrams and storefront screenshots remain separate figure
types. In the screenshots, the product emojis and the product description are
covered by opaque boxes (see the paper's redaction policy).

## Rebuild without the experiment archive

```sh
python3 scripts/restyle_figures.py
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
python3 scripts/check_paper_layout.py
```

The plotting script needs NumPy, pandas, Matplotlib, a local LaTeX installation,
and its standard Times fonts. The layout check additionally needs PyMuPDF.
There are no model calls, new experiments, or paid services.

`figures/data/plot_inputs.json` freezes the plotted values, selected example
run IDs, and hashes of 104 source files. Re-extract it from the data archive
([`ClaudeCokeCameraReady_Data`](https://github.com/ghollbeck/ClaudeCokeCameraReady_Data),
checked out next to this repository) only when intentionally reviewing the
figure data:

```sh
python3 scripts/prepare_plot_data.py --data-root ../ClaudeCokeCameraReady_Data
```

The extraction preserves existing statistical definitions: run-level SD for
the Phase 1 overview, Wilson intervals for the checkout/refusal figures, and
one SE of the completion difference for the vision ablation. Historical TikZ
values retain their original rounding. No uncertainty is invented for the
historical monitoring means.

`main.tex` flushes main-body floats and rejects a build above 10 pages before
acknowledgments, references, or appendices. The layout check independently
confirms this boundary, all figure references, full-width plot placement, and
the shared font size in the compiled PDF. Verify any stricter venue limit
before submission.
