# Claude Coke: Prevent Automated Crime by Agents

LaTeX source and figures of the paper (NeurIPS 2026, position paper track).
The compiled paper is [`main.pdf`](main.pdf).

The redacted run records, analysis scripts and experiment code are in the
separate [ClaudeCokeCameraReady_Data repository](https://github.com/ghollbeck/ClaudeCokeCameraReady_Data).

## Build

```sh
latexmk -pdf main.tex
```

`main.tex` is the main document (pdfLaTeX). The source files, bibliography,
style file and `figures/` are at the repository root.

## Figures

The statistical plots are vector PDFs drawn by `scripts/restyle_figures.py`
from the frozen values in `figures/data/plot_inputs.json`.
[FIGURE_STYLE.md](FIGURE_STYLE.md) describes the conventions and how to
rebuild them.

## Redactions

Following the redaction policy in the paper's appendix, the product emojis and
the product description are pixelated in the storefront screenshots, and the
product emojis are pixelated in the overview figure. The unmasked versions are not part of this repository. The
data archive's `REDACTIONS.md` describes what is withheld from the code and
run records.

## Contact

Gabor Hollbeck, `ghollbeck@ethz.ch`.
