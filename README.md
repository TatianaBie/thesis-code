# Final thesis analysis

This directory is a self-contained archive of the simulations, summary data,
and figures used in the thesis. All paths are resolved relative to this
directory; no code or data from neighboring project directories are required.

## Contents

- `config.py`: frozen simulation specification and plotting style.
- `methods.py`: scale-invariant, universal-inference, and safe t-test formulas.
- `run_simulations.py`: distributional robustness, power, and stopping-time simulations.
- `run_clustering_illustration.py`: small thesis illustration of dependence misspecification.
- `run_confidence_sequences.py`: Wang--Ramdas and universal-inference confidence sequences.
- `run_safestats_confidence_sequences.R`: native `safestats` confidence sequences.
- `make_figures.py`: main-text and appendix simulation figures.
- `make_conceptual_figures.py`: standalone conceptual figures.
- `generate_all_figures.py`: regenerates every PDF from the saved summary tables.
- `validate_outputs.py`: checks the frozen design, result rows, and PDF archive.
- `run_full_analysis.py`: reruns the simulations and then regenerates all figures.
- `results/`: compact final summary tables.
- `figures/main/`: figures selected for the main text.
- `figures/appendix/`: tuning-parameter sensitivity figures.
- `figures/conceptual/`: figures used in the theoretical chapters.

Only PDF figures are produced.

## Final specification

- 10,000 repetitions and significance level 0.05.
- Monitoring horizons 20, 50, and 100.
- Main standardized effects: 0, 0.1, 0.2, 0.3, 0.5, 0.7, and 1.
- Main comparison: peeking t-test; Wang--Ramdas with `c=2`; universal
  inference with burn-in 10; Grünwald safe t-test with `delta=0.5`.
- Appendix sensitivities: `c` in 0.25, 0.5, 1, 2, 5, 10; `delta` in 0.05,
  0.1, 0.2, 0.5, 1; universal inference with burn-in 2 and 10 and the
  empirical NIG specification.
- Figure typography: 11 pt axis labels, 10 pt tick labels, and 8 pt legends.

## Regenerate the figures

Create a Python environment and install the requirements:

```bash
python -m pip install -r requirements.txt
```

Then regenerate every figure from the saved compact result tables:

```bash
python generate_all_figures.py
```

This is the recommended command when editing figure appearance, titles, or
labels. It does not rerun the 10,000-repetition simulations.

## Rerun the complete analysis

Install the R package used for the safe t-test confidence sequences:

```r
install.packages("safestats")
```

Then run:

```bash
python run_full_analysis.py
```

The full command overwrites the compact result tables with a new run using the
fixed seed in `config.py`, validates the Python safe t-test expression against
the installed R package, computes the native `safestats` confidence sequences,
and regenerates all PDF figures.

The native confidence-sequence calculation in R is the slowest step. The
included result tables allow the figures to be reproduced without repeating it.
