# Changelog

## 0.1.2 (2026-12)

### Added

- `examples/`: worked examples of fitting the TDC constraints, on the
  quick-start replication (three groups, N = 250, 20% DIF, replication 1).
  - `fit_mirt.R` fits `mirt::multipleGroup()` with the TDC syntax.
  - `fit_rstan.R` fits the model in Stan (rstan) from the constraint matrices,
    with the manuscript's priors and sampler settings.
  - `tdc_partial_invariance.stan`, the Stan model (the same model as in the
    difnet R package).
  - The simulated responses, generating item parameters and true group means
    for that replication, and its TDC output.
- README section "Worked examples in mirt and Stan".

## 0.1.1 (2026-12)

### Fixed

- **Identification Errors** The syntax now fixes Group 1 at mean 0 and
  variance 1 and frees the other groups' means:
  `FREE [2, ..., S] = (GROUP, MEAN_1)`. If a group's mean cannot be identified
  from the intercept constraints, TDC issues a warning and adds a `# WARNING`
  line to the syntax file. The factor line is now `F = 1-J` for J items (v0.1.0
  always wrote `F = 1-10`).
- **Reading a single classification file with `TDC()`.** v0.1.0 read the file
  with the first column as row names, which silently dropped the
  `DIF_a_Group1Group2` probabilities from files without an item-label column.
  `TDC()` now uses a first column as item labels only if its name does not
  start with `DIF_`. The manuscript runs (`TDC_simulation_study()`) were not
  affected.

### Added

- `check_classification_data()` checks a DIF-probability table before `TDC()`
  runs on it (column names, both DIF types, groups numbered 1 to S, every pair
  exactly once, values between 0 and 1) and stops with a message listing every
  problem. v0.1.0 ran on such files without an error: a missing pair was
  treated as unknown, a group missing from `DIF_b` got free intercepts on every
  item, and missing values only printed a warning.
- `run_tdc.py --input` runs TDC on your own DIF-probability file, with
  `--thresholds` or `--threshold-a`/`--threshold-b`, `--output-dir`, `--name`,
  `--plots` and `--quiet`.
- `run_tdc.py --groups/--sizes/--percentages/--reps` reproduce part of the
  manuscript's simulations.
- `requirements.txt`, `CHANGELOG.md`, `CITATION.cff` and `LICENSE`.
- A detailed README: input format with examples, outputs, fitting the model in
  R, reproducing the manuscript, and citation.

### Changed

- `TDC.py` is organised into labelled sections (loading data, the TDC method,
  constraint writing, comparison methods, plots, running TDC), with a docstring
  for every function.
- License: GPL-3.0-or-later (v0.1.0 was released on Zenodo under CC BY 4.0).

### Removed

- `DIF_Detection()` and the TensorFlow and scikit-multilearn dependencies. It
  needed trained InterDIFNet models, which are not part of this repository, and
  is not used by the TDC analyses.
- The automatic package check and installation prompt when importing `TDC.py`;
  install the requirements with `pip install -r requirements.txt`.
- `test_transitive_closure_visualization()` and a commented-out earlier version
  of `generate_mirt_constraints()`.

## 0.1.0 (2026-09)

- Initial release: TDC simulation reproduction for the ten- and three-group
  designs.
