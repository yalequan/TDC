# Examples: using TDC's constraints in mirt and Stan

These examples fit the multiple-group 2PL model implied by TDC's output, in
[mirt](https://cran.r-project.org/package=mirt) and in Stan via
[rstan](https://mc-stan.org/rstan/), on one replication from the manuscript's
simulations: three groups, N = 250, 20% DIF, replication 1 (the quick-start
replication in the main README).

| File | Contents |
|---|---|
| `fit_mirt.R` | Fit with `mirt::multipleGroup()` using the TDC mirt syntax |
| `fit_rstan.R` | Fit with rstan using the TDC Stan constraint matrices |
| `tdc_partial_invariance.stan` | The Stan model used by `fit_rstan.R` |
| `tdc_output/` | TDC output for the example replication |
| `data/responses_Three_250_20_Replication1.csv` | Simulated responses: `group` (1-3) and `Item1`-`Item10` (0/1) |
| `data/true_parameters_Three_250_20_Replication1.csv` | Generating slopes `a` and intercepts `b` by item and group |
| `data/true_group_means_Three_250_20_Replication1.csv` | Mean of the true thetas in each group |

## Running the examples

From the repository folder:

```bash
Rscript examples/fit_mirt.R      # a few seconds
Rscript examples/fit_rstan.R     # a few minutes with 4 cores
```

`fit_mirt.R` needs the R package mirt. `fit_rstan.R` needs rstan 2.26 or later
and a working C++ toolchain (see the
[rstan installation guide](https://github.com/stan-dev/rstan/wiki)).

The files in `tdc_output/` were made with:

```bash
python run_tdc.py \
  --input InterDIFNet_Three_Group_Simulation_Study_Results/Classification_Results_Three_250_20_Replication1.csv \
  --thresholds Optimal_Thresholds_Three.csv \
  --output-dir examples/tdc_output --name example
```

## The model

Both examples fit the model of the manuscript (Quan & Wang, 2026, Eq. 1):

    logit P(y_ij = 1) = a[j, g] * theta_i - b[j, g]

for person i in group g and item j, with theta ~ N(mu[g], 1). Group 1 is the
reference group (mu[1] = 0); the other group means are estimated. Item-group
cells that TDC places in the same cluster share one slope or intercept; all
other cells have their own.

- **mirt** writes the model as `a1 * theta + d`, so its intercept is `d = -b`.
  The constraints and the latent scale come from the syntax file
  (`CONSTRAINB` lines and `FREE [2, ..., S] = (GROUP, MEAN_1)`).
- **Stan** takes the constraint matrices: within an item, groups with the same
  positive number share a parameter, and 0 means the group has its own.
  `fit_rstan.R` turns the matrices into a map from item-group cells to
  parameters. The priors are those used for the manuscript's Bayesian results:
  a ~ LogNormal(0, 0.5), b ~ Normal(0, 2), mu[2:S] ~ Normal(0, 5). The sampler
  settings are also the manuscript's: 4 chains of 7,000 iterations with 2,000
  warmup, `adapt_delta = 0.95`, `max_treedepth = 12`.

The Stan model is the one in the difnet R package
(`inst/stan/partial_invariance.stan`), copied unchanged; its comments refer to
difnet's `fit_irt()`, which builds the same data list as `fit_rstan.R`.

## Using your own data

Replace the data file with your own responses (a `group` column coded
1, ..., S with group 1 as the reference group, and one 0/1 column per item in
the same order as the rows of the probability file), and point the scripts to
the files TDC wrote for your data.
