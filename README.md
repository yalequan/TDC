# Transitive DIF Clustering (TDC)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22282501.svg)](https://doi.org/10.5281/zenodo.22282501)

Transitive DIF Clustering (TDC) finds partial measurement invariance across
many groups. For each item, it uses estimated probabilities of differential
item functioning (DIF) between every pair of groups to sort the groups into
clusters that can share that item's slope or intercept. It then writes the
matching equality constraints for a multiple-group IRT model in
[mirt](https://cran.r-project.org/package=mirt) (R) and in Stan.

This repository contains:

- `TDC.py`: the TDC method, plus the K-means and hierarchical clustering
  comparisons used in the manuscript;
- `run_tdc.py`: a command-line runner for your own data and for reproducing the
  manuscript's simulations;
- the InterDIFNet classification probabilities and decision thresholds used in
  the manuscript.

TDC is described in:

> Quan, Y., & Wang, C. (2026). Transitive differential item functioning
> clustering: A graph-theoretic approach to identifying many-group partial
> measurement invariance. *Psychological Methods*. Advance online publication.
> https://doi.org/10.1037/met0000873

## What's new

- **v0.1.2** adds worked examples of fitting the TDC constraints in mirt and
  in Stan (rstan); see [examples/](examples/README.md).
- **v0.1.1** fixes an error where TDC could produce mirt constraints that were 
  unidentifiable. If a group's mean cannot be identified from the intercept 
  constraints, it issues a warning and adds a `# WARNING` line to the 
  syntax file.
  
The clusters and the Stan constraint files are unchanged. **If you used mirt
syntax files from v0.1.0, regenerate them with v0.1.1.** See
[CHANGELOG.md](CHANGELOG.md) for the full list of changes.

## How TDC works

For each item, and separately for slopes (`DIF_a`) and intercepts (`DIF_b`):

1. Build an S × S matrix of DIF probabilities for the S groups.
2. Link two groups when their DIF probability is below the decision threshold
   (low probability of DIF means the parameter can be shared).
3. Take the transitive closure of the links (Floyd–Warshall), so that if group
   A links to B and B links to C, A, B and C are in one cluster.
4. Read off the connected components. Groups in the same component share the
   parameter; a group on its own gets its own parameter.
5. Write the clusters as mirt `CONSTRAINB` statements and as Stan constraint
   matrices.

## Installation

Python 3.10 or later is recommended; version 0.1.1 was tested with Python 3.13.

```bash
git clone https://github.com/yalequan/TDC.git
cd TDC
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

The requirements are numpy, pandas, scipy, scikit-learn, networkx, matplotlib
and seaborn.

## Quick start

Run TDC on one of the included simulation files:

```bash
python run_tdc.py \
  --input InterDIFNet_Three_Group_Simulation_Study_Results/Classification_Results_Three_250_20_Replication1.csv \
  --thresholds Optimal_Thresholds_Three.csv \
  --output-dir TDC_Results_quick_start \
  --name quick_start
```

This prints the clusters and the mirt syntax and writes four files to
`TDC_Results_quick_start/` (see [Output files](#output-files)).

## Using your own data

### Input file

TDC needs one CSV file of DIF probabilities, such as the output of
InterDIFNet:

- one row per item, in the same order as the items in your response data;
- one column per DIF type and pair of groups, named
  `DIF_a_Group<i>Group<j>` (slopes) and `DIF_b_Group<i>Group<j>` (intercepts);
  either order of the two groups is accepted (`Group1Group2` or `Group2Group1`);
- both DIF types: the intercept (`DIF_b`) clusters are what identify the
  groups' latent means;
- groups numbered 1, 2, ..., S without gaps;
- every pair of groups exactly once for each DIF type;
- values that are probabilities between 0 and 1 (the probability that the
  item's parameter differs between the two groups), with no missing values.

For three groups and ten items, the file looks like this (first three items
shown; values from `Classification_Results_Three_250_20_Replication1.csv` in
this repository):

```text
DIF_a_Group1Group2,DIF_a_Group1Group3,DIF_a_Group2Group3,DIF_b_Group1Group2,DIF_b_Group1Group3,DIF_b_Group2Group3
0.12216238,0.12218511,0.113078296,0.049282763,0.049261935,0.045683354
0.13966456,0.13975666,0.121403046,0.11584113,0.11588098,0.11868063
0.15874144,0.15879829,0.13606548,0.07850616,0.078526825,0.07801957
```

A first column of item labels is optional. Any first column whose name does
not start with `DIF_` is used as labels, including the unnamed row-number
column that `write.csv()` in R and `to_csv()` in pandas add by default. No
other extra columns are allowed. With item labels, the same file looks like
this:

```text
Item,DIF_a_Group1Group2,DIF_a_Group1Group3,DIF_a_Group2Group3,DIF_b_Group1Group2,DIF_b_Group1Group3,DIF_b_Group2Group3
Item1,0.12216238,0.12218511,0.113078296,0.049282763,0.049261935,0.045683354
Item2,0.13966456,0.13975666,0.121403046,0.11584113,0.11588098,0.11868063
Item3,0.15874144,0.15879829,0.13606548,0.07850616,0.078526825,0.07801957
```

The number of groups is read from the column names. TDC checks these rules
before it runs and stops with a message listing any problems, for example:

```text
run_tdc.py: error: my_probabilities.csv: The DIF probability data cannot be used by TDC:
  - missing DIF_a group pairs: DIF_a_Group3Group7
  - DIF_a_Group1Group5: values missing for item(s) 5
```

From Python, `TDC()` raises a `ValueError` with the same message; you can also
call `check_classification_data()` in `TDC.py` on a data frame yourself.

Groups are numbered 1 to S. **Group 1 is the reference group**: its latent
trait is fixed at mean 0 and variance 1 in the mirt syntax. Number your groups
so that the group you want as the reference is Group 1, and code the group
variable in your response data the same way (1, 2, ..., S).

### Thresholds

A pair of groups is linked when its DIF probability is below the threshold.
Give one threshold for slopes and one for intercepts, either as a CSV file:

```text
Threshold_a,Threshold_b
0.18,0.40
```

or on the command line with `--threshold-a` and `--threshold-b`. The thresholds
used in the manuscript are in `Optimal_Thresholds_Three.csv` and
`Optimal_Thresholds_Ten.csv`. If you give no thresholds, TDC searches for a
recommended threshold for each DIF type.

### Command line

```bash
python run_tdc.py --input my_probabilities.csv --thresholds my_thresholds.csv
python run_tdc.py --input my_probabilities.csv --threshold-a 0.18 --threshold-b 0.40 \
                  --output-dir my_results --name study1
```

| Option | Meaning |
|---|---|
| `--input CSV` | DIF probability file (required for your own data) |
| `--thresholds CSV` | CSV with columns `Threshold_a` and `Threshold_b` |
| `--threshold-a P`, `--threshold-b P` | thresholds for slopes and intercepts, instead of a file |
| `--output-dir DIR` | where to write results (default `TDC_Results_<name>`) |
| `--name NAME` | label used in output file names (default: input file name) |
| `--plots` | also save a cluster plot for each item |
| `--quiet` | print less output |

Run `python run_tdc.py --help` for the full list.

### From Python

```python
from TDC import TDC

TDC(
    classification_file="my_probabilities.csv",
    base_filename="study1",
    groups="study1",                  # label only
    data_folder="data",               # folder containing the CSV
    results_folder="my_results",
    thresholds_file="my_thresholds.csv",
    save_mirt_constraints=True,
    save_stan_constraints=True,
    generate_plots=False,
)
```

See the docstring (`help(TDC)`) for all options.

## Output files

For a run named `<name>`, TDC writes:

| File | Contents |
|---|---|
| `Estimated_MIRT_constraints_<name>.txt` | mirt model syntax |
| `Estimated_Stan_a_constraints_<name>.csv` | slope constraint matrix for Stan |
| `Estimated_Stan_b_constraints_<name>.csv` | intercept constraint matrix for Stan |
| `Estimated_Stan_metadata_<name>.json` | numbers of items, groups and constraints |

**mirt syntax.** For the quick-start example (three groups, ten items; DIF on
items 5 and 9) the file begins and ends like this:

```text
F = 1-10
# Group specific constraints for item 1
CONSTRAINB[1, 2, 3] = (1, a1)
CONSTRAINB[1, 2, 3] = (1, d)
...
# Group specific constraints for item 10
CONSTRAINB[2, 3] = (10, a1)
CONSTRAINB[1, 2, 3] = (10, d)
# Latent scale: group 1 fixed at mean 0, variance 1; other group means free, variances fixed at 1
FREE [2, 3] = (GROUP, MEAN_1)
```

`CONSTRAINB[1, 2, 3] = (1, a1)` makes item 1's slope equal in groups 1, 2 and
3; `d` is mirt's intercept. Item 10's slope is shared by groups 2 and 3 only, so
Group 1 has its own slope. Items with no line (here items 5 and 9) have
separate parameters in every group. The last line sets the latent scale.

**Stan constraint matrices.** One row per item and one column per group. A 0
means that group's parameter is free (group-specific); groups with the same
positive number share one parameter:

```text
,Group1,Group2,Group3
Item1,1,1,1
...
Item5,0,0,0
...
Item10,0,8,8
```

### Fitting the model in R

```r
library(mirt)

syntax <- paste(readLines("TDC_Results_quick_start/Estimated_MIRT_constraints_quick_start.txt"),
                collapse = "\n")
model <- mirt.model(syntax)

# responses: N x J matrix of 0/1 item responses, items in the same order as
#            the rows of the probability file
# group:     group membership coded 1, 2, ..., S (Group 1 = reference)
S   <- 3
fit <- multipleGroup(responses, model = model,
                     group = factor(group, levels = seq_len(S)),
                     technical = list(NCYCLES = 2000))
extract.mirt(fit, "converged")    # should be TRUE
coef(fit, simplify = TRUE)
```

mirt's default limit is 500 EM cycles, which is not always enough for these
models; 2,000 matches the difnet R package. EM stops as soon as it converges, so
the higher limit only matters for fits that need it. If a fit still has not
converged, raise `NCYCLES` and refit.

All equality constraints and the latent scale come from the syntax, so do not
also pass an `invariance` argument. The group numbers in the syntax
(`CONSTRAINB[1, 2, 3]`, `FREE [2, 3]`) must match the levels of the group
factor exactly: mirt silently ignores names it does not recognise, so code the
groups as 1, 2, ..., S.

### Worked examples in mirt and Stan

The [examples/](examples/README.md) folder fits the model on the quick-start
replication (three groups, N = 250, 20% DIF), with its simulated responses and
generating parameters included:

- `examples/fit_mirt.R` fits `multipleGroup()` with the TDC syntax and reports
  the item parameters by group, the group means, person scores and recovery of
  the generating values;
- `examples/fit_rstan.R` fits the same model in Stan from the two constraint
  matrices, with the manuscript's priors and sampler settings, and reports
  convergence, posterior means and recovery.

```bash
Rscript examples/fit_mirt.R
Rscript examples/fit_rstan.R
```

## Reproducing the manuscript

The manuscript's TDC results come from the InterDIFNet classification
probabilities in this repository:

| Design | Sample sizes | DIF percentages | Replications included |
|---|---|---|---:|
| Ten groups | 1,000; 2,000; 4,000 | 20%, 40% | 558 |
| Three groups | 250; 500; 1,000 | 20%, 40% | 586 |

The design had up to 100 replications per condition (600 per design). Fifty-six
replications are not included because their upstream estimation did not
converge (42 ten-group and 14 three-group); the runner skips them.

Run every included case:

```bash
python run_tdc.py
```

or a subset:

```bash
python run_tdc.py --groups Three --sizes 250 --percentages 20 --reps 1 2 3
```

| Option | Meaning |
|---|---|
| `--groups` | `Ten`, `Three` or both (default both) |
| `--sizes` | sample sizes (default: all for each design) |
| `--percentages` | `20`, `40` or both (default both) |
| `--reps` | replication numbers (default: all included) |

Results go to `TDC_Ten_Group_Results/` and `TDC_Three_Group_Results/`. Each
replication produces the four output files above, using the design's threshold
file. In Python, the same runs are available through `TDC_simulation_study()`
in `TDC.py`.

The K-means and hierarchical clustering comparisons from the manuscript are in
section 4 of `TDC.py` and are run by `TDC_simulation_study()`.

## Repository contents

```text
TDC.py                                            TDC method and manuscript comparisons
run_tdc.py                                        command-line runner
requirements.txt                                  Python dependencies
Optimal_Thresholds_Ten.csv                        manuscript thresholds, ten groups
Optimal_Thresholds_Three.csv                      manuscript thresholds, three groups
InterDIFNet_Ten_Group_Simulation_Study_Results/   classification probabilities, ten groups
InterDIFNet_Three_Group_Simulation_Study_Results/ classification probabilities, three groups
examples/                                         fitting the constraints in mirt and Stan
CHANGELOG.md, CITATION.cff, LICENSE
```

## Scope

This repository covers the TDC stage: from DIF probabilities to model
constraints. It does not include InterDIFNet training, generation of the
simulated response data, the empirical analyses, or the IRT model estimation
reported in the manuscript.

## How to cite

If you use TDC, please cite the article:

> Quan, Y., & Wang, C. (2026). Transitive differential item functioning
> clustering: A graph-theoretic approach to identifying many-group partial
> measurement invariance. *Psychological Methods*. Advance online publication.
> https://doi.org/10.1037/met0000873

To cite the software, use the Zenodo DOI, which always resolves to the latest
version:

> Quan, Y., & Wang, C. (2026). *Transitive DIF Clustering (TDC)* (Version 0.1.2)
> [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.22282501

```bibtex
@article{quan2026tdc,
  author  = {Quan, Yale and Wang, Chun},
  title   = {Transitive differential item functioning clustering: A graph-theoretic
             approach to identifying many-group partial measurement invariance},
  journal = {Psychological Methods},
  year    = {2026},
  doi     = {10.1037/met0000873},
  note    = {Advance online publication}
}

@software{quan2026tdcsoftware,
  author    = {Quan, Yale and Wang, Chun},
  title     = {Transitive {DIF} Clustering ({TDC})},
  version   = {0.1.2},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.22282501},
  url       = {https://github.com/yalequan/TDC}
}
```

GitHub's "Cite this repository" button uses [CITATION.cff](CITATION.cff).

## License

Copyright (C) 2026 Yale Quan and Chun Wang.

TDC is free software: you can redistribute it and/or modify it under the terms
of the GNU General Public License as published by the Free Software Foundation,
either version 3 of the License, or (at your option) any later version. See
[LICENSE](LICENSE).

Version 0.1.0 was released on Zenodo under CC BY 4.0; version 0.1.1 and later
are released under GPL-3.0-or-later.
