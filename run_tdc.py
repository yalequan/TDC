#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Run Transitive DIF Clustering (TDC) from the command line.

Two modes:

Your own data
    python run_tdc.py --input my_probabilities.csv --thresholds my_thresholds.csv
    python run_tdc.py --input my_probabilities.csv --threshold-a 0.40 --threshold-b 0.35

    The input CSV has one row per item and one DIF-probability column per DIF
    type and group pair, named DIF_a_Group1Group2, DIF_b_Group1Group2, ...
    TDC writes mirt syntax and Stan constraint files to --output-dir.

Manuscript reproduction (default when --input is not given)
    python run_tdc.py                                  # every included case
    python run_tdc.py --groups Three --sizes 250 --percentages 20 --reps 1 2 3

Reference: Quan, Y., & Wang, C. (2026). Psychological Methods.
https://doi.org/10.1037/met0000873

Copyright (C) 2026 Yale Quan and Chun Wang. Licensed under the GNU General
Public License, version 3 or (at your option) any later version; see LICENSE.
"""

import argparse
import os
import re
import sys
import time
from pathlib import Path
from typing import List, Optional

# Write figures to files without opening plot windows.
os.environ.setdefault("MPLBACKEND", "Agg")

import pandas as pd  # noqa: E402

from TDC import TDC, TDC_simulation_study, check_classification_data  # noqa: E402


REPOSITORY_DIR = Path(__file__).resolve().parent

# Manuscript simulation designs included in this repository.
DESIGNS = {
    "Ten": {
        "sizes": [1000, 2000, 4000],
        "data_folder": "InterDIFNet_Ten_Group_Simulation_Study_Results",
        "results_folder": "TDC_Ten_Group_Results",
        "thresholds": "Optimal_Thresholds_Ten.csv",
    },
    "Three": {
        "sizes": [250, 500, 1000],
        "data_folder": "InterDIFNet_Three_Group_Simulation_Study_Results",
        "results_folder": "TDC_Three_Group_Results",
        "thresholds": "Optimal_Thresholds_Three.csv",
    },
}
PERCENTAGES = [20, 40]


# ---------------------------------------------------------------------------
# Manuscript reproduction
# ---------------------------------------------------------------------------

def discover_replications(
    data_folder: Path,
    groups: str,
    sample_size: int,
    dif_percentage: int,
) -> List[int]:
    """Return sorted replication numbers available for one simulation condition."""
    filename_pattern = re.compile(
        rf"^Classification_Results_{re.escape(groups)}_"
        rf"{sample_size}_{dif_percentage}_Replication(\d+)\.csv$"
    )
    replications = []

    for file_path in data_folder.glob("Classification_Results_*.csv"):
        match = filename_pattern.match(file_path.name)
        if match:
            replications.append(int(match.group(1)))

    return sorted(set(replications))


def run_simulation_design(
    groups: str,
    sample_sizes: List[int],
    percentages: List[int],
    requested_reps: Optional[List[int]],
    data_folder_name: str,
    results_folder_name: str,
    thresholds_filename: str,
) -> int:
    """Run the requested sample-size, DIF-percentage and replication conditions."""
    data_folder = REPOSITORY_DIR / data_folder_name
    results_folder = REPOSITORY_DIR / results_folder_name
    thresholds_file = REPOSITORY_DIR / thresholds_filename
    processed_cases = 0

    if not data_folder.is_dir():
        raise FileNotFoundError(f"Simulation data folder not found: {data_folder}")
    if not thresholds_file.is_file():
        raise FileNotFoundError(f"Threshold file not found: {thresholds_file}")

    for sample_size in sample_sizes:
        for dif_percentage in percentages:
            available = discover_replications(
                data_folder=data_folder,
                groups=groups,
                sample_size=sample_size,
                dif_percentage=dif_percentage,
            )
            if requested_reps is None:
                replications = available
            else:
                replications = [r for r in requested_reps if r in available]
                missing = sorted(set(requested_reps) - set(available))
                if missing:
                    print(
                        f"  Note: {groups} groups, N={sample_size}, DIF={dif_percentage}%: "
                        f"replication(s) {missing} not included in this repository; skipped."
                    )
            if not replications:
                print(
                    f"No input files found for {groups} groups, "
                    f"N={sample_size}, DIF={dif_percentage}%; skipping."
                )
                continue

            started = time.time()
            print(
                f"Running {groups} groups, N={sample_size}, "
                f"DIF={dif_percentage}%: {len(replications)} replication(s)",
                flush=True,
            )
            TDC_simulation_study(
                groups=groups,
                percentages=[dif_percentage],
                sizes=[sample_size],
                replications=replications,
                dif_types=["DIF_a", "DIF_b"],
                data_folder=str(data_folder),
                results_folder=str(results_folder),
                save_mirt_constraints=True,
                save_stan_constraints=True,
                thresholds_file=str(thresholds_file),
                verbose=False,
                generate_tdc_plots=False,
                generate_kmeans_plots=False,
                generate_hierarchical_plots=False,
                show_title=True,
                print_constraints=False,
                color_transitive=True,
                legend_fontsize=20,
                show_plots=False,
            )
            processed_cases += len(replications)
            print(
                f"  done in {time.time() - started:.0f} s; results in {results_folder}",
                flush=True,
            )

    return processed_cases


def run_manuscript(args: argparse.Namespace) -> None:
    """Reproduce the manuscript simulations (all cases, or the requested subset)."""
    groups = args.groups or list(DESIGNS)
    percentages = args.percentages or PERCENTAGES
    totals = {}
    for design in groups:
        spec = DESIGNS[design]
        sizes = spec["sizes"]
        if args.sizes:
            sizes = [s for s in args.sizes if s in spec["sizes"]]
            unknown = sorted(set(args.sizes) - set(spec["sizes"]))
            if unknown:
                print(
                    f"Note: {design} groups has sample sizes {spec['sizes']}; "
                    f"ignoring {unknown}."
                )
        totals[design] = run_simulation_design(
            groups=design,
            sample_sizes=sizes,
            percentages=percentages,
            requested_reps=args.reps,
            data_folder_name=spec["data_folder"],
            results_folder_name=spec["results_folder"],
            thresholds_filename=spec["thresholds"],
        )

    summary = "; ".join(f"{totals[d]} {d}-group case(s)" for d in totals)
    print(f"TDC simulations complete: {summary} processed.")


# ---------------------------------------------------------------------------
# Your own data
# ---------------------------------------------------------------------------

def _fail(message: str) -> None:
    sys.exit(f"run_tdc.py: error: {message}")


def check_input_file(path: Path) -> None:
    """Check that a classification-probability file follows TDC's input rules.

    The file is read the way TDC() reads it: a first column whose name does not
    start with "DIF_" is taken as item labels. The rules are those of
    check_classification_data() in TDC.py.
    """
    if not path.is_file():
        _fail(f"input file not found: {path}")
    try:
        data = pd.read_csv(path)
    except Exception as exc:  # pragma: no cover - message passed to the user
        _fail(f"could not read {path} as CSV: {exc}")
    if len(data.columns) and not str(data.columns[0]).startswith("DIF_"):
        data = data.set_index(data.columns[0])
    try:
        n_groups = check_classification_data(data)
    except ValueError as exc:
        _fail(f"{path.name}: {exc}")
    print(f"{path.name}: {len(data)} items, {n_groups} groups")


def write_thresholds(args: argparse.Namespace, output_dir: Path, name: str) -> Optional[Path]:
    """Return the thresholds CSV to use, writing one from --threshold-a/-b if given."""
    if args.thresholds:
        path = Path(args.thresholds)
        if not path.is_file():
            _fail(f"thresholds file not found: {path}")
        columns = pd.read_csv(path, nrows=0).columns
        if not {"Threshold_a", "Threshold_b"} <= set(columns):
            _fail(f"{path.name} must have columns Threshold_a and Threshold_b.")
        return path

    if args.threshold_a is None and args.threshold_b is None:
        print(
            "No thresholds given: TDC will search for a recommended threshold for "
            "each DIF type. Use --thresholds or --threshold-a/--threshold-b to set them."
        )
        return None

    if args.threshold_a is None or args.threshold_b is None:
        _fail("give both --threshold-a and --threshold-b, or neither.")
    for label, value in (("--threshold-a", args.threshold_a), ("--threshold-b", args.threshold_b)):
        if not 0 < value < 1:
            _fail(f"{label} must be between 0 and 1 (got {value}).")

    path = output_dir / f"TDC_thresholds_{name}.csv"
    pd.DataFrame(
        {"Threshold_a": [args.threshold_a], "Threshold_b": [args.threshold_b]}
    ).to_csv(path, index=False)
    print(f"Thresholds written to {path}")
    return path


def run_own_data(args: argparse.Namespace) -> None:
    """Run TDC on one classification-probability file."""
    input_path = Path(args.input).resolve()
    check_input_file(input_path)

    name = args.name or input_path.stem
    output_dir = Path(args.output_dir or f"TDC_Results_{name}").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    thresholds_file = write_thresholds(args, output_dir, name)

    print(f"Running TDC on {input_path.name}; results in {output_dir}", flush=True)
    TDC(
        classification_file=input_path.name,
        base_filename=name,
        groups=name,
        dif_types=["DIF_a", "DIF_b"],
        data_folder=str(input_path.parent),
        results_folder=str(output_dir),
        thresholds_file=str(thresholds_file) if thresholds_file else None,
        save_mirt_constraints=True,
        save_stan_constraints=True,
        print_constraints=not args.quiet,
        generate_plots=args.plots,
        save_plots=args.plots,
        verbose=not args.quiet,
    )
    print(f"TDC complete. Output files are in {output_dir}")


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run Transitive DIF Clustering (TDC). With --input, run TDC on your own "
            "DIF-probability file; otherwise reproduce the manuscript simulations."
        ),
    )

    own = parser.add_argument_group("your own data")
    own.add_argument("--input", metavar="CSV",
                     help="classification-probability file (one row per item; columns "
                          "DIF_a_GroupXGroupY and DIF_b_GroupXGroupY)")
    own.add_argument("--thresholds", metavar="CSV",
                     help="CSV with columns Threshold_a and Threshold_b")
    own.add_argument("--threshold-a", type=float, metavar="P",
                     help="DIF probability threshold for slopes (DIF_a)")
    own.add_argument("--threshold-b", type=float, metavar="P",
                     help="DIF probability threshold for intercepts (DIF_b)")
    own.add_argument("--output-dir", metavar="DIR",
                     help="folder for results (default: TDC_Results_<name>)")
    own.add_argument("--name", help="label used in output file names (default: input file name)")
    own.add_argument("--plots", action="store_true", help="save a cluster plot for each item")
    own.add_argument("--quiet", action="store_true", help="print less output")

    sim = parser.add_argument_group("manuscript reproduction (default)")
    sim.add_argument("--groups", nargs="+", choices=list(DESIGNS),
                     help="designs to run (default: both)")
    sim.add_argument("--sizes", nargs="+", type=int, metavar="N",
                     help="sample sizes to run (default: all for each design)")
    sim.add_argument("--percentages", nargs="+", type=int, choices=PERCENTAGES,
                     help="DIF percentages to run (default: 20 and 40)")
    sim.add_argument("--reps", nargs="+", type=int, metavar="R",
                     help="replication numbers to run (default: all included)")

    args = parser.parse_args(argv)

    simulation_options = [args.groups, args.sizes, args.percentages, args.reps]
    if args.input and any(o is not None for o in simulation_options):
        parser.error("--groups/--sizes/--percentages/--reps apply only to the "
                     "manuscript reproduction, not to --input.")
    own_options = [args.thresholds, args.threshold_a, args.threshold_b,
                   args.output_dir, args.name]
    if not args.input and (any(o is not None for o in own_options) or args.plots):
        parser.error("--thresholds/--threshold-a/--threshold-b/--output-dir/--name/--plots "
                     "need --input.")
    if args.thresholds and (args.threshold_a is not None or args.threshold_b is not None):
        parser.error("use --thresholds or --threshold-a/--threshold-b, not both.")
    return args


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    if args.input:
        run_own_data(args)
    else:
        run_manuscript(args)


if __name__ == "__main__":
    main()
