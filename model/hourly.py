"""Historical peak screening, guarded ordering and fixed-order response.

Run from the model directory with production and forecasts in place, after
compiling recourse/rolling.so and secure/secure.so. The figures stage needs
only the distributed result tables.
"""

import argparse
import os
from pathlib import Path
import subprocess
import sys

STAGES = ("screen", "guard", "verify", "bounds", "figures")


def run(script, *args):
    command = [sys.executable, "-B", script, *map(str, args)]
    print("Running", *command[2:], flush=True)
    subprocess.run(command, check=True)


def screen(jobs):
    """Recompute annual accounts, peak screens, margins and paired samples."""
    for directory in ("value/raw", "firm/raw"):
        Path(directory).mkdir(exist_ok=True)
    run("value/dispatch.py", jobs)
    run("firm/price_sweep.py", jobs)
    run("firm/results.py")
    run("firm/inspect_peak.py", jobs)
    run("resample/benchmark.py")


def guard(jobs):
    """Test limited and full credit for the next regular backup order."""
    Path("secure/raw").mkdir(exist_ok=True)
    run("secure/sweep.py", jobs, 15, "5.25,4,3.375,5,4.5,5.6,3", "2,3,4", "240,120")
    for price in (5, 20):
        run("secure/sweep.py", jobs, price, "5.25,4,5.6", 2, 240)
    run("secure/assess.py", jobs)
    run("secure/metrics.py")
    run("secure/transfer.py", jobs)
    run("secure/flexible.py", jobs)
    run("secure/credit.py")
    run("secure/checkmap.py")


def verify():
    """Check balances, ramp integrals, settlement and information timing."""
    run("secure/verify.py")
    run("secure/verify.py", "--credit")


def bounds():
    """Compare feasible commands with a three-hour preview and an LP bound."""
    source = Path("boundnew/response.cpp")
    subprocess.run(
        [
            os.environ.get("CXX", "g++"),
            "-std=c++17",
            "-O3",
            "-fPIC",
            "-shared",
            str(source),
            "-o",
            str(source.with_suffix(".so")),
        ],
        check=True,
    )
    run("boundnew/bench_run.py")
    run("boundnew/confirm.py")
    run("boundnew/full.py")


def figures():
    """Regenerate the decision, guardmap and ratecurve figures."""
    run("firm/charts.py")
    run("secure/figures.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2, help="Number of worker processes.")
    parser.add_argument(
        "--stage",
        choices=("all", *STAGES),
        default="all",
        help="Run a single stage; dependencies must already exist.",
    )
    parser.add_argument(
        "--reuse",
        action="store_true",
        help="Resume unchanged simulations from local raw and eval files.",
    )
    options = parser.parse_args()
    if not Path("secure/engine.py").exists():
        parser.error("Run this command from the model directory.")
    if options.jobs < 1:
        parser.error("At least one worker is required.")
    for key in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = "1"
    os.environ["REUSE_HOURLY"] = "1" if options.reuse else "0"
    if options.stage in ("all", "screen"):
        screen(options.jobs)
    if options.stage in ("all", "guard"):
        guard(options.jobs)
    if options.stage in ("all", "verify"):
        verify()
    if options.stage in ("all", "bounds"):
        bounds()
    if options.stage in ("all", "figures"):
        figures()


if __name__ == "__main__":
    main()
