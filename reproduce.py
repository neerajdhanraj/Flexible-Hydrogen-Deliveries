"""Reproduce the hydrogen delivery study in an isolated working directory."""

import argparse
import csv
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / "reference"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_files():
    entries = (ROOT / "SHA256SUMS").read_text().splitlines()
    for entry in entries:
        expected, name = entry.split("  ", 1)
        if digest(ROOT / name) != expected:
            raise ValueError(f"Changed input or reference output: {name}")
    print(f"Verified {len(entries)} data files.")


def run(work, *args):
    print("  ", *args, flush=True)
    subprocess.run([sys.executable, "-B", *map(str, args)], cwd=work, check=True)


def compile_models(work):
    for stem in ("secure/secure", "recourse/rolling"):
        subprocess.run(
            ["g++", "-std=c++17", "-O3", "-shared", "-fPIC", stem + ".cpp", "-o", stem + ".so"],
            cwd=work,
            check=True,
        )


def prepare(work):
    run(work, "plant/generate.py")
    run(work, "plant/profiles.py")
    run(work, "grid/check.py")


def inputs(work):
    compile_models(work)
    run(work, "plant/validate.py")
    run(work, "better/forecast.py")
    run(work, "holdout/generate.py")
    run(work, "spatial/audit.py")


def hourly(work, jobs):
    for stage in ("screen", "guard", "verify", "bounds"):
        run(work, "hourly.py", "--jobs", jobs, "--stage", stage)


def sensitivity(work, jobs):
    run(work, "spatial/replay.py")
    for name in ("stress", "quota", "opening"):
        run(work, f"supplyrisk/{name}.py")
    run(work, "expiry/annual.py", jobs)
    run(work, "expiry/cases.py")
    run(work, "expiry/checks.py")
    run(work, "tariff/purchase.py", jobs)
    run(work, "tariff/evaluate.py")
    run(work, "tariff/alternatives.py")
    run(work, "tariff/volume.py")


def daily(work):
    for name in ("daycost", "invest", "extend", "report", "frontier", "outages", "initial"):
        run(work, f"daily/{name}.py")


def plots(work, output, strict):
    import pymupdf

    dest = output / "figures"
    dest.mkdir(exist_ok=True)
    run(work, "system_schematic.py", "--output", "figures")
    run(work, "grid/figures.py")
    run(work, "better/skillplot.py")
    run(work, "hourly.py", "--stage", "figures")
    run(work, "tariff/figures.py")
    run(work, "daily/plot.py")
    mismatched = []
    with (REFERENCE / "figures.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if len({row['figure'] for row in rows}) != len(rows):
        raise ValueError("Figure names must be unique.")
    with (output / "rendering.csv").open("w", newline="") as stream:
        report = csv.writer(stream)
        report.writerow(["number", "figure", "expected", "observed", "match"])
        for row in rows:
            name = row["figure"]
            (src,) = work.glob(f"*/{name}.pdf")
            path = dest / src.name
            shutil.copyfile(src, path)

            with pymupdf.open(path) as pdf:
                if len(pdf) != 1:
                    raise ValueError(f"Expected one page for {name}")
                rect = pdf[0].rect
                for key, measured in [("width_pt", rect.width), ("height_pt", rect.height)]:
                    if abs(float(row[key]) - measured) > 0.01:
                        raise ValueError(f"{name}: different page size")
                pix = pdf[0].get_pixmap(dpi=144, alpha=False)
                observed = hashlib.sha256(pix.samples).hexdigest()
            expected = row["sha256_rgb_144dpi"]
            report.writerow([row["number"], name, expected, observed, expected == observed])
            if observed != expected:
                mismatched.append(name)
    if mismatched:
        message = "Different rendering at 144 dpi: " + ", ".join(mismatched)
        if strict:
            raise ValueError(message)
        print(message, file=sys.stderr)
        print("Check fonts and library versions; see rendering.csv.", file=sys.stderr)
    else:
        print(f"All {len(rows)} figures match their reference renderings at 144 dpi.")


def collect(work, output, groups):
    """Copy the tables to results/ and compare regenerated records."""
    import pandas as pd

    dest = output / "results"
    count = 0
    for original in sorted(REFERENCE.glob("*/**/*.csv")):
        rel = original.relative_to(REFERENCE)
        actual = work / rel
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(actual, target)
        if rel.parts[0] not in groups:
            continue
        if digest(actual) != digest(original):
            a, b = (pd.read_csv(file) for file in (actual, original))
            pd.testing.assert_frame_equal(
                a,
                b,
                check_dtype=False,
                check_exact=False,
                rtol=1e-9,
                atol=1e-6,
                obj=rel.as_posix(),
            )
        count += 1
    shutil.copyfile(work / "plant/diagnostics.csv", dest / "plant_diagnostics.csv")
    if count:
        print(f"Compared {count} regenerated result tables with reference data.")
    else:
        print("Used reference tables for dispatch and contract choices.")


def compile_paper(work, output, engine):
    """Compile the article and integrated appendices from regenerated outputs."""
    if not shutil.which(engine):
        raise RuntimeError(f"Install {engine} to use --paper with this engine.")
    dest = output / "paper"
    shutil.copytree(ROOT / "paper", dest,
                    ignore=shutil.ignore_patterns("*.aux", "*.log", "*.out", "*.fls", "*.fdb_latexmk", "Hydrogen.pdf", "Hydrogen_Delivery_IJHE.pdf"))
    for src in (output / "figures").glob("*.pdf"):
        shutil.copyfile(src, dest / "figures" / src.name)
    for src in (work / "reliability").glob("reliability_*.tex"):
        shutil.copyfile(src, dest / src.name)
    command=(["tectonic", "-X", "compile", "Hydrogen.tex", "--keep-logs", "--keep-intermediates"]
             if engine == "tectonic" else ["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "Hydrogen.tex"])
    subprocess.run(command, cwd=dest, check=True, stdout=subprocess.DEVNULL)
    log = (dest / "Hydrogen.log").read_text()
    if "undefined references" in log or "undefined citations" in log:
        raise ValueError("The article has unresolved cross-references or citations.")
    shutil.copyfile(dest / "Hydrogen.pdf", dest / "Hydrogen_Delivery_IJHE.pdf")
    print("Compiled article with integrated appendices, regenerated figures and numerical passages.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["check", "daily", "reliability", "full"], nargs="?", default="check")
    parser.add_argument("--jobs", type=int, default=4, help="Worker limit in the main sweeps")
    parser.add_argument("--out", type=Path, help="New output directory, default build/MODE")
    parser.add_argument("--paper", action="store_true", help="Compile the article and appendices; requires a supported LaTeX engine")
    parser.add_argument("--paper-engine", choices=["latexmk", "tectonic"], default="latexmk")
    parser.add_argument(
        "--strict-figures", action="store_true", help="Fail on any pixel difference"
    )
    args = parser.parse_args()
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        parser.error("Do not disable assertions; the numerical checks require them.")
    if args.jobs < 1:
        parser.error("--jobs must be positive.")
    if not shutil.which("g++"):
        parser.error("Install g++ with C++17 support.")
    started = monotonic()
    os.environ.update(
        PYTHONDONTWRITEBYTECODE="1",
        MPLBACKEND="Agg",
        H2_JOBS=str(args.jobs),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        SOURCE_DATE_EPOCH="0",
    )
    check_files()
    output = (args.out or ROOT / "build" / args.mode).resolve()
    if output.is_relative_to(ROOT / "model") or output.is_relative_to(REFERENCE):
        parser.error("Choose an output path outside the code and reference directories.")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("Choose a new --out directory so existing data cannot affect the run.")
    output.mkdir(parents=True, exist_ok=True)
    work = output / "model"
    shutil.copytree(
        ROOT / "model",
        work,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.so", "solves"),
    )
    groups = set()
    if args.mode != "full":
        for src in REFERENCE.glob("*/**/*.csv"):
            rel = src.relative_to(REFERENCE)
            if args.mode == "daily" and rel.parts[0] in ("daily", "better"):
                continue
            if args.mode == "reliability" and rel.parts[0] == "reliability":
                continue
            dst = work / rel
            dst.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(src, dst)

    prepare(work)
    run(work, "reliability/check.py")
    if args.mode in ("daily", "full"):
        inputs(work)
        groups.update(["better", "daily"])
        if args.mode == "full":
            hourly(work, args.jobs)
            sensitivity(work, args.jobs)
            groups.update(x.name for x in REFERENCE.iterdir() if x.is_dir())
        else:
            run(work, "tariff/alternatives.py")
        daily(work)
    if args.mode in ("reliability", "full"):
        run(work, "reliability/run.py", "--jobs", args.jobs, "--out", work / "reliability")
        groups.add("reliability")
    run(work, "check_results.py")
    run(work, "reliability/verify.py", "--results", work / "reliability")
    run(work, "reliability/report.py", "--results", work / "reliability", "--output", work / "reliability")
    collect(work, output, groups)
    shutil.copytree(work / "grid/results", output / "results/grid")
    plots(work, output, args.strict_figures)
    if args.paper:
        compile_paper(work, output, args.paper_engine)
    print(f"Completed {args.mode} in {monotonic() - started:.0f} s. Output: {output}")


if __name__ == "__main__":
    main()
