# Refinery flexibility, inventory and supply reliability

Model and data for *Valuing flexible hydrogen deliveries to refineries under inventory and supply constraints*, by Neeraj Dhanraj Bokde and Philip Hart.

A supplier delivers 30,000 tonnes of hydrogen per year. The refinery can cover a temporary reduction in receipts and accept deferred gas later. The study compares this service with changes in supplier orders, opening inventory, withdrawal rights, ordinary storage and a separate reserve. Fixed and flexible delivery face the same supply and selection requirements.

Version 1.1.2 includes the revised IJHE article with all detailed methods and extended results integrated as appendices. It retains finite-reserve shortage accounting, chronological initialization tests, inventory financing, joint investment selection and independent equipment histories. Numerical results are unchanged.

## Installation

Use Linux or WSL2, Python 3.12, a C++17 compiler (`g++`) and Liberation Sans (`fonts-liberation2` on Debian/Ubuntu).

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py check
```

After installation, the hydrogen calculations need no network access. Keep Python assertions enabled. Reference software versions are pinned in `requirements.txt`.

## Reproduction modes

| Command | Work performed |
| --- | --- |
| `python reproduce.py check` | Regenerate physical production, check reported arithmetic and recreate all figures from the distributed reference tables. |
| `python reproduce.py reliability --jobs 4` | Rerun the inventory/reliability screen, selection, independent validation, finite-reserve shortages and warm-up comparisons. Historical comparisons use their reference tables. |
| `python reproduce.py daily --jobs 4` | Rerun the original daily-reserve investment experiments and forecasts. Other comparisons use their reference tables. |
| `python reproduce.py full --jobs 4` | Rerun all hydrogen comparisons, including the historical hourly experiments and the new reliability analysis. |

Use a new directory for every clean reproduction, for example `python reproduce.py reliability --jobs 4 --out build/reliability-clean`. The command refuses an existing nonempty output directory. Computed tables are compared with the reference tables using absolute tolerance `1e-6` and relative tolerance `1e-9`. Printed numerical checks allow rounding in the last reported digit.

`check` verifies the supplied results; it does not demonstrate that investment selection has been rerun. The other modes distinguish actual simulations from reference-table checks. Use `--strict-figures` to reject any pixel difference at 144 dpi; fonts and rendering libraries can affect that check.

Add `--paper` to compile the article and its appendices from the regenerated figures and numerical passages. This requires `latexmk` and a LaTeX distribution with the Elsevier article class and the packages used in `paper/Hydrogen.tex`. For example, `python reproduce.py check --strict-figures --paper --out build/paper-check` checks the supplied results and builds the combined PDF in `build/paper-check/paper/`.

Alternatively add `--paper-engine tectonic` to use Tectonic 0.17.0. Tectonic downloads its TeX bundle and fonts on first use, then caches them. The hydrogen simulations themselves remain offline after dependency installation.

## Reading the outputs

Each reproduction writes an isolated model under `build/<mode>/model`, tables under `results/` and vector figures under `figures/`. The reliability analysis also generates the numerical passages and appendix tables used in the LaTeX source.

| Table under reference/reliability | Contents |
| --- | --- |
| selected.csv | Decisions frozen after the selection histories. |
| validation.csv | Finite-capacity results for separate histories. |
| joint.csv | Opening inventory selected jointly with other decisions. |
| joint_comparisons.csv | Paired costs for the jointly selected alternatives. |
| original_shortages.csv | Missed receipts under the original installed reserves. |
| warmup.csv | Carried-forward states and startup/evaluation shortages. |
| convergence.csv | Selection sensitivity to sample size. |

The response group reserves a positive rate. If it costs more than fixed delivery, the supplier should choose no response under those assumptions. A failed plan is never assigned zero cost or an unconditional saving. History-level reliability is conditional on the common weather record and assumed outage generator; histories are not independent weather samples.

Costs are the procurement, contract, storage and inventory terms that vary across alternatives. Common production costs are omitted. Negative cost accounts include surplus-sale credits and do not represent net profit.

See `RESULTS.md` for the correspondence between the article and numerical outputs, and `VERIFICATION.md` for the execution record.

## Electricity model

The arrays in `model/input/` are hourly power ceilings at Lingen in MW. They permit the hydrogen calculations without repeating electricity optimisation. To rerun that model:

```sh
python -m pip install highspy==1.16.1
python model/grid/solve.py --output build/grid-sample
python model/grid/solve.py --all --jobs 2 --output build/grid-all
```

The first calculation solves selected low-supply periods; the second covers 1,471,728 model-hours and writes replacement power series. Hydrogen calculations use the distributed series by default because small solver differences near module start thresholds can change discrete trajectories. The source is processed network and time-series inputs, not the original provider archives. Credits, transformations and terms are in `model/grid/README.md`.

## Citation and reuse

Code uses the MIT License; original results use CC BY 4.0. Third-party inputs retain their original terms. See `CITATION.cff`, `LICENSE` and `DATA_LICENSE.md`. No repository DOI is claimed in this release.
