# Inventory and delivery reliability

Use `python reproduce.py reliability` from the release root for a clean run. It creates an isolated model, generates the forecasts, runs every stage, compares the numerical outputs and draws the figures.

For development, `run.py` accepts `--stage screen`, `selection`, `validation`, `diagnostics` or `summary`, plus `--out` and `--jobs`. The default stage is `all`. Execute stages in that order; diagnostics can run independently once the input series are available. Intermediate histories are cached under the chosen output directory. Resume only when the electricity inputs, physical model, prices and assumptions are unchanged. Use a new output directory after changing them; the lower-level caches do not hash source code.

Screening and selection use the adequate-reserve account. Validation enforces the installed capacity. A successful history has no missed receipt and restores the reserve at the terminal date. `account.cpp` also retains startup shortages when an evaluation window begins after operation has started.

The sample sets are disjoint and fixed in `run.py`. `selected.csv` freezes the decisions before independent evaluation. Annual-cost ties at the nearest euro cent follow a fixed candidate order; reported costs retain full precision. Validation outcomes never determine the chosen design.

`check.py` exercises physical and statistical cases with known answers. `verify.py` checks sample separation, selection-only reserve sizes and finite-capacity records. `report.py` creates the three figures and three LaTeX files from the numerical tables. The full field guide is in `RESULTS.md` at the release root.
