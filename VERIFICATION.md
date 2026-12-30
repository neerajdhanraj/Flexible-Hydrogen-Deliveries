# Verification record

Release 1.1.0, 29 December 2026.

## Executed calculations

The historical hydrogen analysis was rerun from an empty working directory using the preceding release's `full` command. Production, forecasts, operating comparisons, network replays, daily supply and investment experiments were recomputed. All **53 regenerated numerical tables** agreed with their reference values at absolute tolerance 1e-6 and relative tolerance 1e-9. Its 12 historical figures also reproduced exactly at 144 dpi.

The new inventory and reliability study was executed in stages. The final screen contains 2,256 dispatch policies over five histories. The 150 shortlisted policies were evaluated on 100 new histories. Selection froze 265 scenario choices, corresponding to 141 distinct finite-capacity configurations, before testing 300 separate histories: 42,300 finite-capacity evaluations. Historical failures and continuous warm-up were also simulated. No validation history was used to choose a policy or reserve size.

Intermediate simulation records were reused during shortlist refinement only when their inputs and equations were unchanged; missing candidate evaluations were computed. The final selection and validation tables exclude obsolete candidates. These staged executions are not described as a new, single-command run of the entire revised `full` mode.

A separate empty working directory refitted the forecast and repeated every frozen configuration for seeds 3001, 3150 and 3300. All 423 records matched the corresponding final validation records. This is a repeat using the same implementation and installed dependencies, not an independent implementation or external audit.

## Release checks

The public `check --strict-figures --paper --paper-engine tectonic` command ran successfully in a new output directory. It verified 103 input/reference checksums, regenerated hydrogen production, checked the reported numerical relationships and reproduced **all 15 figures exactly** at 144 dpi. It compiled the article from those figures and generated numerical passages. Final editorial changes to appendix references and sampling interpretation were compiled again through the same paper-build routine. The PDF has no unresolved citations or cross-references, and no text outside the checked page bounds.

Finite-reserve checks cover hand-calculated mass balances, missed receipts, refill, shared flow limits, UTC daily settlement and state carryover across a warm-up boundary. Additional checks verify distinct sample sets, selection-only reserve sizes, installed-capacity bounds, terminal restoration and deterministic annual-cost ties. All 265 selected choices also remained identical after two additional CSV read/write cycles.

`check` intentionally uses the distributed reference tables for investment decisions. Actual new simulations are run by `reliability`, `daily` or `full`, as described in README.md. Reference-table verification should not be reported as rerunning the investment search.

## Software and measured resources

- Linux x86-64, Python 3.12.16, g++ 14.2.0; nine logical CPUs available.
- Python versions are pinned in requirements.txt. The tested article compiler was Tectonic 0.17.0; latexmk is also supported but was not used for this final build.
- The historical hydrogen rerun took 6,042 seconds (1.68 hours). It began with two workers and used seven for later independent sweeps. Only the private rerun's worker limits were changed; equations, inputs and task lists were unchanged.
- The public release check took 296 seconds while other calculations were running.
- The isolated three-history repeat took 80.25 seconds, including compilation and forecast fitting. Its peak process resident memory was 303.6 MiB. This is not a measured peak for the full parallel study.
- Development-stage timings, including cached/incremental executions, are retained in verification.json. They are observations on a shared machine, not clean-mode benchmark estimates. Parallel memory use and runtime depend on worker count.

## Scope and remaining limits

The electricity optimisations were not rerun for this revision. The supplied hourly MW series, processed input data, electricity model source and optional HiGHS commands remain in the release. The new scientific analysis reruns the hydrogen model from those power inputs.

The 300 validation histories share one 15-year weather sequence and the assumed outage model. Their outcomes do not establish industrial performance, independent weather reliability, convergence of rare-event reserve requirements or a simultaneous confidence guarantee across the decision grid. Plant-specific reformer response and commercial supply offers remain scenario assumptions.

The release has been prepared for repository deposit. No public repository DOI is claimed. Third-party credits and terms are recorded in DATA_LICENSE.md and model/grid/README.md.

## Editorial update verification

After the wording and punctuation edits, the public check and paper build passed again in 66 seconds. All 15 figures reproduced at 144 dpi. The full 39-page PDF matched the article compiled from regenerated figures and numerical passages. No em dashes remain in the PDF. The equations and all numerical input/result files are unchanged; only the figure-rendering manifest was updated.

## Publication revision verification

The public `check --strict-figures --paper --paper-engine tectonic` command passed in a new output directory in 35 seconds. It verified all 103 data checksums, regenerated hydrogen production, passed the numerical and finite-reserve checks, and reproduced all 15 figures exactly at 144 dpi. The final 40-page article was compiled from those regenerated figures and numerical passages. Cross-references and citations resolve, all extracted figure text is black, and no em dashes remain. The main article and appendices were visually reviewed for clipping, table layout and figure legibility.

The five main equations retain the hydrogen balance, delivery debt, finite reserve, joint investment and contract valuation. Detailed operating and cost rules are retained in the new controller appendix. The original citations and equation labels are preserved, with the expanded buffer equation given its own appendix label. Numerical inputs, physical implementations and simulation result tables are unchanged. This was a publication and plotting revision; it did not rerun the investment search or electricity optimisations.

## IJHE revision, version 1.1.1

On 30 December 2026, the public `check --strict-figures --paper --paper-engine tectonic` command passed in a new output directory. It verified 103 data checksums, regenerated hydrogen production, passed the numerical and finite-reserve checks, and reproduced all 16 figures exactly at 144 dpi. Its 289-second elapsed time included downloading the compiler's initial TeX dependencies. The final presentation fixes were rebuilt through the same two-document compilation routine.

The main article has 18 pages and the supplementary material has 25. All pages were visually reviewed; the two PDFs have no unresolved citations or cross-references, no em dashes and no non-black text. Cross-document references use the delivered PDF filenames. The abstract is 145 words and the five highlights are within 85 characters each. All 92 original citation keys, 27 labelled equations and 31 displayed equation environments are retained across the two documents.

The additional system schematic depicts the model's physical connections. The new experiment and cost-decomposition tables, shorter historical narrative and conditional investment interpretation use the existing calculations. Comparing 108 input/model/result files with release 1.1.0 found only the figure-rendering manifest changed. In the reliability reporting module, only the text-generation function changed. Neither the investment search nor the electricity optimisation was rerun for this editorial revision. No public repository DOI has been assigned.

## Integrated appendices, version 1.1.2

On 30 December 2026, the public check and paper build passed in a new output directory in 35 seconds. All 103 data checksums and numerical checks passed, and all 16 figures reproduced exactly at 144 dpi. All seven supplementary sections were integrated as Appendices A-G, with appendix-specific equation, figure and table numbering, one bibliography and internal references throughout. The combined article has 42 pages. The final reference wording was compiled again through the same build routine.

The scientific content, inputs, physical calculations and numerical results are unchanged. There are no unresolved references, separate-supplement links or remaining supplementary-material mentions in the article. Appendix transitions and the declarations/reference area were visually checked. The delivered source and replication packages build a single PDF and contain no separate supplementary document.
