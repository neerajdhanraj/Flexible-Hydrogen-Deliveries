# Hourly supply cases

Run the hourly cases from the model directory after building the C++ dispatch libraries and generating production and forecasts. The figures stage reads the supplied CSV files directly.

| Stage | Calculation | Principal outputs |
|---|---|---|
| screen | Reference dispatch, other emergency prices, peak screening and margins | firm/decision.csv, firm/peak.csv, resample/margins.csv, resample/uncertainty.csv |
| guard | Limited and full credit for regular gas, including selection uncertainty and the regional replay | secure/final.csv, secure/transfer.csv, fullcredit/final.csv |
| verify | Independent mass balance, command timing, annual settlement, future observations | Counts and largest residuals printed separately for each credit rule |
| bounds | Frozen supplier orders, isolated losses and a linear relaxation with perfect information | boundnew/summary.csv, boundnew/full_summary.csv, boundnew/full_strict.csv, boundnew/full_shocks.csv |
| figures | Historical decision, guard and rate figures | firm/decision.pdf, secure/guardmap.pdf, secure/ratecurve.pdf |

The guarded comparison reads the screen outputs. The fixed-order runs need the training arrays produced by the guard stage and its credit.csv file. Use the default fresh calculation for a changed input, parameter, model or forecast. The reuse option is only for resuming an interrupted job with the same settings; it does not check whether the inputs have changed.

## Units and records

H is storage duration in hours, P (or cap) the emergency rate in t/h, w the emergency price in EUR/kg, and S and X the contracted refinery response and additional withdrawal in kg/h. The reference charge for S is EUR 100 per kg/h per year. Quantities in annual accounts are in tonnes; savings are fixed-delivery cost minus flexible-delivery cost in EUR/year. A blank saving is not a zero. Some plans have no feasible comparison. A negative operating cost can reflect surplus sales and does not represent project profit.

For the initial peak screen the order rule is independent of the emergency rate limit. value/dispatch.py runs the EUR 15/kg case, and firm/price_sweep.py recomputes response paths for the other prices. Fixed-delivery gas flows can be repriced directly. Each annual account belongs to a continuous multi-year trajectory. The 330 comparisons combine five gas prices, eleven limits, two networks and three storage durations. firm/peak.csv records the largest emergency purchase for each history at the nonbinding 5.6 t/h limit. The hour index starts at zero within a year of 8,760 UTC hours.

The guarded rules change orders before they become binding. In secure/final.csv, limited credit counts the regular order only at the two lowest limits tested. In fullcredit/final.csv, up to 1 t/h may be counted at every limit. The gain column covers 2002–2016. The lo and hi columns keep the plans fixed, while blo and bhi include reselection. The transfer column in the full-credit table covers 2018–2019. For limited credit use the guard rows in secure/transfer.csv.

For fixed supplier orders the LP is an upper bound on possible savings under the same orders, not a jointly optimized procurement policy. It relaxes ramp and inventory restrictions outside retained periods. The response rate in the joint dispatch can differ from the rate in a fixed-order test. The isolated production losses in full_shocks.csv start from the original state each time; they are not consecutive outages.
