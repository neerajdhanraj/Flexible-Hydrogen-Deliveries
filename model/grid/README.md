# Electricity supply at Lingen

The hydrogen calculations use hourly power limits in `model/input/`.
This directory supplies the German and Danish dispatch model and the
processed inputs needed to solve it offline. These limits are simulated,
not measurements at the refinery or the electrolyser.

## Checks and figures

Run from `model/` after `python plant/generate.py`:

```sh
python grid/check.py
python grid/figures.py
```

The checks write three tables in `grid/results/`:

- `weather2018.csv`: mean absolute error and bias in percentage points.
  Bias is model minus delivered output.
- `resolutions.csv`: mean power, distance to Lingen and the number of hours
  below 100 kW, using the 635-site case for comparison.
- `annual_gap.csv`: annual sum of the missing hydrogen when the hourly
  delivery rate exceeds plant production plus 3.375 t/h of withdrawals.

The plotting script draws the network, technology and grid-resolution figures in `figures/`. Both maps use the
network tables and Natural Earth outlines. The vector layer
`data/labels.pdf` holds only the first map's title, legend and fixed labels.

## Optional electricity re-optimisation

Install `highspy==1.16.1` in addition to the main dependencies. Run the
short check, one full year or all cases, respectively:

```sh
python grid/solve.py --output grid/sample
python grid/solve.py --case site635 --year 2014 --output grid/one-year
python grid/solve.py --all --jobs 2 --output grid/solves
```

The short check selects the first window with the largest number of hours
below 0.1 MW. It uses a week for wind240 and a day for each other case,
in 2014 for the weather scenarios and 2018 for measured inputs.
Each process uses one HiGHS thread. A full run covers 1,471,728 model-hours.
Use a new output directory for each run.

Each command writes the new MW arrays and `comparison.csv` with the largest
absolute difference from the archived profile in each window. A difference
above 0.002 MW triggers an error. The full run also writes all eleven input
arrays in `grid/solves/input/` and low-power records in
`grid/solves/bottlenecks.csv`. It never overwrites the distributed profiles.
Inspect the comparison before using the new limits. Changes in solver settings
can change which nodes receive power in a tied optimum. Even small differences
near a start threshold can affect later decisions.

`profiles.py` builds hourly loads, generation ceilings, scheduled link limits
and contracted generation by node. `dispatch.py` first minimises unserved load
and then preserves service at each node. The lossless LP tests connection
headroom up to 306.3 MW. The available power supplied to the plant is capped
at 300 MW. A third portfolio, half onshore wind and half PV, is retained
in the clustered solve order to preserve the warm-start sequence. Only
mixed and offshore profiles enter the comparison. `losses.py` uses two
linear segments in each flow direction and a 300 MW ceiling.

## Input tables

All clocks start at 00:00 UTC on 1 January. The weather years 1980–2017
omit 29 February. The 2016–2019 replay includes it. The 2010–2017
resolution comparison uses the last 70,080 hours of the weather record.

| File in `data/` | Contents |
| --- | --- |
| `nodes*.csv` | Longitude, latitude, demand and renewable shares, fossil and bioenergy capacity in GW. The site table also gives cluster membership. |
| `branches*.csv` | German AC corridors. Endpoints are zero-based row numbers. B is GW/radian, K is GW. |
| `coefficients.csv` | Quadratic loss coefficients q in inverse GW for the 120-node grid. |
| `map*.csv`, `tso*.csv` | Wind zones and control-area weights. Each site inherits the wind profile of its 240-node cluster. |
| `weather.npz` | 332,880 values per field. Divide integers by 1,000,000 to recover demand in GW and renewable capacity factors. |
| `replay.npz` | 35,064 rows of area loads in GW, scaled generation factors and six directional limits in GW. Column order for ntc is in `prepare.py`. |
| `validation2018.npz` | 8,760 hourly pairs of national capacity factors per country and technology. The suffixes model and delivery denote reconstructed and measured profiles. |
| `offshore.csv` | German offshore capacities for interpolation, with dates and report pages. |
| `bottlenecks.csv` | One row per hour below 0.1 MW by network. Index starts at zero in 2010. Compare connection headroom and gross contracted power in MW. |

The labels won, wof and spv mean onshore wind, offshore wind and solar PV.
The weather-based mixed cases use the prefix wind, offshore-only cases off,
and the regional replay actual. The 120-node variants island and loss close
the German–Danish links and add branch losses, respectively.

## Sources and transformations

The packaged inputs are processed model tables. The original plant registers,
complete provider archives and administrative polygons are not distributed.
Retain source attribution and the applicable data terms with any redistribution.

- Network: [Xiong et al., PyPSA-Eur v0.6](https://doi.org/10.5281/zenodo.14144752),
  © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright).
  The derived network database is available under
  [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/).
  We retained the connected German AC grid, merged substation voltage levels,
  clustered adjacent sites and aggregated parallel lines. Load and offshore
  allocations use the [SciGRID-DE example](https://github.com/PyPSA/PyPSA/tree/91a16bd9d949bae8a2efc6013dd47b0df73507f3/examples/networks/scigrid-de)
  distributed with PyPSA.
- Open Power System Data: [conventional plants](https://doi.org/10.25832/conventional_power_plants/2020-10-01),
  [renewable plants](https://doi.org/10.25832/renewable_power_plants/2020-08-25)
  and [time series](https://doi.org/10.25832/time_series/2020-10-06).
  German loads and generation use ENTSO-E Transparency Platform data from
  50Hertz, Amprion, TenneT and TransnetBW, processed by OPSD. National
  capacity indicators use the source release and the offshore reports
  listed in `offshore.csv`. See the [provider metadata](https://data.open-power-system-data.org/time_series/2020-10-06/datapackage.json).
- Danish measurements: Energinet, [Energi Data Service](https://www.energidataservice.dk/),
  ProductionConsumptionSettlement, CapacityPerMunicipality and TransmissionLines.
  Hourly zonal totals, monthly installed capacity and transfer limits are
  modified from the original data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Demand and Danish weather: [Bloomfield, Brayshaw and Charlton-Perez](https://doi.org/10.17864/1947.239),
  © University of Reading 2020, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  German demand uses `demand_region2` from the
  [Hilbers test systems](https://github.com/ahilbers/renewable_test_PSMs/tree/f6f20d49555b322685f02a3365d692303cbc79cd).
  The profiles were subset, aligned and regionalised.
- Wind and PV: [PECD 4.2](https://doi.org/10.24381/cds.f323c5ec) via
  [Wiersma, Energy Weather Explorer](https://github.com/frankwiersma/energy-weather-explorer/tree/1401910d01b3674d5704b0da293976645cdf1757).
  Contains modified Copernicus Climate Change Service information (2024).
  Neither the European Commission nor ECMWF is responsible for any use of
  this information. The German regions use Eurostat GISCO NUTS 2021,
  © EuroGeographics for administrative boundaries. The map outlines are
  [Natural Earth](https://www.naturalearthdata.com/) 1:50m Admin 0 countries.

### Rebuilding the compact profile files

The NPZ files are the starting point for dispatch. For those preparing
a different set of aligned series, `python grid/prepare.py SOURCE DESTINATION`
converts the following tables to NPZ. This optional converter starts after
geographic assignment, weather reconstruction and source extraction.

- `SOURCE/data/history.csv.gz`: German load (GW) and spv; `de.csv.gz`:
  the seven German onshore and three offshore hourly wind factors; `hourly.csv.gz`:
  Danish load, national PV and the zonal wind factors. For each region and day,
  add an offset to the national wind shape and clip each value to
  [0, 1]. Use 33 bisections on [−1, 1] to match the regional daily mean.
  Round to six decimals. The offshore DK1 mean weights DKW11_OFF and DKW12_OFF
  by 1,134.5 and 459.2 MW.
- In the same directory, `de_actual.csv.gz` and `danish.csv.gz` contain
  hourly area generation and load in MW. `capacities.csv` contains monthly
  Danish zonal capacities (MW). `ntc.csv.gz` contains hourly transfer
  limits (MW) after one-hour forward fills at two clock changes.
- `SOURCE/weather/de2018.csv.gz` and `test2018.csv.gz` are the corresponding
  German and Danish weather factors for 2018. `obs.csv.gz` contains German
  generation and capacity fields from the OPSD single-index table.

All tables use UTC interval starts in their first column. The supplied
script lists field names, normalisation and aggregation by zone.
