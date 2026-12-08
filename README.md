# agro-decision-engine

A decision-support prototype for Australian cattle producers. It combines
public climate, market and exchange-rate data to ask: how uncertain is the
cattle price 8 weeks ahead, and does that uncertainty make waiting worth it?

**Status: version 2.** The data pipeline, the forecasting experiments and the
"sell now vs wait" simulation work end to end. The forecasting models did not
beat a naive baseline, so the project quantifies price uncertainty instead of
predicting a single price. Public data only: no farm-level data.

*Figures as of the week of 23 November 2026; the forecast log updates weekly.*
The published analysis is fixed at that price week (`PUBLISHED_AS_OF` in
`src/simulation/sell_or_wait.py`), so the figures below do not move when new
prices arrive; `python src/export/dashboard_tables.py --as-of latest` gives the
same tables for the newest week.

## Key findings

1. Gradient boosting models using climate, US market prices and the AUD/USD
   exchange rate did not beat "the price stays the same" at an 8-week horizon,
   neither in the development years (2012-2023) nor in 2024-2026. 2024-2026 is
   **not a holdout**: every year up to 2026 was evaluated while the features,
   hyperparameters and variants were being chosen, so no result here is
   out-of-sample. That bias favours the models, so the negative result is
   unlikely to reverse. Out-of-sample evidence will come from the weekly
   forecasts logged in `forecasts/forecast_log.csv`: each one can be scored
   about nine weeks after it is made, so the first scores are due in late
   January 2027.
2. Since the direction of the price could not be predicted, the simulation
   shows the range of outcomes instead. Valuing a 480 kg animal with the
   National Heavy Steer Indicator and counting full costs (the gain drawn from
   its uncertain range, 0.25-0.75 kg a day on pasture and 1.6-2.4 in the
   feedlot; hay at A$2.0 a day on pasture and the ration at A$7.5 a day in the
   feedlot; interest at 7% a year, about A$25 per animal; and 1% mortality,
   about A$23), waiting 8 weeks had a median of A$106 per animal in the
   feedlot (90% interval of the median A$79 to 133, waiting wins 69%) and
   about A$0 on pasture (A$2, interval -A$22 to +A$23, waiting wins 50%). The
   10th percentile was -A$172 (feedlot) and -A$231 (pasture), and the average
   of the worst 10% -A$282 and -A$327. As a rule, waiting pays only if the
   price is expected to fall by less than 2.7% (feedlot) or to rise by more
   than 1.0% (pasture) in 8 weeks; the historical median change is +1.1%.
   Freight and commissions are not included. For a decision in late
   November, a season stress test (only the windows that started within two
   weeks of week 48) gives A$49 in the feedlot (interval A$-15 to 174) and
   -A$51 on pasture, but the seasonal difference itself is not established
   (interval -4.5 to +2.0 percentage points of median change).
   *Assumptions, not from a published source:* the feedlot
   gain range (1.6-2.4 kg a day), the 7% interest rate and the 1%
   mortality. The pasture range (0.25-0.75 kg a day) is the wet-season range
   from the northern Australian grazing studies cited in `sell_or_wait.py`, so
   it may not hold in dry seasons or southern regions. Drawing the gain
   uniformly from either range, and the 480 kg live weight, are assumptions
   too. **Under these assumptions, waiting 8 weeks on pasture is a coin flip,
   not a profit.** With feed costs only (a fixed gain of 2.0 and 0.5 kg a day,
   no interest or mortality) the medians are A$157 and A$51, and the 10th
   percentile was a loss of A$100 and A$170 (waiting won in 77% and 61% of the
   simulations). With feed costs only, across two price indicators, three
   history windows and the two scenarios the median stayed positive in all 12
   variants (A$23-216),
   while the 10th-percentile loss ranged from A$89 to A$343. Two caveats: with
   the last five years of history the 90% interval of the pasture median
   crosses 0 (A$-32 to 70 with the heavy steer, A$-59 to 97 with the EYCI;
   `sell_or_wait_compare.py` marks them), and the four "no drift" variants are
   positive by construction, since their median is just the value of the
   weight gained minus the feed.
3. Validating the data exposed two real problems: the dating of one US price
   series changes over time, and tree models cannot extrapolate a price level
   that rose from about 220 to over 1,190 c/kg. Fixing them lowered the error by
   2-4 c/kg in the backtest, but the baseline still won. Both fixes were chosen
   after seeing every year, so the improvement is not verified out-of-sample.
   It could not be separated whether the cause is missing information or an
   8-week price that behaves like a random walk.

## Data sources

- **SILO** (Queensland Government): daily rainfall and minimum/maximum
  temperature on a 5 km grid, 2000-2026, for two locations (central
  Queensland and the Riverina, NSW). Licensed under CC BY 4.0.
  https://www.longpaddock.qld.gov.au/silo/
- **MLA Statistics API** (Meat & Livestock Australia):
  - the Eastern Young Cattle Indicator (EYCI, c/kg carcass weight), a
    seven-day rolling average of young cattle sales at saleyards in Queensland,
    NSW and Victoria (MLA documents give 23 and 26 saleyards);
  - the National Heavy Steer Indicator (c/kg live weight), grown steers bought
    by processors;
  - the CME Feeder Cattle Index and the US imported beef price (90CL Boneless
    Beef, NZ/Australia);
  - Australian red meat exports (downloaded but not used, see Limitations).

  Reproduced courtesy of Meat & Livestock Australia Limited - www.mla.com.au
- **Reserve Bank of Australia (RBA)**: daily AUD/USD exchange rate (indicative
  4pm rates): the current statistical table F11.1 (CSV, 2023 onwards) and six
  historical daily files (.xls, 1999-2022), downloaded by
  `src/ingest/rba_fx.py`.

## Pipeline

1. `src/ingest/` downloads raw data exactly as received. The MLA download
   works year by year into a staging folder and only replaces a cached year
   once it is complete; it retries on server errors and rate limits (HTTP 429)
   and resumes after an interruption. The RBA current table is downloaded again
   on every run.
2. `src/load/` loads the raw files into a local DuckDB database. US prices
   published as 0 (holiday weeks) are dropped on load; the raw files are kept
   as received.
3. `src/checks/validate_pipeline.py` runs the data quality checks (PASS, WARN
   or FAIL), including data freshness and a row count of every cached MLA year
   against the total announced by the API.
4. `src/transform/build_weekly.py` builds the weekly modelling tables.
5. `src/model/` runs the forecasting experiments: a single train/test split
   (`baseline_vs_climate.py`), rolling yearly evaluations up to 2023
   (`rolling_evaluation*.py`), and the AUD/USD comparison with development
   years and the 2024-2026 period (`rolling_evaluation_fx.py`).
6. `src/simulation/sell_or_wait.py` runs the decision simulation, and
   `sell_or_wait_compare.py` compares it across price indicators and history
   windows.
7. `src/forecast/make_forecasts.py` logs this week's forecasts, frozen in
   `config/forecast_model.json`, to `forecasts/forecast_log.csv`. It refuses to
   run if the git tree is not clean, the validator reports a FAIL or the data
   is stale. The model it runs (features, training and price band) lives in
   `src/forecast/live_model.py`, which the experiments import too, so they
   evaluate exactly the logged features. `docs/forecast_protocol.md` fixes,
   before the first row, how the log will be scored and what result would
   lead to adopting or retiring a model.
8. `tests/` checks the pipeline, the evaluation protocol and the simulation.

## Data quality findings

- All SILO gridded values are interpolated estimates, not station readings.
  Days where a variable has source code 75 (long-term average, not a real
  estimate) are excluded. In this download that affected only the most recent
  day.
- The EYCI only changes from Monday to Thursday and repeats from Friday to
  Sunday, so the project works with weekly data (one price per week).
- 185 days are missing from the price series. Most fall in the year-end break
  (roughly 24 December to 5 January), so they are not filled or invented.
- Three heavy steer holiday values come from minimal trade: 25 December 2014
  (209.64 c/kg on 22 head), 26 December 2017 (230.00 on 1 head) and
  25 December 2024 (230.00 on 5 head), against hundreds or thousands of head
  on a normal day. The same 230.00 appears exactly in 2017 and 2024; whether
  it is a single lot or a value MLA fills in is still to be checked with MLA.
  The database matches the raw MLA pages. These days fall in incomplete
  weeks, so the simulation does not use them. The validator marks every day
  priced on fewer than 50 head (48 heavy steer days, all in the year-end
  break) and leaves them out of its check for day-to-day jumps above 10%.
- The US 90CL beef price is dated on Thursday until 2011, on Wednesday in
  2012-2016 and on Friday since 2017, so every US series is read with the same
  lag (the latest value up to the Sunday before the forecast week).
- Three US cow price series are published as 0 in two holiday weeks (4 July
  2019 and Thanksgiving 2020). Those rows are dropped on load.

## Results

**Forecasting the EYCI 8 weeks ahead.** In the first experiment, gradient
boosting models were trained on data before 2018 and tested on 2018-2023 (with
an 8-week gap between the two periods, to avoid leakage; forecasts whose
outcome falls in 2024 or later are left out).

| Model | MAE (c/kg) | vs baseline |
|---|---|---|
| Baseline: price stays the same | 56.3 | - |
| Model without climate | 70.1 | +25% |
| Model with climate | 64.4 | +14% |

Neither model beat the baseline. The rolling yearly evaluation with relative
features, US prices and AUD/USD (`rolling_evaluation_fx.py`) gives the same
answer: in 2012-2023 the baseline averaged 44.2 c/kg against 45.5 for the best
variant (climate + AUD/USD), and in 2024-2026 56.5 against 59.6. Both periods
were seen during development (see Key findings).

**Sell now vs wait 8 weeks.** Because the direction of the price could not be
predicted, the simulation measures how much the heavy steer price has
historically moved over 8 weeks (812 changes since 2010) and applies 10,000
random historical changes to the latest price (487.7 c/kg live weight, week of
23 November 2026). Historically the 8-week change ranged from -8.0% to +10.7%
(10th and 90th percentiles), with a median of +1.1%.

![Price fan chart](docs/price_fan_chart.png)

![Margin distribution](docs/margin_distribution.png)

The live weight of the animal (480 kg) is an **assumption**. The feed costs and
weight gains come from published figures (feedlot: grain-fed trading budgets
from Beef Central; pasture: northern Australian grazing studies and the hay
report of Dairy Australia / AFIA) and do not cover southern regions.
`sell_or_wait.py` reports two cost cases, FULL COSTS first (uncertain gain,
interest and mortality, see Key findings) and FEED ONLY second: the feedlot
median is A$106 with full costs and A$157 with feed only, the pasture median
about A$0 and A$51. The margin chart shows the full-cost case. For each
scenario it also prints a decision rule (the price change waiting needs to
break even, what each percentage point is worth, and the cost of each kg
gained against what a kg is worth), the average of the worst 10% of
outcomes, the probability of a large loss, and a season stress test. These
figures depend on the assumptions above, so they should not be read as a
recommendation.

## Limitations

- Climate comes from only two grid points, while the EYCI reflects the whole
  eastern market.
- The models use climate, two US prices and the AUD/USD rate. Export volumes
  were downloaded but are not used, and the herd cycle is not included.
- No result is out-of-sample yet: 2012-2026 was seen while the models were
  designed. The logged forecasts are the only clean test, and they need
  several years to separate small differences, because consecutive 8-week
  forecasts overlap.
- The simulation assumes the future resembles 2010-2026, including the price
  rise during that period. Overlapping 8-week windows are not independent, and
  the changes are drawn without regard to the season or the current price
  level. For the season, `sell_or_wait.py` shows a stress test next to the
  pooled result.
- The year-end break removes 50 of the 862 heavy steer 8-week windows since
  2010: those that start or end in the Christmas or New Year week.
  `src/simulation/year_end_windows.py` rebuilds them from the last published
  day of each incomplete week and finds them more volatile than the complete
  windows (standard
  deviation of the 8-week change 10.3% against 8.0%, leaving out the windows
  that use three holiday values that jump more than 10% from the day before:
  25 December 2014, 26 December 2017 and 25 December 2024); the price band
  and the simulated margins may be somewhat too narrow. Whether the 8-week
  change depends on the week of the year is not established.
  `src/analysis/season_analysis.py` finds a weak signal in 2010-2026: the
  count of weeks that stand out has a placebo p of 0.08-0.10, and 0.04-0.06
  for falls only once adjusted for the 72 variants tried. Where and in which
  direction (falls for windows that start between September and early
  December) is exploratory, because it was read from the same data, and it
  does not repeat since 2020. For start weeks 46-50, the season of a
  late-November decision, fixed in advance, the median change is -2.6% in
  2010-2026 (placebo p 0.02-0.04): -3.4% in 2010-2019 and +1.0% in
  2020-2026 (6 years). The data is left as it is;
  `sell_or_wait.py` reports how many windows started within two weeks of the
  decision's week of the year and marks LOW CONFIDENCE when the break left
  few (decisions in weeks 42-47 and 50-2).
- Neither cost case in `sell_or_wait.py` includes freight or commissions.
  The feed-only case also keeps the weight gain fixed, and
  `sell_or_wait_compare.py` uses the feed-only case. The large-loss
  threshold (5% of the animal's value) is a placeholder for each
  producer's own tolerance.

## Next steps

- Score the logged forecasts once their outcomes are published (from January
  2027), following `docs/forecast_protocol.md`.
- Add more climate locations and rainfall anomalies.
- Replace the assumed live weight and published budgets with real farm figures.
- Build a distribution-focused dashboard.

## How to run

```
pip install -r requirements.txt
$env:SILO_EMAIL="your-email@example.com"
python src/ingest/silo.py
python src/load/to_duckdb.py
python src/ingest/mla_indicators.py
python src/load/mla_to_duckdb.py
python src/ingest/mla_heavy_steer.py
python src/load/mla_heavy_steer_to_duckdb.py
python src/ingest/mla_market_reports.py
python src/load/mla_market_to_duckdb.py
python src/ingest/rba_fx.py
python src/load/rba_to_duckdb.py
python src/transform/build_weekly.py
python src/checks/validate_pipeline.py
python src/model/baseline_vs_climate.py
python src/model/rolling_evaluation_fx.py
python src/simulation/sell_or_wait.py
python src/simulation/sell_or_wait_compare.py
python src/simulation/year_end_windows.py
python -m pytest tests
```

Once a week, with a clean git tree and fresh data:

```
python src/forecast/make_forecasts.py
git add forecasts/forecast_log.csv
git commit -m "Log forecasts for the week of ..."
```
