# agro-decision-engine

A decision-support prototype for Australian cattle producers. It combines
public climate and market data to ask: how uncertain is the cattle price 8
weeks ahead, and does that uncertainty make waiting worth it?

**Status: version 1.** The data pipeline and the "sell now vs wait" simulation
work end to end. The forecasting models did not beat a naive baseline (see
Results), so the project quantifies price uncertainty instead of predicting a
single price.

## Data sources

- **SILO** (Queensland Government): daily rainfall and minimum/maximum
  temperature on a 5 km grid, 2000-2026, for two locations (central
  Queensland and the Riverina, NSW). Licensed under CC BY 4.0.
  https://www.longpaddock.qld.gov.au/silo/
- **MLA Statistics API** (Meat & Livestock Australia): the Eastern Young
  Cattle Indicator (EYCI), c/kg carcass weight, 2000-2026. The price data
  comes from the National Livestock Reporting Service. Reproduced courtesy of
  Meat & Livestock Australia Limited - www.mla.com.au

## Pipeline

1. `src/ingest/` downloads raw data exactly as received. The MLA download
   works year by year, retries on server errors and resumes after an
   interruption.
2. `src/load/` loads the raw files into a local DuckDB database.
3. `src/checks/` runs data quality checks (see below).
4. `src/transform/build_weekly.py` builds the weekly modelling table.
5. `src/model/baseline_vs_climate.py` runs the forecasting experiment.
6. `src/simulation/sell_or_wait.py` runs the decision simulation.

## Data quality findings

- All SILO gridded values are interpolated estimates, not station readings.
  Days where a variable has source code 75 (long-term average, not a real
  estimate) are excluded. In this download that affected only the most recent
  day.
- The EYCI only changes from Monday to Thursday and repeats from Friday to
  Sunday, so the project works with weekly data (one price per week).
- 185 days are missing from the price series. Most fall in the year-end break
  (roughly 24 December to 5 January), so they are not filled or invented.

## Results

**Forecasting the EYCI 8 weeks ahead.** Gradient boosting models were trained
on data before 2018 and tested on 2018-2026 (with an 8-week gap between the
two periods, to avoid leakage).

| Model | MAE (c/kg) | vs baseline |
|---|---|---|
| Baseline: price stays the same | 56.9 | - |
| Model without climate | 69.0 | +21% |
| Model with climate | 64.2 | +13% |

Neither model beat the baseline. Adding climate features reduced the model's
error by about 5 c/kg, but this comes from a single test period, so it is a
first look and not a conclusion.

**Sell now vs wait 8 weeks.** Because the direction of the price could not be
predicted, the simulation measures how much the price has historically moved
over 8 weeks (changes since 2010) and applies 10,000 random historical changes
to the latest price. Historically the 8-week change ranged from -8.7% to
+12.4% (10th and 90th percentiles).

![Price fan chart](docs/price_fan_chart.png)

![Margin distribution](docs/margin_distribution.png)

The cost figures (carcass weight, weight gain and feed cost) are **illustrative
placeholders, not real farm data**. The probability that waiting beats selling
depends almost entirely on them, so it should not be read as a recommendation.

## Limitations

- Climate comes from only two grid points, while the EYCI reflects the whole
  eastern market.
- The models use climate only. Export demand, US prices, the exchange rate and
  the herd cycle are not included yet.
- Forecasting results come from one train/test split.
- The simulation assumes the future resembles 2010-2026, including the price
  rise during that period. Overlapping 8-week windows are not independent.
- Cost parameters are placeholders.

## Next steps

- Add US beef prices and export data from the MLA API.
- Add more climate locations and rainfall anomalies.
- Evaluate with several test periods.
- Replace the placeholder costs with real farm figures.
- Build a distribution-focused dashboard.

## How to run

```
pip install -r requirements.txt
$env:SILO_EMAIL="your-email@example.com"
python src/ingest/silo.py
python src/load/to_duckdb.py
python src/ingest/mla_indicators.py
python src/load/mla_to_duckdb.py
python src/transform/build_weekly.py
python src/model/baseline_vs_climate.py
python src/simulation/sell_or_wait.py
