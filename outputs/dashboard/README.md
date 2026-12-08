# Dashboard tables (Power BI)

Written by `python src/export/dashboard_tables.py`, from the project root.
By default every table shows the published analysis, fixed at the week of
23 November 2026 (`PUBLISHED_AS_OF` in `src/simulation/sell_or_wait.py`), so
it matches the README and the case-study page. `--as-of latest` uses the
newest complete week, and `--as-of YYYY-MM-DD` any week. The copy of the
forecast log is always the whole log, which updates weekly.
The CSV files are generated, not versioned (see `.gitignore`): run the script
after the weekly flow to refresh them. Every figure comes from the functions
that `src/simulation/sell_or_wait.py` prints and `src/forecast/make_forecasts.py`
logs, so the dashboard and those scripts always agree.

**Only derived data.** No daily or weekly MLA price series and no head counts
are written. The one MLA value the figures are built on, the latest weekly
heavy steer price (`price_now`), is included because a band or a margin cannot
be read without it. Source: Meat & Livestock Australia (NLRS). Reproduced
courtesy of Meat & Livestock Australia Limited - www.mla.com.au

**Schemas are fixed.** `SCHEMAS` in the script lists the columns and types,
and `tests/test_dashboard_tables.py` fails if a table, this dictionary or the
schema changes without the others. Dates are ISO text (`YYYY-MM-DD`); shares
and price changes are fractions (0.05 = 5%); money is A$ per animal; prices
are c/kg live weight.

All the figures depend on the assumptions in the main README (480 kg live
weight, the scenarios' gains and costs, interest and mortality). They are not
a recommendation.

## heavy_steer_band.csv

One row: today's 8-week band for the heavy steer price, the same band that
`make_forecasts.py` logs (`live_model.heavy_steer_forecasts`).

| Column | Type | Meaning |
|---|---|---|
| `run_date` | date | Run date the band is computed for: the Monday after the as-of week (today with `--as-of latest`). The band uses the newest week that ended before it. |
| `forecast_week` | date | Monday of the newest complete price week used. |
| `target_week` | date | Week whose price is forecast: `forecast_week` + 8 weeks. |
| `target_known_on` | date | Day the outcome is published (Sunday of the target week). |
| `horizon_weeks` | integer | Weeks ahead (8). |
| `history_windows` | integer | Historical 8-week changes the band is built from (since 2010). |
| `price_now` | number | Price of `forecast_week` (c/kg live weight, MLA). |
| `p05` | number | 5th percentile of the price in 8 weeks: today's price times the historical changes. |
| `p10` | number | 10th percentile. |
| `p25` | number | 25th percentile. |
| `p50` | number | Median; includes the historical upward drift of the price. |
| `p90` | number | 90th percentile. |
| `no_change` | number | Naive forecast: the price stays the same (equals `price_now`). |
| `p50_no_drift` | number | Median with the mean historical change removed (no trend). |

## margin_simulations.csv

One row per simulation: 10,000 per scenario and cost case (40,000 rows). For
histograms and percentiles. The same simulation number uses the same drawn
price change in both cost cases.

| Column | Type | Meaning |
|---|---|---|
| `scenario` | text | `feedlot` or `pasture`. |
| `scenario_label` | text | Name for display (Feedlot ration, Pasture + hay). |
| `cost_case` | text | `full_costs` (gain drawn from its range, feed, interest, mortality; the main case) or `feed_only` (fixed gain, feed only). |
| `cost_case_label` | text | Name for display (Full costs, Feed only). |
| `simulation` | integer | Simulation number, 0 to 9,999. |
| `margin_aud` | number | A$ per animal gained (+) or lost (-) by waiting 8 weeks instead of selling now. |

## decision_summary.csv

One row per scenario and cost case (4 rows): the decision rule and the risk
figures that `sell_or_wait.py` prints.

| Column | Type | Meaning |
|---|---|---|
| `scenario` | text | `feedlot` or `pasture`. |
| `scenario_label` | text | Name for display. |
| `cost_case` | text | `full_costs` or `feed_only`. |
| `cost_case_label` | text | Name for display. |
| `forecast_week` | date | Monday of the price week the simulation starts from. |
| `price_now` | number | Price of that week (c/kg live weight, MLA). |
| `break_even_change` | number | Price change in 8 weeks at which waiting and selling now are equal (fraction). Waiting pays only if the price is expected to change by more. |
| `aud_per_point` | number | A$ per animal of each percentage point of price change. |
| `cost_per_kg_gained` | number | Cost of each kg gained (A$/kg): feed only, or feed plus interest and mortality. |
| `kg_value` | number | What one kg of live weight is worth at today's price (A$/kg). |
| `median` | number | Median margin (A$ per animal). |
| `median_low` | number | Low end of the 90% interval of the median (block bootstrap by year). It is the uncertainty of the median, not the range of outcomes. |
| `median_high` | number | High end of that interval. |
| `mean` | number | Mean margin. |
| `p10` | number | 10th percentile of the margin: 1 in 10 outcomes is worse. |
| `worst_10_mean` | number | Average of the worst 10% of outcomes (expected shortfall). |
| `p90` | number | 90th percentile of the margin. |
| `p_win` | number | Share of simulations where waiting beats selling now. |
| `loss_limit` | number | Loss that counts as large: 5% of the animal's value today (a placeholder for the producer's own tolerance). |
| `p_large_loss` | number | Share of simulations that lose more than `loss_limit`. |

## season_by_week.csv

One row per decision week of the year (1-52): the season stress test of
`sell_or_wait.py` as if the decision were taken that week. A week's season is
the historical windows that started within 2 weeks of it.

**Read with care.** The interval of each week is not corrected for looking at
52 weeks, so some weeks will look "established" by chance. The week-of-year
pattern is exploratory: it comes from 2010-2019 and does not repeat since 2020
(`src/analysis/season_analysis.py`). Only the decision's own week
(`is_decision_week`) was fixed in advance.

| Column | Type | Meaning |
|---|---|---|
| `week` | integer | ISO week of the decision (week 53 counted as 52). |
| `windows` | integer | Historical 8-week windows in that week's season. |
| `typical_windows` | number | Median of `windows` over the 52 weeks. |
| `low_confidence` | true/false | LOW CONFIDENCE mark: `windows` below 80% of `typical_windows` (the year-end break leaves few windows). |
| `season_median_change` | number | Median 8-week price change of the season's windows (fraction). |
| `all_median_change` | number | Median change of all windows (fraction); the same in every row. |
| `difference` | number | `season_median_change` minus `all_median_change`. |
| `difference_low` | number | Low end of the 90% interval of the difference (block bootstrap by year). |
| `difference_high` | number | High end of that interval. |
| `interval_excludes_zero_uncorrected` | true/false | The interval excludes 0. Not corrected for the 52 weeks tested; exploratory. Do not read as an established seasonal effect. |
| `is_decision_week` | true/false | The week of the newest complete price week (today's decision). |

## season_year_week.csv

One row per historical 8-week window the simulation draws from: the same
changes as `sell_or_wait.py` (complete price weeks since 2010: 812 in the
published week, one more for each later week). Windows that start or end in a week cut by the
year-end break are not in the simulation, so they are not here either.
For a year x week heat map, or to see which years make the seasonal
pattern. Only percentage changes: no prices.

| Column | Type | Meaning |
|---|---|---|
| `year` | integer | Calendar year of `window_start`. A Monday in late December can carry ISO week 1. |
| `iso_week` | integer | ISO week of `window_start` (week 53 counted as 52). |
| `window_start` | date | Monday of the week the window starts from. |
| `change_8w` | number | Change of the heavy steer price over the next 8 weeks (fraction): last day of the week 8 weeks later against the last day of the start week. |
| `crosses_year_end` | true/false | The two days of the change fall in different calendar years (the window spans New Year). These windows are complete: the year-end break cuts none of their two weeks. |
| `beats_break_even_feedlot` | true/false | `change_8w` is above today's full-cost break-even of the feedlot scenario (`break_even_change` in `decision_summary.csv`): waiting would have paid, at today's price and costs, on average over the gain range. |
| `beats_break_even_pasture` | true/false | Same for the pasture scenario. |

## forecast_log.csv

An unchanged copy of `forecasts/forecast_log.csv`, the forward forecast log.
Its columns are described in `docs/forecast_protocol.md` (section 2,
"Log columns"). It includes `price_now`, the MLA price of each forecast week.
