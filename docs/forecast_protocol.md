# Forecast log: scoring and adoption protocol

Fixed on 2026-12-03, before the first row of `forecasts/forecast_log.csv` was
written. Its purpose is to decide in advance how the logged forecasts will be
scored and what result would change anything, so that the rules cannot be
fitted to the results. `score_forecasts.py` (planned for January 2027) must
implement exactly this.

This file is not part of `config/forecast_model.json` and is not in
`MODEL_FILES`, so editing it never changes a `model_version`. Any change made
after the first row must be added to the changelog at the end, with its date
and reason, and must never be applied to change a verdict already reached.

## 1. What the log is for

The models were designed on 2012-2026 data, so no backtest result is
out-of-sample. The log is the only clean test: every row is written before
its outcome exists, and git dates prove it. It answers three questions:

1. Does any EYCI model beat the naive "price stays the same" forecast?
2. Is the heavy steer band of the sell-or-wait simulation calibrated, that
   is, do outcomes fall below each quantile as often as the quantile says?
3. Does the drift in the band (the historical upward trend of the price)
   help or hurt, compared with no drift and with no change?

## 2. Log columns

| Column | Purpose |
|---|---|
| `run_at` | UTC time of the run. Proves the forecast was made before the outcome. |
| `model_version` | Hash of the series' config section and its MODEL_FILES. Rows are only compared within one version; a new version starts a new evaluation. |
| `git_commit` | Commit of the code that ran. Lets anyone rerun the exact code. |
| `config_sha256` | Hash of the series' config section alone. Tells whether a version change came from the config or from the code. |
| `library_versions` | numpy, pandas and scikit-learn versions. Not hashed; explains a small shift after an upgrade. |
| `series` | `eyci` or `heavy_steer`. |
| `model` | `baseline`, `R_base`, `R_clim_fx` (EYCI); `bootstrap_since_2010`, `no_change` (heavy steer). |
| `forecast_week` | Monday of the newest complete price week used. Rows are identified by series, model, forecast_week and model_version. |
| `target_week` | Week whose price is forecast: forecast_week + 8 weeks. |
| `target_known_on` | Date from which the outcome is published and the row can be scored. |
| `price_now` | Price of the forecast week (c/kg; EYCI carcass weight, heavy steer live weight). |
| `predicted_price` | The point forecast scored for error. For the heavy steer band it is the p50, which includes drift. |
| `p05`, `p10`, `p25`, `p50`, `p90` | Heavy steer band quantiles, scored for calibration. Empty for other rows. |
| `p50_no_drift` | Heavy steer median with the mean historical change removed. Scored like a point forecast, to measure the drift. |
| `train_rows` | Rows used to train (EYCI models) or windows in the band (heavy steer). 0 for naive rows. |
| `data_last_week` | Newest complete week of data at run time. Shows how fresh the inputs were. |

## 3. When a row is scored

- A row is scored only after its `target_known_on` date, with the price of
  `target_week` as defined by the code of its `model_version` (EYCI: the
  weekly table built by `build_weekly.py`; heavy steer: a complete week from
  `live_model.load_heavy_steer_weekly`).
- If the target week has no complete price (for example the year-end
  break), the row is **unscorable**: it is excluded and counted in the report.
  It is never filled.
- Logged values are never edited. A second run in the same week does not
  rewrite a row.

## 4. Sample size and uncertainty

- Weekly forecasts 8 weeks ahead overlap: consecutive errors share most of
  their period. Every interval is computed with a **block bootstrap of
  blocks of 8 consecutive forecast weeks** (2,000 replicates, 90% interval).
  A Diebold-Mariano test with Newey-West lag 7 may be reported alongside.
- **No verdict before 104 scored forecast weeks** (about two years, roughly
  13 independent 8-week periods). Reports before that are labelled
  "interim, not decisive" and change nothing.

## 5. EYCI: scoring and adoption

- Error: `predicted_price - actual` in c/kg. Metric: mean absolute error
  (MAE), each model against `baseline` over the same forecast weeks.
- **Adoption**, checked at 104 scored weeks: a model may be shown to users as
  a forecast only if both hold:
  1. its MAE is at most 0.90 times the baseline MAE (at least 10% better);
  2. the 90% interval of (model MAE - baseline MAE) is entirely below 0.
- **Retirement**: a model that fails either condition at 104 weeks is
  retired and reported as a negative result. It is not tuned and retried on
  the same rows; a changed model gets a new version and starts again.
- Secondary, no adoption consequence: `R_clim_fx` against `R_base` (does
  climate and AUD/USD add anything), and the share of forecasts that get the
  direction of the change right.

## 6. Heavy steer band: calibration and drift

- **Calibration**: for each of p05, p10, p25, p50 and p90, the share of
  outcomes below it, against 5%, 10%, 25%, 50% and 90%, and the share inside
  p10-p90 against 80%.
- **Too narrow**, checked at 104 scored weeks: if the 90% interval of the
  p10-p90 coverage is entirely below 80%, or the interval of the share below
  p10 is entirely above 10%, the band is too narrow. Consequence: the
  sell-or-wait output must say so next to every percentile and the README
  must replace "may be somewhat too narrow" with the measured coverage.
- **Drift**: MAE of `predicted_price` (p50 with drift), of `p50_no_drift` and
  of the `no_change` row. If the 90% interval of (p50 MAE - no_change MAE)
  is entirely above 0, the drift hurts: the sell-or-wait headline must then
  use the no-drift case. Otherwise the drift is kept.
- Pinball (quantile) loss of the band is reported, to compare future band
  variants; it has no consequence on its own.

## 7. What the log cannot answer

- **Season.** There is one late-November decision per year, so the log
  cannot test the seasonal pattern around Christmas within any useful time.
  The sell-or-wait simulation shows it as a stress test instead.
- **Margins.** The log scores prices, not the A$ margin of waiting, which also
  depends on weight gain and costs that the log does not observe.

## Changelog

- 2026-12-03: protocol fixed, before the first logged row.
