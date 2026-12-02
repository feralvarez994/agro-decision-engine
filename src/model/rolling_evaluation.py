"""Evaluate the forecasting models on many test periods, not just one.

The first experiment used a single split (test: 2018-2026), so its result
could be luck. Here each year from FIRST_TEST_YEAR onwards becomes a test
period: the models are trained only on the years before it (with an 8-week
gap) and tested on that year. We then count in how many years each model
beats the naive baseline.

This reuses the data preparation and training functions from
baseline_vs_climate.py, which lives in the same folder.
"""

import sys
from pathlib import Path

import duckdb
import pandas as pd

# The shared model code lives in src/forecast/live_model.py.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "forecast"))
from baseline_vs_climate import (  # noqa: E402
    DB_PATH, HOLDOUT_START, evaluate, targets_known_before,
)
from live_model import HORIZON_WEEKS, build_dataset  # noqa: E402

FIRST_TEST_YEAR = 2012
MIN_TEST_WEEKS = 20  # skip years with too few test weeks to be meaningful


def main():
    """Run one train/test experiment per year and print the comparison."""
    con = duckdb.connect(str(DB_PATH), read_only=True)
    data = build_dataset(con)

    base_features = ["price_now", "price_change_4w", "week_of_year"]
    climate_features = [
        c for c in data.columns if c.startswith(("rain_", "max_temp_"))
    ]

    rows = []
    # Stop before the 2024-2026 period (see HOLDOUT_START).
    for year in range(FIRST_TEST_YEAR, HOLDOUT_START.year):
        test_start = pd.Timestamp(f"{year}-01-01")
        test_end = pd.Timestamp(f"{year + 1}-01-01")

        # Train only on the past, leaving an 8-week gap: each training target
        # looks 8 weeks ahead and must not reach into the test year.
        train = data[data.index < test_start - pd.Timedelta(weeks=HORIZON_WEEKS)]
        test = data[(data.index >= test_start) & (data.index < test_end)]
        test = targets_known_before(test, HOLDOUT_START)
        if len(test) < MIN_TEST_WEEKS:
            continue

        # Baseline: the price in 8 weeks equals today's price.
        baseline = (test["price_now"] - test["target_price"]).abs().mean()
        no_climate = evaluate("no climate", base_features, train, test)
        with_climate = evaluate(
            "with climate", base_features + climate_features, train, test
        )
        rows.append({
            "test_year": year,
            "test_weeks": len(test),
            "baseline": baseline,
            "no_climate": no_climate["mae_c_per_kg"],
            "with_climate": with_climate["mae_c_per_kg"],
        })

    results = pd.DataFrame(rows)
    print("MAE in c/kg for each test year (lower is better):\n")
    print(results.round(1).to_string(index=False))

    n = len(results)
    print(f"\nAverage MAE: baseline {results['baseline'].mean():.1f}, "
          f"no climate {results['no_climate'].mean():.1f}, "
          f"with climate {results['with_climate'].mean():.1f}")
    print(f"Years where the model WITHOUT climate beats the baseline: "
          f"{(results['no_climate'] < results['baseline']).sum()} of {n}")
    print(f"Years where the model WITH climate beats the baseline: "
          f"{(results['with_climate'] < results['baseline']).sum()} of {n}")
    print(f"Years where climate improves on the model without it: "
          f"{(results['with_climate'] < results['no_climate']).sum()} of {n}")


if __name__ == "__main__":
    main()