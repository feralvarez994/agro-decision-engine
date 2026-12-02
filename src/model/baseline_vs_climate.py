"""Does climate help forecast the EYCI price 8 weeks ahead?

We compare three forecasts on data the models never saw:
1. Baseline: the price in 8 weeks equals today's price.
2. Model without climate: price level, recent price change, time of year.
3. Model with climate: the same plus rainfall and temperature features.

The gap between models 2 and 3 is the contribution of the climate data.
"""

import sys
from pathlib import Path

import duckdb
import pandas as pd

# The shared model code lives in src/forecast/live_model.py.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "forecast"))
from live_model import (  # noqa: E402
    HORIZON_WEEKS, build_dataset, make_model, target_known_on,
)

DB_PATH = Path("data/agro.duckdb")
TEST_START = pd.Timestamp("2018-01-01")  # everything from here is test data

# Forecasts whose outcome is published on or after this date belong to the
# 2024-2026 period. It was meant as a holdout, but it was already seen while
# the models were being designed (2026-12-01/02), so it is not out-of-sample.
# Exploratory experiments stop before it, so it is not looked at again; only
# rolling_evaluation_fx.py reports it, labelled as seen during development.
HOLDOUT_START = pd.Timestamp("2024-01-01")


def targets_known_before(data, cutoff):
    """Keep only the rows whose outcome is known before `cutoff`."""
    return data[target_known_on(data.index) < cutoff]


def evaluate(name, features, train, test):
    """Train a model on the train set and return its error on the test set.

    The model predicts the percentage change in price, which we convert
    back into a price to measure the error in c/kg.

    Args:
        name: A label for the results table.
        features: The list of column names the model may use.
        train: Training rows (the past).
        test: Test rows (the future the model has never seen).
    """
    model = make_model()
    model.fit(train[features], train["target_change"])
    predicted_price = test["price_now"] * (1 + model.predict(test[features]))
    mae = (predicted_price - test["target_price"]).abs().mean()
    return {"model": name, "mae_c_per_kg": mae}


def main():
    """Run the experiment and print the comparison table."""
    con = duckdb.connect(str(DB_PATH), read_only=True)
    data = build_dataset(con)

    # Leave a gap of HORIZON_WEEKS between train and test: each training
    # target looks 8 weeks ahead and must not reach into the test period.
    train_end = TEST_START - pd.Timedelta(weeks=HORIZON_WEEKS)
    train = data[data.index < train_end]
    test = targets_known_before(data[data.index >= TEST_START], HOLDOUT_START)
    print(f"Train weeks: {len(train)}  |  Test weeks: {len(test)}")
    print(f"Test period: {test.index.min().date()} to {test.index.max().date()}\n")

    base_features = ["price_now", "price_change_4w", "week_of_year"]
    climate_features = [
        c for c in data.columns if c.startswith(("rain_", "max_temp_"))
    ]

    # Model 1: the baseline, with no learning at all.
    baseline_mae = (test["price_now"] - test["target_price"]).abs().mean()
    results = [{"model": "1. Baseline (price stays the same)",
                "mae_c_per_kg": baseline_mae}]
    results.append(evaluate("2. Model without climate", base_features, train, test))
    results.append(
        evaluate("3. Model with climate", base_features + climate_features, train, test)
    )

    table = pd.DataFrame(results)
    table["vs_baseline_pct"] = (table["mae_c_per_kg"] / baseline_mae - 1) * 100
    print(table.round(1).to_string(index=False))
    print("\nNegative vs_baseline_pct = better than the baseline.")


if __name__ == "__main__":
    main()