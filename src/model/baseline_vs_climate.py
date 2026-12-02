"""Does climate help forecast the EYCI price 8 weeks ahead?

We compare three forecasts on data the models never saw:
1. Baseline: the price in 8 weeks equals today's price.
2. Model without climate: price level, recent price change, time of year.
3. Model with climate: the same plus rainfall and temperature features.

The gap between models 2 and 3 is the contribution of the climate data.
"""

from pathlib import Path

import duckdb
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

DB_PATH = Path("data/agro.duckdb")
HORIZON_WEEKS = 8                        # how far ahead we forecast
# Shallow trees and a low learning rate limit overfitting, which is a real
# risk with only about 1,000 training weeks. config/forecast_model.json must
# use the same values (checked by tests/test_forecasts.py).
MODEL_PARAMS = {"max_depth": 3, "learning_rate": 0.05, "max_iter": 200, "random_state": 42}
TEST_START = pd.Timestamp("2018-01-01")  # everything from here is test data

# Forecasts whose outcome is published on or after this date belong to the
# 2024-2026 period. It was meant as a holdout, but it was already seen while
# the models were being designed (2026-12-01/02), so it is not out-of-sample.
# Exploratory experiments stop before it, so it is not looked at again; only
# rolling_evaluation_fx.py reports it, labelled as seen during development.
HOLDOUT_START = pd.Timestamp("2024-01-01")


def target_known_on(weeks):
    """Return the day each forecast's outcome is known.

    The target of the forecast made in week t is the price of week t + 8,
    which is complete on the Sunday that ends that week.

    Args:
        weeks: The Mondays that index the modelling table.
    """
    return weeks + pd.Timedelta(weeks=HORIZON_WEEKS, days=6)


def targets_known_before(data, cutoff):
    """Keep only the rows whose outcome is known before `cutoff`."""
    return data[target_known_on(data.index) < cutoff]


def load_prices(con):
    """Return one price per week on a complete weekly calendar.

    We keep only complete weeks (7 days of price). The calendar is completed
    with empty rows for missing weeks, so that shifting N rows always means
    N real weeks. We never fill those empty rows with invented prices.
    """
    prices = con.execute("""
        SELECT week_start, eyci_price
        FROM weekly_price
        WHERE price_days = 7
        ORDER BY week_start
    """).df()
    prices["week_start"] = pd.to_datetime(prices["week_start"])
    prices = prices.set_index("week_start")
    full_index = pd.date_range(prices.index.min(), prices.index.max(), freq="W-MON")
    return prices.reindex(full_index)


def load_climate_features(con):
    """Build rolling rainfall and temperature features for each location.

    A rolling sum over 12 weeks means "total rain in the last 12 weeks",
    a way to capture how wet or dry the recent season has been.
    """
    climate = con.execute("""
        SELECT location, week_start, rain_mm, avg_max_temp
        FROM weekly_climate
    """).df()
    climate["week_start"] = pd.to_datetime(climate["week_start"])

    frames = []
    for location, group in climate.groupby("location"):
        group = group.sort_values("week_start").set_index("week_start")
        features = pd.DataFrame(index=group.index)
        features[f"rain_4w_{location}"] = group["rain_mm"].rolling(4).sum()
        features[f"rain_12w_{location}"] = group["rain_mm"].rolling(12).sum()
        features[f"rain_26w_{location}"] = group["rain_mm"].rolling(26).sum()
        features[f"max_temp_8w_{location}"] = group["avg_max_temp"].rolling(8).mean()
        frames.append(features)
    return pd.concat(frames, axis=1)


def build_dataset(con, keep_unknown_targets=False):
    """Combine prices and climate into one table with the forecast target.

    The target is the price HORIZON_WEEKS ahead. Each feature only uses
    information available at the time of the forecast.

    Args:
        keep_unknown_targets: Also keep the latest weeks, whose target is not
            known yet. They cannot be used for training or evaluation, but
            they are the weeks a live forecast is made for.
    """
    prices = load_prices(con)
    data = pd.DataFrame(index=prices.index)
    data["price_now"] = prices["eyci_price"]
    data["price_change_4w"] = data["price_now"] / data["price_now"].shift(4) - 1
    data["week_of_year"] = data.index.isocalendar().week.astype(int)
    data["target_price"] = data["price_now"].shift(-HORIZON_WEEKS)
    data["target_change"] = data["target_price"] / data["price_now"] - 1
    data = data.join(load_climate_features(con))
    # Keep only rows where the price, its recent change and the target exist.
    required = ["price_now", "price_change_4w"]
    if not keep_unknown_targets:
        required.append("target_price")
    return data.dropna(subset=required)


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
    model = HistGradientBoostingRegressor(**MODEL_PARAMS)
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