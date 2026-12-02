"""Do US market prices improve the 8-week EYCI forecast?

We repeat the rolling-year evaluation (each year from 2012 is a test period,
the models train only on earlier years) with four model versions:
- no climate: price level, recent price change, time of year
- climate: the same plus rainfall and temperature features
- market: the same plus two US market price series
- climate + market: everything

Market series (both weekly, from the MLA API):
- CME Feeder Cattle Index: US price of young cattle, the closest US
  counterpart of the EYCI.
- 90CL Boneless Beef NZ/Australia: US price of imported lean beef, a proxy
  for the export market.

Prices are in US c/lb while the EYCI is in Australian c/kg, so we use only
relative measures (percentage changes and distance to the 52-week average).
The exchange rate is not included.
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
from live_model import BEEF_90CL, HORIZON_WEEKS, build_dataset  # noqa: E402

FIRST_TEST_YEAR = 2012
MIN_TEST_WEEKS = 20  # skip years with too few test weeks to be meaningful

# Prefix for the feature names -> (DuckDB table, series name in that table).
MARKET_SERIES = {
    "cme_feeder": ("raw_mla_us_cattle", "CME Feeder Cattle Index"),
    "beef_90cl": BEEF_90CL,
}


def load_market_series(con, table, indicator_name):
    """Return the observations of one price series, oldest first.

    Args:
        con: An open DuckDB connection.
        table: The raw table to read (a constant from MARKET_SERIES).
        indicator_name: The series name inside that table.

    Returns:
        A DataFrame with the columns obs_date and value.
    """
    df = con.execute(
        f"SELECT CAST(indicator_date AS DATE) AS obs_date, "
        f"indicator_value AS value FROM {table} "
        f"WHERE indicator_name = ? ORDER BY obs_date",
        [indicator_name],
    ).df()
    df["obs_date"] = pd.to_datetime(df["obs_date"]).astype("datetime64[ns]")
    return df


def weekly_market_features(con, first_week, last_week):
    """Build weekly features from the US price series.

    Each week takes the latest observation dated on or before that week's
    Thursday, the day of the EYCI price, so no feature uses information
    published after the forecast moment. Weeks without an observation in the
    previous 10 days stay empty (NaN) and are not filled.

    Args:
        first_week: Monday of the first week of the modelling table.
        last_week: Monday of the last week of the modelling table.

    Returns:
        A DataFrame indexed by week, with three features per series.
    """
    # Start 60 weeks earlier so the 52-week average exists from the first week.
    weeks = pd.date_range(first_week - pd.Timedelta(weeks=60), last_week, freq="W-MON")
    frames = []
    for prefix, (table, name) in MARKET_SERIES.items():
        observations = load_market_series(con, table, name)

        calendar = pd.DataFrame({"week_start": weeks})
        calendar["reference_date"] = (
            calendar["week_start"] + pd.Timedelta(days=3)
        ).astype("datetime64[ns]")

        # merge_asof matches each Thursday with the latest observation on or
        # before it ("backward"), as long as it is at most 10 days old.
        merged = pd.merge_asof(
            calendar,
            observations,
            left_on="reference_date",
            right_on="obs_date",
            direction="backward",
            tolerance=pd.Timedelta(days=10),
        )
        price = merged.set_index("week_start")["value"]

        features = pd.DataFrame(index=weeks)
        features[f"{prefix}_change_4w"] = price / price.shift(4) - 1
        features[f"{prefix}_change_12w"] = price / price.shift(12) - 1
        # Distance to the 52-week average: a level-free "expensive or cheap".
        features[f"{prefix}_vs_52w"] = (
            price / price.rolling(52, min_periods=40).mean() - 1
        )
        frames.append(features)
    return pd.concat(frames, axis=1)


def main():
    """Run one train/test experiment per year with four model versions."""
    con = duckdb.connect(str(DB_PATH), read_only=True)
    data = build_dataset(con)
    market = weekly_market_features(con, data.index.min(), data.index.max())
    data = data.join(market)

    base = ["price_now", "price_change_4w", "week_of_year"]
    climate = [c for c in data.columns if c.startswith(("rain_", "max_temp_"))]
    market_cols = list(market.columns)

    variants = {
        "no_climate": base,
        "climate": base + climate,
        "market": base + market_cols,
        "climate_market": base + climate + market_cols,
    }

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
        row = {
            "test_year": year,
            "baseline": (test["price_now"] - test["target_price"]).abs().mean(),
        }
        for label, columns in variants.items():
            row[label] = evaluate(label, columns, train, test)["mae_c_per_kg"]
        rows.append(row)

    results = pd.DataFrame(rows)
    print("MAE in c/kg for each test year (lower is better):\n")
    print(results.round(1).to_string(index=False))

    n = len(results)
    print("\nAverage MAE:")
    for label in ["baseline"] + list(variants):
        print(f"  {label:15s} {results[label].mean():6.1f}")

    print(f"\nYears where each model beats the baseline (of {n}):")
    for label in variants:
        wins = (results[label] < results["baseline"]).sum()
        print(f"  {label:15s} {wins}")

    print(f"\nYears where market features improve on the model without them (of {n}):")
    print(f"  market vs no_climate:         "
          f"{(results['market'] < results['no_climate']).sum()}")
    print(f"  climate_market vs climate:    "
          f"{(results['climate_market'] < results['climate']).sum()}")


if __name__ == "__main__":
    main()