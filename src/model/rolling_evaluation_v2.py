"""Re-run the rolling-year evaluation after fixing two weaknesses.

The pipeline validation found two things that could distort the earlier
results:

1. Timing of the US market series. The 90CL series is dated on Thursday
   until 2011, on Wednesday in 2012-2016 and on Friday since 2017. Taking
   "the latest value up to Thursday" meant a fresh value in the early years
   and a one-week-old value in the later ones. Here every series uses the
   same rule: the latest value dated on or before the Sunday before the
   forecast week, which gives a similar lag in every period.

2. Price level. The earlier models used the price level as a feature, and
   tree-based models cannot extrapolate beyond the range seen in training
   (the price rose from about 220 to 1,190 c/kg). The "relative" variants
   use only relative measures: the 4-week change and the distance to the
   52-week average.

Variant names: L = with price level, R = relative features only;
clim = rainfall and temperature, mkt = US market prices.
"""

import duckdb
import pandas as pd

from baseline_vs_climate import (
    DB_PATH, HOLDOUT_START, HORIZON_WEEKS, build_dataset, evaluate, load_prices,
    targets_known_before,
)
from rolling_evaluation_market import FIRST_TEST_YEAR, MARKET_SERIES, MIN_TEST_WEEKS


def load_series(con, table, indicator_name):
    """Return the observations of one price series, oldest first.

    Values that are zero or negative are not real prices, so they are
    dropped instead of distorting the percentage changes.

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
        f"WHERE indicator_name = ? AND indicator_value > 0 ORDER BY obs_date",
        [indicator_name],
    ).df()
    df["obs_date"] = pd.to_datetime(df["obs_date"]).astype("datetime64[ns]")
    return df


def market_features(con, first_week, last_week):
    """Build weekly features from the US price series with a uniform lag.

    For each week, the latest observation dated on or before the Sunday
    before that week is used (as long as it is at most 10 days old).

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
        observations = load_series(con, table, name)

        calendar = pd.DataFrame({"week_start": weeks})
        calendar["reference_date"] = (
            calendar["week_start"] - pd.Timedelta(days=1)
        ).astype("datetime64[ns]")

        # merge_asof matches each reference date with the latest observation
        # on or before it ("backward").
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
        features[f"{prefix}_vs_52w"] = (
            price / price.rolling(52, min_periods=40).mean() - 1
        )
        frames.append(features)
    return pd.concat(frames, axis=1)


def main():
    """Run one train/test experiment per year with seven model variants."""
    con = duckdb.connect(str(DB_PATH), read_only=True)

    # The validation flagged 6 non-positive values in the US cattle table.
    # Show them, so we know which series they belong to.
    bad = con.execute("""
        SELECT indicator_name, indicator_date, indicator_value
        FROM raw_mla_us_cattle WHERE indicator_value <= 0 ORDER BY indicator_date
    """).df()
    print("Non-positive values in raw_mla_us_cattle (dropped before modelling):")
    print(bad.to_string(index=False) if len(bad) else "  none")

    data = build_dataset(con)
    data = data.join(market_features(con, data.index.min(), data.index.max()))

    # Distance of the price to its 52-week average, computed on the complete
    # weekly calendar so that 52 rows really are 52 weeks.
    prices = load_prices(con)["eyci_price"]
    data["price_vs_52w"] = (
        prices / prices.rolling(52, min_periods=40).mean() - 1
    ).reindex(data.index)

    level = ["price_now", "price_change_4w", "week_of_year"]
    relative = ["price_change_4w", "price_vs_52w", "week_of_year"]
    climate = [c for c in data.columns if c.startswith(("rain_", "max_temp_"))]
    market = [c for c in data.columns if c.startswith(("cme_feeder_", "beef_90cl_"))]

    variants = {
        "L_base": level,
        "L_clim": level + climate,
        "L_mkt": level + market,
        "R_base": relative,
        "R_clim": relative + climate,
        "R_mkt": relative + market,
        "R_clim_mkt": relative + climate + market,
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
            "year": year,
            "baseline": (test["price_now"] - test["target_price"]).abs().mean(),
        }
        for label, columns in variants.items():
            row[label] = evaluate(label, columns, train, test)["mae_c_per_kg"]
        rows.append(row)

    results = pd.DataFrame(rows)
    print("\nMAE in c/kg for each test year (lower is better):\n")
    print(results.round(1).to_string(index=False))

    print("\nAverage MAE and years better than the baseline:")
    print(f"  {'baseline':12s} {results['baseline'].mean():6.1f}")
    for label in variants:
        wins = (results[label] < results["baseline"]).sum()
        print(f"  {label:12s} {results[label].mean():6.1f}   {wins:2d} of {len(results)}")


if __name__ == "__main__":
    main()