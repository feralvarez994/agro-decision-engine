"""Load the National Heavy Steer Indicator into DuckDB, check it and compare it with the EYCI.

The heavy steer indicator is quoted in c/kg of LIVE weight and covers grown
steers bought by processors, so it fits the simulated animal (about 480 kg
live) better than the EYCI, which is a young-cattle indicator in c/kg of
carcass weight. The data go into their own table (raw_mla_heavy_steer_daily)
so they never mix with the EYCI tables.

The script prints data checks, and compares the distribution of 8-week price
changes of both indicators, which is what the simulation uses.
"""

import sys
from pathlib import Path

import duckdb
import pandas as pd

from mla_to_duckdb import DB_PATH, load_indicator

# The history start and the horizon are defined once, in the live model.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "forecast"))
from live_model import HISTORY_START, HORIZON_WEEKS  # noqa: E402

HEAVY_STEER_ID = 4


def weekly_prices(daily, value_column):
    """Return one price per week on a complete weekly calendar.

    Each week takes the value on its latest day. Only complete weeks (7 days
    of data) are kept; missing weeks stay empty (NaN) and are never filled, so
    shifting N rows always means N real weeks.

    Args:
        daily: A DataFrame with calendar_date and the value column.
        value_column: Name of the column holding the price.

    Returns:
        A Series indexed by the Monday of each week.
    """
    daily = daily.sort_values("calendar_date").copy()
    # Weeks ending on Sunday, so each period starts on a Monday.
    daily["week_start"] = daily["calendar_date"].dt.to_period("W-SUN").dt.start_time
    grouped = daily.groupby("week_start")
    weekly = pd.DataFrame({
        "price": grouped[value_column].last(),
        "days": grouped.size(),
    })
    weekly = weekly[weekly["days"] == 7]["price"]
    full_index = pd.date_range(weekly.index.min(), weekly.index.max(), freq="W-MON")
    return weekly.reindex(full_index)


def changes(weekly):
    """Return the percentage change over HORIZON_WEEKS, from HISTORY_START on."""
    result = weekly.shift(-HORIZON_WEEKS) / weekly - 1
    return result[result.index >= HISTORY_START].dropna()


def describe_changes(label, series):
    """Print the percentiles of a series of price changes."""
    print(f"  {label}: {len(series)} windows | 10th pct {series.quantile(0.10):+.1%} | "
          f"median {series.median():+.1%} | 90th pct {series.quantile(0.90):+.1%} | "
          f"std {series.std():.1%}")


def main():
    """Load the heavy steer data, print the checks and the comparison."""
    heavy = load_indicator(HEAVY_STEER_ID)
    heavy["indicator_value"] = pd.to_numeric(heavy["indicator_value"], errors="coerce")

    con = duckdb.connect(str(DB_PATH))
    con.register("heavy_df", heavy)
    # CREATE OR REPLACE lets us re-run without duplicating rows.
    con.execute("CREATE OR REPLACE TABLE raw_mla_heavy_steer_daily AS SELECT * FROM heavy_df")

    # --- Data checks ---
    print("=== Heavy steer indicator: data checks ===")
    first, last = heavy["calendar_date"].min(), heavy["calendar_date"].max()
    expected = (last - first).days + 1
    print(f"Rows: {len(heavy)} | from {first.date()} to {last.date()} | "
          f"calendar days {expected} | missing days {expected - len(heavy)}")
    print(f"Units: {heavy['indicator_units'].unique().tolist()}")
    print(f"Empty values: {int(heavy['indicator_value'].isna().sum())} | "
          f"values <= 0: {int((heavy['indicator_value'] <= 0).sum())}")
    low = heavy.loc[heavy["indicator_value"].idxmin()]
    high = heavy.loc[heavy["indicator_value"].idxmax()]
    print(f"Lowest:  {low['indicator_value']:.1f} c/kg lwt on {low['calendar_date'].date()}")
    print(f"Highest: {high['indicator_value']:.1f} c/kg lwt on {high['calendar_date'].date()}")

    # On which weekdays does the value repeat the previous day's value?
    ordered = heavy.sort_values("calendar_date")
    repeated = ordered["indicator_value"] == ordered["indicator_value"].shift(1)
    by_weekday = repeated.groupby(ordered["calendar_date"].dt.day_name()).mean() * 100
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    print("\nPercentage of days with the same value as the previous day, by weekday:")
    print(by_weekday.reindex(order).round(1).to_string())

    # --- Comparison with the EYCI ---
    eyci = con.execute("""
        SELECT CAST(calendar_date AS TIMESTAMP) AS calendar_date, indicator_value
        FROM raw_mla_indicator_daily ORDER BY calendar_date
    """).df()
    weekly_heavy = weekly_prices(heavy, "indicator_value")
    weekly_eyci = weekly_prices(eyci, "indicator_value")
    print(f"\nComplete weeks: heavy steer {weekly_heavy.notna().sum()}, "
          f"EYCI {weekly_eyci.notna().sum()}")
    print(f"Latest heavy steer price: {weekly_heavy.dropna().iloc[-1]:.1f} c/kg lwt "
          f"(week of {weekly_heavy.dropna().index[-1].date()})")

    print(f"\n=== {HORIZON_WEEKS}-week price changes since {HISTORY_START} ===")
    heavy_changes = changes(weekly_heavy)
    eyci_changes = changes(weekly_eyci)
    describe_changes("Heavy steer", heavy_changes)
    describe_changes("EYCI       ", eyci_changes)
    both = pd.concat([heavy_changes, eyci_changes], axis=1, keys=["heavy", "eyci"]).dropna()
    print(f"  Correlation of the two series of changes: {both['heavy'].corr(both['eyci']):.2f}")

    # The same comparison by period, to see whether the regimes differ.
    # The last period has no end date, so it keeps every new year of data.
    print("\nStandard deviation and median of the changes, by period:")
    for start, end in [(HISTORY_START, "2015-12-31"), ("2016-01-01", "2020-12-31"),
                       ("2021-01-01", None)]:
        h = heavy_changes[start:end]
        e = eyci_changes[start:end]
        last_year = end[:4] if end else str(h.index.max().year)
        print(f"  {start[:4]}-{last_year}: heavy std {h.std():.1%}, median {h.median():+.1%} | "
              f"EYCI std {e.std():.1%}, median {e.median():+.1%}")


if __name__ == "__main__":
    main()