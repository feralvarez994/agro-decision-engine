"""Diagnose the heavy steer 8-week windows lost to the year-end break.

The simulation only uses complete weeks (7 days of price), so every 8-week
window that starts or ends in the Christmas or New Year week is lost. This
script rebuilds those windows from the last published day of each
incomplete week (the "recoverable" windows) and asks whether they behave
like the rest, to judge whether losing them makes the price band too narrow.

It also finds holiday values that jump more than JUMP_THRESHOLD from the
previous published day (thin trade on a public holiday), because a single
such value can dominate the volatility of the few recoverable windows.

Read-only: it opens the database read-only and prints a report. The README
(Limitations) quotes its figures; tests/test_simulation.py checks them.
"""

import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "forecast"))
from live_model import HISTORY_START, HORIZON_WEEKS, load_heavy_steer_weekly  # noqa: E402
from sell_or_wait import PUBLISHED_AS_OF, prices_as_of  # noqa: E402

DB_PATH = Path("data/agro.duckdb")
JUMP_THRESHOLD = 0.10   # a last-day move larger than this is treated as a holiday outlier


def weekly_any_day(con):
    """Return one row per calendar week: the price of its last published day,
    how many days were published, and that last day. Incomplete weeks are
    kept (unlike load_heavy_steer_weekly)."""
    df = con.execute("""
        SELECT CAST(date_trunc('week', calendar_date) AS DATE) AS week_start,
               arg_max(indicator_value, calendar_date) AS price,
               COUNT(*) AS n_days,
               max(calendar_date) AS last_day
        FROM raw_mla_heavy_steer_daily
        GROUP BY week_start
        ORDER BY week_start
    """).df()
    df["week_start"] = pd.to_datetime(df["week_start"])
    df["last_day"] = pd.to_datetime(df["last_day"])
    full = pd.date_range(df["week_start"].min(), df["week_start"].max(), freq="W-MON")
    return df.set_index("week_start").reindex(full)


def window_changes(prices):
    """Return the HORIZON_WEEKS change for every start week from HISTORY_START on."""
    changes = prices.shift(-HORIZON_WEEKS) / prices - 1
    return changes[changes.index >= HISTORY_START].dropna()


def holiday_outliers(con, weeks):
    """Return the incomplete weeks (since HISTORY_START) whose last published
    day moves more than JUMP_THRESHOLD from the previous published day, as a
    Series of that move indexed by week."""
    daily = con.execute(
        "SELECT calendar_date, indicator_value FROM raw_mla_heavy_steer_daily ORDER BY 1").df()
    daily = daily.set_index(pd.to_datetime(daily["calendar_date"]))["indicator_value"]
    incomplete = weeks[(weeks["n_days"] < 7) & (weeks.index >= HISTORY_START)]
    jumps = {}
    for week, row in incomplete.iterrows():
        before = daily[daily.index < row["last_day"]]
        jumps[week] = daily[row["last_day"]] / before.iloc[-1] - 1
    jumps = pd.Series(jumps, dtype=float)
    return jumps[jumps.abs() > JUMP_THRESHOLD]


def summary(con, as_of=PUBLISHED_AS_OF):
    """Return the figures of the diagnostic as a dict, with the weeks up to
    `as_of` (the published week by default; "latest" for all data)."""
    weeks = prices_as_of(weekly_any_day(con), as_of)
    # Weeks after the last complete one are still in progress, not cut by the
    # year-end break: leave them out, or the current week counts as "lost".
    weeks = weeks[weeks.index <= weeks.index[weeks["n_days"] == 7].max()]
    complete = window_changes(prices_as_of(load_heavy_steer_weekly(con), as_of))
    rebuilt = window_changes(weeks["price"])
    recoverable = rebuilt[~rebuilt.index.isin(complete.index)]

    outliers = holiday_outliers(con, weeks)
    end_weeks = recoverable.index + pd.Timedelta(weeks=HORIZON_WEEKS)
    uses_outlier = recoverable.index.isin(outliers.index) | end_weeks.isin(outliers.index)
    clean = recoverable[~uses_outlier]
    return {
        "windows_possible": len(rebuilt),
        "windows_complete": len(complete),
        "windows_lost": len(rebuilt) - len(complete),
        "sd_complete": complete.std(),
        "sd_recoverable": recoverable.std(),
        "sd_recoverable_clean": clean.std(),
        "n_recoverable_clean": len(clean),
        "outlier_days": [weeks.loc[w, "last_day"].date() for w in outliers.index],
        "outlier_jumps": outliers.to_list(),
        "windows_using_outliers": int(uses_outlier.sum()),
    }


def main():
    """Print the diagnostic."""
    con = duckdb.connect(str(DB_PATH), read_only=True)
    r = summary(con)
    print(f"Heavy steer {HORIZON_WEEKS}-week windows since {HISTORY_START}: "
          f"{r['windows_possible']} with a price at both ends (any published day), "
          f"{r['windows_complete']} with complete weeks; {r['windows_lost']} lost to the "
          f"year-end break.")
    print(f"Standard deviation of the {HORIZON_WEEKS}-week change:")
    print(f"  complete windows:                 {r['sd_complete']:.1%}")
    print(f"  recoverable windows, all:         {r['sd_recoverable']:.1%}")
    print(f"  recoverable, without outliers:    {r['sd_recoverable_clean']:.1%} "
          f"(n={r['n_recoverable_clean']})")
    print(f"Holiday outliers (last day moves more than {JUMP_THRESHOLD:.0%}), used by "
          f"{r['windows_using_outliers']} recoverable windows:")
    for day, jump in zip(r["outlier_days"], r["outlier_jumps"]):
        print(f"  {day}: {jump:+.1%}")


if __name__ == "__main__":
    main()
