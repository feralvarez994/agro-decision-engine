"""Run data quality checks on the raw SILO table stored in DuckDB.

The goal is to look at the data before modelling it: which source codes
appear, whether recent days are real estimates or long-term averages, and
whether the extreme values look plausible.
"""

from pathlib import Path

import duckdb

DB_PATH = Path("data/agro.duckdb")


def show(con, title, sql):
    """Run a SQL query and print the result under a title.

    Args:
        con: An open DuckDB connection.
        title: A heading printed above the result.
        sql: The SQL query to run.
    """
    print(f"\n=== {title} ===")
    print(con.execute(sql).df().to_string(index=False))


def main():
    """Run all the checks against the raw_silo_daily table."""
    # read_only=True guarantees these checks can never change the data.
    con = duckdb.connect(str(DB_PATH), read_only=True)

    # Check 1: how many days come from each source code, per location.
    # GROUP BY collapses the rows into one row per (location, code) pair
    # and COUNT(*) counts how many days fall in each group.
    show(con, "Rain source codes by location", """
        SELECT location, daily_rain_source AS source_code, COUNT(*) AS days
        FROM raw_silo_daily
        GROUP BY location, daily_rain_source
        ORDER BY location, days DESC
    """)

    # Check 2: the same for max temperature, but only for the last 30 days.
    # The subquery finds the latest date in the table, and we keep only the
    # rows within 30 days of it. This reveals whether recent days are still
    # being filled with long-term averages (code 75).
    show(con, "Max temp source codes in the last 30 days", """
        SELECT location, max_temp_source AS source_code, COUNT(*) AS days
        FROM raw_silo_daily
        WHERE date >= (SELECT MAX(date) FROM raw_silo_daily) - INTERVAL 30 DAY
        GROUP BY location, max_temp_source
        ORDER BY location, days DESC
    """)

    # Check 3: the five hottest days per location, to inspect extreme values.
    # ROW_NUMBER() is a window function: it numbers the rows inside each
    # location (PARTITION BY) from hottest to coolest (ORDER BY ... DESC).
    # We then keep only the rows numbered 1 to 5.
    show(con, "Five hottest days per location", """
        SELECT location, date, max_temp, max_temp_source
        FROM (
            SELECT *,
                   ROW_NUMBER() OVER (
                       PARTITION BY location ORDER BY max_temp DESC
                   ) AS rn
            FROM raw_silo_daily
        )
        WHERE rn <= 5
        ORDER BY location, rn
    """)

    # Check 4: list every day where any variable used a long-term average
    # (code 75). We look at the whole history, newest first, to see whether
    # the problem is only the latest day or something more frequent.
    show(con, "Days using long-term averages (code 75)", """
        SELECT location, date, daily_rain_source, max_temp_source, min_temp_source
        FROM raw_silo_daily
        WHERE daily_rain_source = 75
           OR max_temp_source = 75
           OR min_temp_source = 75
        ORDER BY date DESC
        LIMIT 20
    """)


# This block must stay at the very end of the file: it runs main() only
# when you execute the file directly.
if __name__ == "__main__":
    main()