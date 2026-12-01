"""Build the weekly modelling table from the raw SILO and MLA tables.

Design decisions, based on the quality checks:
- MLA prices only change Monday to Thursday and repeat until Sunday, so we
  work with weeks, not days.
- Gaps in the MLA series are the year-end break, so we do not fill them.
  The price_days column records how many days of data each week has.
- SILO values with source code 75 (long-term average, not a real estimate)
  are excluded before aggregating.
"""

from pathlib import Path

import duckdb

DB_PATH = Path("data/agro.duckdb")


def main():
    """Create the weekly tables in DuckDB and print a short summary."""
    con = duckdb.connect(str(DB_PATH))

    # One price per week. date_trunc('week', ...) gives the Monday of each
    # week. arg_max(value, date) returns the value on the latest date of the
    # week, which is the Thursday price that repeats until Sunday.
    con.execute("""
        CREATE OR REPLACE TABLE weekly_price AS
        SELECT CAST(date_trunc('week', calendar_date) AS DATE) AS week_start,
               arg_max(indicator_value, calendar_date) AS eyci_price,
               COUNT(*) AS price_days
        FROM raw_mla_indicator_daily
        GROUP BY week_start
    """)

    # Weekly climate per location. Each CASE keeps a value only if its source
    # code is not 75; the aggregate functions ignore the NULLs that CASE
    # returns for excluded days.
    con.execute("""
        CREATE OR REPLACE TABLE weekly_climate AS
        SELECT location,
               CAST(date_trunc('week', date) AS DATE) AS week_start,
               SUM(CASE WHEN daily_rain_source <> 75 THEN daily_rain END) AS rain_mm,
               AVG(CASE WHEN max_temp_source <> 75 THEN max_temp END) AS avg_max_temp,
               AVG(CASE WHEN min_temp_source <> 75 THEN min_temp END) AS avg_min_temp,
               COUNT(*) AS climate_days
        FROM raw_silo_daily
        GROUP BY location, week_start
    """)

    # Join price and climate by week: one row per week and location.
    # The price is for the eastern market, repeated for each location.
    con.execute("""
        CREATE OR REPLACE TABLE weekly_model_table AS
        SELECT c.location,
               c.week_start,
               p.eyci_price,
               p.price_days,
               c.rain_mm,
               c.avg_max_temp,
               c.avg_min_temp,
               c.climate_days
        FROM weekly_climate AS c
        JOIN weekly_price AS p USING (week_start)
        ORDER BY c.location, c.week_start
    """)

    summary = con.execute("""
        SELECT location,
               COUNT(*) AS weeks,
               MIN(week_start) AS first_week,
               MAX(week_start) AS last_week,
               ROUND(MIN(eyci_price), 1) AS min_price,
               ROUND(MAX(eyci_price), 1) AS max_price
        FROM weekly_model_table
        GROUP BY location
        ORDER BY location
    """).df()
    print(summary.to_string(index=False))

    print("\nLast 5 rows of central_qld:")
    sample = con.execute("""
        SELECT * FROM weekly_model_table
        WHERE location = 'central_qld'
        ORDER BY week_start DESC
        LIMIT 5
    """).df()
    print(sample.to_string(index=False))


if __name__ == "__main__":
    main()