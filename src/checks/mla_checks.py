"""Run data quality checks on the raw MLA indicator table in DuckDB.

Two questions drive these checks:
1. Which calendar days are missing from the price series?
2. Does the indicator repeat the previous value on weekends?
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
    """Run all the checks against the raw_mla_indicator_daily table."""
    con = duckdb.connect(str(DB_PATH), read_only=True)

    # Check 1: basic shape of the table. A difference between rows and
    # distinct_dates would mean the same day appears more than once.
    show(con, "Table summary", """
        SELECT COUNT(*) AS rows,
               COUNT(DISTINCT calendar_date) AS distinct_dates,
               MIN(calendar_date) AS first_day,
               MAX(calendar_date) AS last_day,
               SUM(CASE WHEN indicator_value IS NULL THEN 1 ELSE 0 END) AS null_values
        FROM raw_mla_indicator_daily
    """)

    # We need the first and last date to build a complete calendar below.
    first_day, last_day = con.execute("""
        SELECT CAST(MIN(calendar_date) AS DATE), CAST(MAX(calendar_date) AS DATE)
        FROM raw_mla_indicator_daily
    """).fetchone()

    # Check 2: missing days per year. generate_series builds one row per
    # calendar day; the NOT IN filter keeps only the days with no price.
    # The dates come from our own table, so inserting them in the text is safe.
    calendar_sql = f"""
        WITH calendar AS (
            SELECT CAST(d AS DATE) AS day
            FROM generate_series(
                DATE '{first_day}', DATE '{last_day}', INTERVAL 1 DAY
            ) AS t(d)
        ),
        missing AS (
            SELECT day FROM calendar
            WHERE day NOT IN (
                SELECT CAST(calendar_date AS DATE) FROM raw_mla_indicator_daily
            )
        )
    """
    show(con, "Missing days per year", calendar_sql + """
        SELECT year(day) AS year, COUNT(*) AS missing_days
        FROM missing
        GROUP BY year
        ORDER BY year
    """)

    # Check 3: which weekdays are missing? If most missing days are, say,
    # public holidays or Sundays, that explains the gaps.
    show(con, "Missing days by weekday", calendar_sql + """
        SELECT isodow(day) AS weekday_number,
               dayname(day) AS weekday,
               COUNT(*) AS missing_days
        FROM missing
        GROUP BY weekday_number, weekday
        ORDER BY weekday_number
    """)

    # Check 4: how often does the value equal the previous row's value?
    # LAG() looks at the previous row in date order. If weekends show a very
    # high percentage, the indicator is carried forward from Friday.
    show(con, "Same value as previous row, by weekday", """
        WITH daily AS (
            SELECT CAST(calendar_date AS DATE) AS day,
                   indicator_value,
                   LAG(indicator_value) OVER (ORDER BY calendar_date) AS previous_value
            FROM raw_mla_indicator_daily
        )
        SELECT isodow(day) AS weekday_number,
               dayname(day) AS weekday,
               COUNT(*) AS days,
               ROUND(100.0 * AVG(CASE WHEN indicator_value = previous_value
                                      THEN 1 ELSE 0 END), 1) AS pct_same_as_previous
        FROM daily
        GROUP BY weekday_number, weekday
        ORDER BY weekday_number
    """)


if __name__ == "__main__":
    main()