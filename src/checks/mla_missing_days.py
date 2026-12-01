"""List the calendar days missing from the MLA indicator series.

The quality checks showed 185 missing days. Here we look at the actual
dates, to see whether they follow a pattern such as public holidays.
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
    """Print the missing dates since 2024 and the most repeated calendar dates."""
    con = duckdb.connect(str(DB_PATH), read_only=True)

    first_day, last_day = con.execute("""
        SELECT CAST(MIN(calendar_date) AS DATE), CAST(MAX(calendar_date) AS DATE)
        FROM raw_mla_indicator_daily
    """).fetchone()

    # Build a full calendar between the first and last date, then keep the
    # days that have no row in the price table. The dates come from our own
    # table, so inserting them in the text is safe.
    missing_cte = f"""
        WITH calendar AS (
            SELECT CAST(d AS DATE) AS cal_day
            FROM generate_series(
                DATE '{first_day}', DATE '{last_day}', INTERVAL 1 DAY
            ) AS t(d)
        ),
        missing AS (
            SELECT cal_day FROM calendar
            WHERE cal_day NOT IN (
                SELECT CAST(calendar_date AS DATE) FROM raw_mla_indicator_daily
            )
        )
    """

    # Check 1: every missing date since 2024, with its weekday.
    show(con, "Missing days since 2024", missing_cte + """
        SELECT cal_day AS missing_date, dayname(cal_day) AS weekday
        FROM missing
        WHERE cal_day >= DATE '2024-01-01'
        ORDER BY cal_day
    """)

    # Check 2: calendar dates (month and day) that are missing in three or
    # more different years. Public holidays would show up here.
    show(con, "Calendar dates missing in 3 or more years", missing_cte + """
        SELECT month(cal_day) AS month,
               day(cal_day) AS day_of_month,
               COUNT(*) AS years_missing
        FROM missing
        GROUP BY month, day_of_month
        HAVING COUNT(*) >= 3
        ORDER BY years_missing DESC, month, day_of_month
    """)


if __name__ == "__main__":
    main()