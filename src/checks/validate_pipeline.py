"""Validate the whole pipeline: data quality and compatibility across tables.

Every check prints PASS, WARN or FAIL. FAIL means something is wrong and
should be fixed. WARN means something worth knowing about. The script only
reads the database, it never changes it.
"""

from datetime import date
from pathlib import Path

import duckdb

DB_PATH = Path("data/agro.duckdb")
STATUSES = []


def check(name, passed, detail="", level="FAIL"):
    """Record and print the result of one check.

    Args:
        name: What is being checked.
        passed: True if the check succeeded.
        detail: Extra information to print (counts, values).
        level: Status to report if the check fails ("FAIL" or "WARN").
    """
    status = "PASS" if passed else level
    STATUSES.append(status)
    suffix = f" -> {detail}" if detail else ""
    print(f"[{status}] {name}{suffix}")


def scalar(con, sql):
    """Run a query that returns a single value and return that value."""
    return con.execute(sql).fetchone()[0]


def show(con, title, sql):
    """Print the result of a query as a table, for information only."""
    print(f"\n  {title}")
    print(con.execute(sql).df().to_string(index=False))


def check_silo(con):
    """Checks on the raw daily climate table."""
    print("\n--- SILO daily climate ---")
    dups = scalar(con, """
        SELECT COUNT(*) FROM (
            SELECT location, date FROM raw_silo_daily
            GROUP BY location, date HAVING COUNT(*) > 1)""")
    check("No duplicated (location, date) rows", dups == 0, f"{dups} duplicated")

    # A complete calendar has exactly one row per day between first and last.
    gaps = scalar(con, """
        SELECT COUNT(*) FROM (
            SELECT location, COUNT(*) AS n,
                   DATEDIFF('day', MIN(date), MAX(date)) + 1 AS expected
            FROM raw_silo_daily GROUP BY location) WHERE n <> expected""")
    check("Complete daily calendar for every location", gaps == 0,
          f"{gaps} locations with missing days")

    n_locations = scalar(con, "SELECT COUNT(DISTINCT location) FROM raw_silo_daily")
    n_days = scalar(con, """
        SELECT COUNT(DISTINCT n) FROM (
            SELECT COUNT(*) AS n FROM raw_silo_daily GROUP BY location)""")
    check("All locations have the same number of days", n_days == 1,
          f"{n_locations} locations")

    nulls = scalar(con, """
        SELECT COUNT(*) FROM raw_silo_daily
        WHERE daily_rain IS NULL OR max_temp IS NULL OR min_temp IS NULL""")
    check("No empty rainfall or temperature values", nulls == 0, f"{nulls} empty")

    inverted = scalar(con, "SELECT COUNT(*) FROM raw_silo_daily WHERE min_temp > max_temp")
    check("Minimum temperature never above maximum", inverted == 0,
          f"{inverted} days")

    bad_rain = scalar(con, """
        SELECT COUNT(*) FROM raw_silo_daily
        WHERE daily_rain < 0 OR daily_rain > 500""")
    check("Daily rain between 0 and 500 mm", bad_rain == 0, f"{bad_rain} days")

    bad_temp = scalar(con, """
        SELECT COUNT(*) FROM raw_silo_daily
        WHERE max_temp > 50 OR min_temp < -10""")
    check("Temperatures between -10 and 50 C", bad_temp == 0, f"{bad_temp} days")

    last = scalar(con, "SELECT CAST(MAX(date) AS DATE) FROM raw_silo_daily")
    check("No dates in the future", last < date.today(), f"last date {last}")

    code_75 = scalar(con, """
        SELECT COUNT(*) FROM raw_silo_daily
        WHERE daily_rain_source = 75 OR max_temp_source = 75 OR min_temp_source = 75""")
    check("Days with code 75 (long-term average)", code_75 == 0,
          f"{code_75} days, excluded in weekly_climate", level="WARN")


def check_mla_eyci(con):
    """Checks on the raw EYCI price table."""
    print("\n--- MLA EYCI price ---")
    dups = scalar(con, """
        SELECT COUNT(*) FROM (
            SELECT calendar_date FROM raw_mla_indicator_daily
            GROUP BY calendar_date HAVING COUNT(*) > 1)""")
    check("No duplicated days", dups == 0, f"{dups} duplicated")

    units = scalar(con, "SELECT MIN(indicator_units) FROM raw_mla_indicator_daily")
    n_units = scalar(con, "SELECT COUNT(DISTINCT indicator_units) FROM raw_mla_indicator_daily")
    check("Single unit: c/kg cwt", n_units == 1 and units == "c/kg cwt", f"unit {units}")

    bad = scalar(con, """
        SELECT COUNT(*) FROM raw_mla_indicator_daily
        WHERE indicator_value <= 0 OR indicator_value > 1300""")
    check("Prices between 0 and 1300 c/kg", bad == 0, f"{bad} outside the range")

    top = scalar(con, "SELECT MAX(indicator_value) FROM raw_mla_indicator_daily")
    check("Maximum close to the published record (about 1,191 c/kg, Jan 2022)",
          1170 <= top <= 1200, f"maximum {top:.1f}", level="WARN")

    last = scalar(con, "SELECT CAST(MAX(calendar_date) AS DATE) FROM raw_mla_indicator_daily")
    check("No dates in the future", last < date.today(), f"last date {last}")


def check_market(con):
    """Checks on the US price tables and the export table."""
    print("\n--- MLA market reports ---")
    for table in ["raw_mla_us_cattle", "raw_mla_us_imported_beef"]:
        dups = scalar(con, f"""
            SELECT COUNT(*) FROM (
                SELECT indicator_name, indicator_date FROM {table}
                GROUP BY indicator_name, indicator_date HAVING COUNT(*) > 1)""")
        check(f"{table}: no duplicated (series, date)", dups == 0, f"{dups} duplicated")
        bad = scalar(con, f"SELECT COUNT(*) FROM {table} WHERE indicator_value <= 0")
        check(f"{table}: all values positive", bad == 0, f"{bad} not positive")

    dups = scalar(con, """
        SELECT COUNT(*) FROM (
            SELECT result_date, country_desc, meat_type_group_desc FROM raw_mla_exports
            GROUP BY result_date, country_desc, meat_type_group_desc HAVING COUNT(*) > 1)""")
    check("raw_mla_exports: no duplicated rows", dups == 0, f"{dups} duplicated")

    # Informational: on which weekday are the two series we use observed?
    # The model uses the latest observation up to Thursday of each week.
    show(con, "Weekday of CME Feeder Cattle Index observations", """
        SELECT dayname(indicator_date) AS weekday, COUNT(*) AS n
        FROM raw_mla_us_cattle WHERE indicator_name = 'CME Feeder Cattle Index'
        GROUP BY weekday ORDER BY n DESC""")
    show(con, "Weekday of 90CL NZ/Australia observations, by year", """
        SELECT year(indicator_date) AS year, dayname(indicator_date) AS weekday, COUNT(*) AS n
        FROM raw_mla_us_imported_beef
        WHERE indicator_name = '90CL Boneless Beef, NZ/Australia'
        GROUP BY year, weekday ORDER BY year, n DESC""")


def check_weekly(con):
    """Checks on the weekly tables and on consistency with the daily ones."""
    print("\n--- Weekly tables and consistency between layers ---")
    not_monday = scalar(con, "SELECT COUNT(*) FROM weekly_price WHERE isodow(week_start) <> 1")
    check("weekly_price weeks start on Monday", not_monday == 0, f"{not_monday} weeks")

    dups = scalar(con, """
        SELECT COUNT(*) FROM (
            SELECT location, week_start FROM weekly_model_table
            GROUP BY location, week_start HAVING COUNT(*) > 1)""")
    check("weekly_model_table: one row per (location, week)", dups == 0, f"{dups} duplicated")

    # Reconciliation: weekly rainfall must add up to the daily rainfall
    # (excluding code-75 days), for every location.
    mismatch = scalar(con, """
        SELECT COUNT(*) FROM (
            SELECT d.location, d.total AS daily_total, w.total AS weekly_total
            FROM (SELECT location, SUM(daily_rain) AS total FROM raw_silo_daily
                  WHERE daily_rain_source <> 75 GROUP BY location) AS d
            JOIN (SELECT location, SUM(rain_mm) AS total FROM weekly_climate
                  GROUP BY location) AS w ON d.location = w.location
            WHERE ABS(d.total - w.total) > 0.01)""")
    check("Weekly rainfall adds up to daily rainfall", mismatch == 0,
          f"{mismatch} locations differ")

    partial = scalar(con, "SELECT COUNT(*) FROM weekly_climate WHERE climate_days <> 7")
    check("Climate weeks with fewer than 7 days (first and last week)", partial <= 4,
          f"{partial} rows", level="WARN")

    short = scalar(con, "SELECT COUNT(DISTINCT week_start) FROM weekly_price WHERE price_days < 7")
    total = scalar(con, "SELECT COUNT(*) FROM weekly_price")
    check("Price weeks with fewer than 7 days (excluded from modelling)", short < 0.1 * total,
          f"{short} of {total} weeks", level="WARN")

    no_price = scalar(con, """
        SELECT COUNT(DISTINCT week_start) FROM weekly_climate
        WHERE week_start NOT IN (SELECT week_start FROM weekly_price)""")
    check("Climate weeks with no price at all (dropped by the join)", no_price < 30,
          f"{no_price} weeks", level="WARN")

    # Alignment between sources: both should cover the same period.
    show(con, "Date range of each source", """
        SELECT 'SILO' AS source, CAST(MIN(date) AS DATE) AS first_day,
               CAST(MAX(date) AS DATE) AS last_day FROM raw_silo_daily
        UNION ALL
        SELECT 'EYCI', CAST(MIN(calendar_date) AS DATE),
               CAST(MAX(calendar_date) AS DATE) FROM raw_mla_indicator_daily""")


def main():
    """Run every check and print a summary."""
    con = duckdb.connect(str(DB_PATH), read_only=True)
    check_silo(con)
    check_mla_eyci(con)
    check_market(con)
    check_weekly(con)
    print(f"\nSummary: {STATUSES.count('PASS')} PASS, "
          f"{STATUSES.count('WARN')} WARN, {STATUSES.count('FAIL')} FAIL")


if __name__ == "__main__":
    main()