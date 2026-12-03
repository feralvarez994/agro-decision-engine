"""Validate the whole pipeline: data quality and compatibility across tables.

Every check prints PASS, WARN or FAIL. FAIL means something is wrong and
should be fixed. WARN means something worth knowing about. The script only
reads the database and the raw MLA pages, it never changes them.
"""

import json
import sys
from collections import defaultdict
from datetime import date, datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import duckdb

DB_PATH = Path("data/agro.duckdb")

# "Today" for the date checks is the date in Brisbane (AEST, UTC+10, no
# daylight saving), not the date of the machine: MLA and the RBA publish on
# Australian dates, and a machine in UTC is a day behind until 10:00 AEST.
AUSTRALIA_TZ = ZoneInfo("Australia/Brisbane")
MLA_RAW_DIR = Path("data/raw/mla")
STATUSES = []

# The five yearly page caches written by mla_indicators.py, mla_heavy_steer.py
# and mla_market_reports.py.
MLA_PAGE_FOLDERS = [
    "report5_indicator0_by_year",   # EYCI
    "report5_indicator4_by_year",   # National Heavy Steer Indicator
    "us_cattle_by_year",
    "us_imported_beef_by_year",
    "exports_by_year",
]

# Newest row allowed, in days before today. The simulation takes the latest
# heavy steer price as "today's price", and the AUD/USD features accept at
# most 10 days of lag, so older data must stop the pipeline.
MAX_AGE_DAYS = {"heavy steer": 14, "AUD/USD": 7}

# MLA and the RBA stop publishing over Christmas and New Year. A pause that
# starts between 15 December and 5 January and lasts at most this many days
# is normal, both inside the series and at its end.
YEAR_END_BREAK_DAYS = 16

# A daily price that moves more than this from the previous published day is
# reported (WARN): usually a holiday value from thin trade, sometimes an error.
JUMP_THRESHOLD = 0.10

# A day priced on fewer head than this is thin trade: a handful of animals
# (sometimes a single lot at a round price such as 230.00) set the indicator.
# Counted on 2026-12-03: outside the year-end break no heavy steer day is
# below 50 head (1st percentile 576), against 48 days inside it; the EYCI
# has 4 such days outside it, all on 1 head in early January.
THIN_TRADE_HEADS = 50

# Thin-trade days outside the year-end break that have been looked at. They
# are reported as known, with their reason; only days not listed here WARN.
# Add a day only after checking it (raw MLA page, and the MLA website).
KNOWN_THIN_TRADE = {
    "raw_mla_indicator_daily": {
        date(2019, 1, 6): "First week after the 2018-19 break: the EYCI ran on 1 head at "
                          "472.73 from 2 January; the Sunday repeats that value.",
        date(2023, 1, 6): "First week after the 2022-23 break: the EYCI ran on 1 head at "
                          "850.00 from 3 January; Friday to Sunday repeat that value.",
        date(2023, 1, 7): "Same week as 2023-01-06 (Friday-to-Sunday repeat of 850.00 on 1 head).",
        date(2023, 1, 8): "Same week as 2023-01-06 (Friday-to-Sunday repeat of 850.00 on 1 head).",
    },
}


def in_year_end_break(day):
    """Tell whether a date falls in the window where the year-end pause starts."""
    return (day.month == 12 and day.day >= 15) or (day.month == 1 and day.day <= 5)


def today_in_australia(now=None):
    """Return today's date in Brisbane. `now` is an aware datetime (for tests)."""
    return (now or datetime.now(timezone.utc)).astimezone(AUSTRALIA_TZ).date()


def check_no_future_dates(last, today=None):
    """FAIL if the newest date is after today in Australia. Today itself is
    allowed: the RBA and MLA publish the day's value on the same day."""
    today = today or today_in_australia()
    check("No dates in the future (today allowed, Australian date)", last <= today,
          f"last date {last}, today {today} in Brisbane")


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
    check_no_future_dates(last)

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

    check_thin_trade(con, "raw_mla_indicator_daily")
    check_price_jumps(con, "raw_mla_indicator_daily")

    last = scalar(con, "SELECT CAST(MAX(calendar_date) AS DATE) FROM raw_mla_indicator_daily")
    check_no_future_dates(last)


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


def long_gaps(con, table, date_column, max_gap_days):
    """Return the gaps between consecutive dates longer than max_gap_days.

    The year-end break (a gap that starts between 15 December and 5 January
    and lasts at most YEAR_END_BREAK_DAYS) is normal and is ignored.

    Returns:
        A list of (first date of the gap, gap in days), longest first, at most 5.
    """
    return con.execute(f"""
        WITH days AS (SELECT DISTINCT CAST({date_column} AS DATE) AS obs FROM {table}),
             gaps AS (SELECT obs, LEAD(obs) OVER (ORDER BY obs) - obs AS gap FROM days)
        SELECT obs, gap FROM gaps
        WHERE gap > {max_gap_days}
          AND NOT (gap <= {YEAR_END_BREAK_DAYS} AND ((month(obs) = 12 AND day(obs) >= 15)
                                  OR (month(obs) = 1 AND day(obs) <= 5)))
        ORDER BY gap DESC LIMIT 5""").fetchall()


def thin_trade_days(con, table, min_heads=None):
    """Return the days priced on fewer than `min_heads` head, by date, as
    (day, head count, price)."""
    min_heads = THIN_TRADE_HEADS if min_heads is None else min_heads
    return con.execute(f"""
        SELECT CAST(calendar_date AS DATE), head_count, indicator_value FROM {table}
        WHERE head_count < {min_heads} ORDER BY calendar_date""").fetchall()


def check_thin_trade(con, table, min_heads=None, known=None):
    """Mark the days priced on very few head. Inside the year-end break they
    are expected and only counted. Outside it, the days in KNOWN_THIN_TRADE
    are counted as known exceptions and any other day is a WARN with its
    date. All of them are left out of the price-jump check."""
    min_heads = THIN_TRADE_HEADS if min_heads is None else min_heads
    known = KNOWN_THIN_TRADE.get(table, {}) if known is None else known
    days = thin_trade_days(con, table, min_heads)
    outside = [(d, h, p) for d, h, p in days if not in_year_end_break(d)]
    new = [(d, h, p) for d, h, p in outside if d not in known]
    detail = f"{len(days) - len(outside)} days in the year-end break"
    if len(outside) > len(new):
        detail += f", {len(outside) - len(new)} known exceptions outside it"
    if new:
        detail += "; NEW outside it: " + "; ".join(f"{d} ({h:.0f} head, {p:.2f})" for d, h, p in new)
    check(f"Days priced on fewer than {min_heads} head only in the year-end break "
          f"or known", not new, detail + "; not used in the price-jump check", level="WARN")


def price_jumps(con, table, threshold=None, min_heads=None):
    """Return the days whose price moves more than `threshold` (a share, for
    example 0.10) from the previous published day of the same table.

    Days priced on fewer than `min_heads` head are left out: they are not
    reported and are not used as the previous day, so the next normal day is
    compared with the last normal one. The previous day can be several days
    earlier (weekends, the year-end break), so it is returned too.

    Returns:
        A list of (day, previous day, previous price, price, change), by date.
    """
    threshold = JUMP_THRESHOLD if threshold is None else threshold
    min_heads = THIN_TRADE_HEADS if min_heads is None else min_heads
    return con.execute(f"""
        WITH s AS (
            SELECT CAST(calendar_date AS DATE) AS day, indicator_value AS price,
                   LAG(CAST(calendar_date AS DATE)) OVER (ORDER BY calendar_date) AS prev_day,
                   LAG(indicator_value) OVER (ORDER BY calendar_date) AS prev_price
            FROM {table}
            WHERE indicator_value IS NOT NULL AND indicator_value > 0
              AND (head_count IS NULL OR head_count >= {min_heads}))
        SELECT day, prev_day, prev_price, price, price / prev_price - 1 AS change
        FROM s WHERE abs(price / prev_price - 1) > {threshold}
        ORDER BY day""").fetchall()


def check_price_jumps(con, table, threshold=None):
    """WARN when a price jumps more than JUMP_THRESHOLD from the previous
    day, listing every date. Thin-trade days are left out (check_thin_trade
    marks them); what remains mostly spans the year-end break. Compare them
    with the MLA website before trusting or dropping them."""
    threshold = JUMP_THRESHOLD if threshold is None else threshold
    jumps = price_jumps(con, table, threshold)
    check(f"No day-to-day price move above {threshold:.0%} (thin-trade days left out)",
          not jumps, f"{len(jumps)} days: " + "; ".join(
              f"{day} {change:+.1%} (from {prev_day})"
              for day, prev_day, _, _, change in jumps), level="WARN")


def check_freshness(con, label, table, date_column, today=None):
    """FAIL if the newest row of a table is older than allowed.

    The limit is MAX_AGE_DAYS[label]. If the newest row falls where the
    year-end pause starts, the pause (YEAR_END_BREAK_DAYS) is added, so a
    series that stopped on 24 December is not stale on 6 January.

    Args:
        today: The reference date; defaults to today in Brisbane (a parameter for tests).
    """
    today = today or today_in_australia()
    last = scalar(con, f"SELECT CAST(MAX({date_column}) AS DATE) FROM {table}")
    age = (today - last).days
    allowed = MAX_AGE_DAYS[label]
    note = ""
    if in_year_end_break(last):
        allowed += YEAR_END_BREAK_DAYS
        note = ", year-end break allowed"
    check(f"Fresh data: newest row at most {allowed} days old{note}",
          age <= allowed, f"last date {last}, {age} days old")
    check_no_future_dates(last, today)


def check_heavy_steer(con):
    """Checks on the raw heavy steer table, the only price used by the simulation."""
    print("\n--- MLA National Heavy Steer Indicator (simulation price) ---")
    table = "raw_mla_heavy_steer_daily"
    dups = scalar(con, f"""
        SELECT COUNT(*) FROM (
            SELECT calendar_date FROM {table}
            GROUP BY calendar_date HAVING COUNT(*) > 1)""")
    check("No duplicated days", dups == 0, f"{dups} duplicated")

    units = scalar(con, f"SELECT MIN(indicator_units) FROM {table}")
    n_units = scalar(con, f"SELECT COUNT(DISTINCT indicator_units) FROM {table}")
    check("Single unit: c/kg lwt", n_units == 1 and units == "c/kg lwt", f"unit {units}")

    # The loader turns non-numeric values into empty ones, so count both.
    bad = scalar(con, f"""
        SELECT COUNT(*) FROM {table}
        WHERE indicator_value IS NULL OR indicator_value <= 0 OR indicator_value > 1000""")
    check("Prices present and between 0 and 1000 c/kg lwt", bad == 0,
          f"{bad} empty or outside the range")

    # The series is daily, weekends included: a gap longer than 3 days
    # outside the year-end break means missing data, for example a year
    # that was only partly downloaded.
    gaps = long_gaps(con, table, "calendar_date", 3)
    check("No missing days outside the year-end break", not gaps,
          ", ".join(f"{gap} days from {start}" for start, gap in gaps))

    check_thin_trade(con, table)
    check_price_jumps(con, table)
    check_freshness(con, "heavy steer", table, "calendar_date")


def check_rba_fx(con):
    """Checks on the raw AUD/USD exchange-rate table used by the FX model."""
    print("\n--- RBA AUD/USD exchange rate ---")
    table = "raw_rba_aud_usd"
    dups = scalar(con, f"""
        SELECT COUNT(*) FROM (
            SELECT date FROM {table} GROUP BY date HAVING COUNT(*) > 1)""")
    check("No duplicated days", dups == 0, f"{dups} duplicated")

    # AUD/USD has stayed between about 0.48 (2001) and 1.10 (2011).
    bad = scalar(con, f"""
        SELECT COUNT(*) FROM {table}
        WHERE aud_usd IS NULL OR aud_usd < 0.3 OR aud_usd > 1.5""")
    check("Rates present and between 0.3 and 1.5 USD per AUD", bad == 0,
          f"{bad} empty or outside the range")

    # Business days only: weekends plus public holidays give gaps of up to
    # 6 days (Easter). Longer gaps mean missing data.
    gaps = long_gaps(con, table, "date", 6)
    check("No missing business days (gaps of at most 6 days)", not gaps,
          ", ".join(f"{gap} days from {start}" for start, gap in gaps))

    check_freshness(con, "AUD/USD", table, "date")


def raw_page_problems(folder):
    """Compare, year by year, the rows in the saved pages with the API's total.

    Only reads the files. Staging subfolders of an unfinished download are
    ignored, like the loaders do.

    Args:
        folder: One yearly page cache, for example data/raw/mla/us_cattle_by_year.

    Returns:
        A tuple (number of years checked, list of problem descriptions).
    """
    pages_by_year = defaultdict(list)
    for path in sorted(folder.glob("*_page_*.json")):
        pages_by_year[path.name.split("_")[0]].append(path)

    problems = []
    for year, paths in sorted(pages_by_year.items()):
        try:
            pages = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
        except (OSError, json.JSONDecodeError) as error:
            problems.append(f"{year}: unreadable page ({type(error).__name__})")
            continue
        first = folder / f"{year}_page_001.json"
        if first not in paths:
            problems.append(f"{year}: page 001 missing")
            continue
        total = pages[paths.index(first)].get("total number rows")
        if not isinstance(total, int):
            problems.append(f"{year}: page 001 has no 'total number rows'")
            continue
        received = sum(len(page.get("data") or []) for page in pages)
        if received != total:
            problems.append(f"{year}: {received} rows in {len(paths)} pages, API total {total}")
    return len(pages_by_year), problems


def check_mla_raw_pages(raw_dir=MLA_RAW_DIR):
    """Every cached MLA year must hold exactly the rows the API announced."""
    print("\n--- MLA raw pages (data/raw/mla) ---")
    for name in MLA_PAGE_FOLDERS:
        folder = raw_dir / name
        if not folder.is_dir():
            check(f"{name}: folder exists", False, f"{folder} not found")
            continue
        n_years, problems = raw_page_problems(folder)
        detail = "; ".join(problems[:5]) if problems else f"{n_years} years"
        check(f"{name}: rows per year match 'total number rows'",
              n_years > 0 and not problems, detail)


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
    check_heavy_steer(con)
    check_rba_fx(con)
    check_mla_raw_pages()
    check_weekly(con)
    print(f"\nSummary: {STATUSES.count('PASS')} PASS, "
          f"{STATUSES.count('WARN')} WARN, {STATUSES.count('FAIL')} FAIL")


if __name__ == "__main__":
    main()
    # A non-zero exit code lets a calling script (scripts/run_weekly.ps1)
    # stop at a FAIL; WARN does not stop it.
    sys.exit(1 if "FAIL" in STATUSES else 0)