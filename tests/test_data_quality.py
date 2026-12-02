"""Data checks on data/agro.duckdb (read-only).

Some of these fail on stale data rather than on a code defect: that is the
point, nothing else in the pipeline checks freshness.
"""

import inspect
from datetime import date

import pytest

pytestmark = pytest.mark.db

MAX_AGE_DAYS = {"raw_mla_heavy_steer_daily": 14, "raw_rba_aud_usd": 7}


def one(con, sql):
    return con.execute(sql).fetchone()


def test_alta3_validator_covers_simulation_and_fx_tables():
    """ALTA 3 - validate_pipeline.py:203-209 never checks the two tables that
    feed the simulation and the AUD/USD model."""
    import validate_pipeline
    source = inspect.getsource(validate_pipeline)
    missing = [t for t in ("raw_mla_heavy_steer_daily", "raw_rba_aud_usd") if t not in source]
    assert not missing, f"validate_pipeline.py does not check: {missing}"


def test_alta3_heavy_steer_table_is_clean(con):
    """ALTA 3 - the loader (mla_heavy_steer_to_duckdb.py:71) writes the table
    whatever its content: duplicates, nulls, non-positive values, mixed units."""
    dups, bad, n_units, unit = one(con, """
        SELECT COUNT(*) - COUNT(DISTINCT calendar_date),
               COUNT(*) FILTER (WHERE indicator_value IS NULL OR indicator_value <= 0),
               COUNT(DISTINCT indicator_units),
               MIN(indicator_units)
        FROM raw_mla_heavy_steer_daily""")
    assert dups == 0, f"{dups} duplicated days"
    assert bad == 0, f"{bad} null or non-positive prices"
    assert (n_units, unit) == (1, "c/kg lwt"), f"units: {n_units} distinct, e.g. {unit!r}"


def test_alta3_heavy_steer_has_no_missing_days(con):
    """ALTA 1 / 2 consequence: a truncated year shows up as missing days.
    The Christmas break (gaps starting 15 Dec - 5 Jan, up to 16 days) is normal."""
    first, last, n = one(con, """
        SELECT CAST(MIN(calendar_date) AS DATE), CAST(MAX(calendar_date) AS DATE), COUNT(*)
        FROM raw_mla_heavy_steer_daily""")
    gaps = con.execute("""
        WITH d AS (SELECT DISTINCT CAST(calendar_date AS DATE) AS day FROM raw_mla_heavy_steer_daily)
        SELECT day, next_day - day AS gap FROM (
            SELECT day, LEAD(day) OVER (ORDER BY day) AS next_day FROM d)
        WHERE next_day - day > 10
          AND NOT (next_day - day <= 16
                   AND ((month(day) = 12 AND day(day) >= 15) OR (month(day) = 1 AND day(day) <= 5)))
        ORDER BY gap DESC LIMIT 5""").fetchall()
    assert not gaps, f"gaps longer than 10 days between {first} and {last}: {gaps}"


@pytest.mark.parametrize("table, column", [
    ("raw_mla_heavy_steer_daily", "calendar_date"),
    ("raw_rba_aud_usd", "date"),
])
def test_media7_tables_are_fresh(con, table, column):
    """MEDIA 7 - sell_or_wait.py:245-246 and rba_fx.py:37-39 never check age."""
    (last,) = one(con, f"SELECT CAST(MAX({column}) AS DATE) FROM {table}")
    age = (date.today() - last).days
    assert age <= MAX_AGE_DAYS[table], f"{table}: newest row {last} is {age} days old"


@pytest.mark.parametrize("table", ["raw_mla_us_cattle", "raw_mla_us_imported_beef"])
def test_media8_market_tables_have_no_duplicates(con, table):
    """MEDIA 8 - mla_market_to_duckdb.py:58 counts duplicates, :70 loads them anyway."""
    dups = con.execute(f"""
        SELECT indicator_name, indicator_date, COUNT(*) AS n FROM {table}
        GROUP BY ALL HAVING COUNT(*) > 1 LIMIT 5""").fetchall()
    assert not dups, f"{table}: duplicated (name, date): {dups}"


def test_baja2_complete_weeks_have_seven_prices(con):
    """BAJA 2 - sell_or_wait.py:92,98: days == 7 counts rows, not prices.
    A week with 7 rows but a NULL price is treated as complete."""
    (n,) = one(con, """
        SELECT COUNT(*) FROM (
            SELECT date_trunc('week', calendar_date) AS w,
                   COUNT(*) AS n_rows, COUNT(indicator_value) AS n_values
            FROM raw_mla_heavy_steer_daily GROUP BY w)
        WHERE n_rows = 7 AND n_values < 7""")
    assert n == 0, f"{n} 'complete' weeks have missing prices"


def test_baja3_weekly_price_has_no_null_week(con):
    """BAJA 3 - validate_pipeline.py:188-190 uses NOT IN: one NULL makes the
    check always PASS."""
    (n,) = one(con, "SELECT COUNT(*) FROM weekly_price WHERE week_start IS NULL")
    assert n == 0


def test_baja3_no_price_check_matches_not_exists(con):
    """BAJA 3 - the NOT IN version must agree with the NULL-safe NOT EXISTS."""
    (not_in,) = one(con, """
        SELECT COUNT(DISTINCT week_start) FROM weekly_climate
        WHERE week_start NOT IN (SELECT week_start FROM weekly_price)""")
    (not_exists,) = one(con, """
        SELECT COUNT(DISTINCT c.week_start) FROM weekly_climate c
        WHERE NOT EXISTS (SELECT 1 FROM weekly_price p WHERE p.week_start = c.week_start)""")
    assert not_in == not_exists


def test_baja6_weekly_model_table_grain(con):
    """BAJA 6 - build_weekly.py:52-65 repeats eyci_price once per location.

    Guard, not a defect today: documents the grain (location, week) so that
    nobody averages or trains on eyci_price without de-duplicating first.
    """
    rows, keys, weeks, locations = one(con, """
        SELECT COUNT(*), COUNT(DISTINCT (location, week_start)),
               COUNT(DISTINCT week_start), COUNT(DISTINCT location)
        FROM weekly_model_table""")
    assert rows == keys, "duplicated (location, week_start)"
    assert rows <= weeks * locations


def test_baja7_both_price_series_end_on_same_week(con):
    """BAJA 7 - sell_or_wait_compare.py:98-101: EYCI comes from the derived
    weekly_price table (only as fresh as the last build_weekly.py run), heavy
    steer from the raw table, so the comparison can mix decision dates."""
    import sell_or_wait
    eyci_last = sell_or_wait.load_weekly_prices(con).dropna().index.max()
    heavy_last = sell_or_wait.load_heavy_steer_weekly(con).dropna().index.max()
    assert eyci_last == heavy_last, f"EYCI ends {eyci_last.date()}, heavy steer {heavy_last.date()}"


def test_baja8_heavy_steer_periods_are_not_hard_coded():
    """BAJA 8 - mla_heavy_steer_to_duckdb.py:117-118: the last period is
    hard-coded to end on 2026-12-31, so from 2027 on new data is left out of
    the by-period comparison without any warning."""
    import mla_heavy_steer_to_duckdb as loader
    assert "2026-12-31" not in inspect.getsource(loader.main)
