"""The validator's own checks (block 2). Raw-page tests run in tmp_path."""

import json
from datetime import date, datetime, timezone

import duckdb
import pytest

import validate_pipeline as v


@pytest.fixture
def statuses(monkeypatch):
    """Collect the statuses of one test only."""
    collected = []
    monkeypatch.setattr(v, "STATUSES", collected)
    return collected


def write_page(folder, year, number, total, n_rows, with_total=True):
    content = {"data": [{}] * n_rows}
    if with_total:
        content["total number rows"] = total
    (folder / f"{year}_page_{number:03d}.json").write_text(json.dumps(content))


def test_raw_pages_complete_year_has_no_problem(tmp_path):
    write_page(tmp_path, 2025, 1, 150, 100)
    write_page(tmp_path, 2025, 2, 150, 50)
    assert v.raw_page_problems(tmp_path) == (1, [])


def test_raw_pages_detects_truncated_year(tmp_path):
    """The ALTA 2 failure mode: page 2 never arrived."""
    write_page(tmp_path, 2026, 1, 150, 100)
    n_years, problems = v.raw_page_problems(tmp_path)
    assert n_years == 1
    assert problems == ["2026: 100 rows in 1 pages, API total 150"]


@pytest.mark.parametrize("setup, expected", [
    (lambda f: write_page(f, 2024, 1, 0, 3, with_total=False), "no 'total number rows'"),
    (lambda f: write_page(f, 2024, 2, 150, 50), "page 001 missing"),
    (lambda f: (f / "2024_page_001.json").write_text("{not json"), "unreadable page"),
])
def test_raw_pages_detects_broken_years(tmp_path, setup, expected):
    setup(tmp_path)
    _, problems = v.raw_page_problems(tmp_path)
    assert len(problems) == 1 and expected in problems[0]


def test_raw_pages_ignore_staging_and_manifest(tmp_path):
    write_page(tmp_path, 2025, 1, 1, 1)
    (tmp_path / "2025_manifest.json").write_text(json.dumps({"to_date": "2025-12-31"}))
    staging = tmp_path / ".staging_2026_2026-12-02"
    staging.mkdir()
    write_page(staging, 2026, 1, 150, 100)
    assert v.raw_page_problems(tmp_path) == (1, [])


def test_check_mla_raw_pages_fails_on_missing_folder_and_bad_year(tmp_path, statuses):
    for name in v.MLA_PAGE_FOLDERS[1:]:
        (tmp_path / name).mkdir()
        write_page(tmp_path / name, 2025, 1, 1, 1)
    write_page(tmp_path / v.MLA_PAGE_FOLDERS[1], 2026, 1, 150, 100)
    v.check_mla_raw_pages(tmp_path)
    assert statuses == ["FAIL", "FAIL", "PASS", "PASS", "PASS"]


def test_long_gaps_ignores_year_end_break_only():
    con = duckdb.connect()
    con.execute("CREATE TABLE t (d DATE)")
    days = ["2024-12-20", "2025-01-01",               # 12-day year-end break: normal
            "2025-01-02", "2025-06-01", "2025-06-02"]  # 150-day gap: missing data
    con.executemany("INSERT INTO t VALUES (?)", [[d] for d in days])
    assert v.long_gaps(con, "t", "d", 3) == [(date(2025, 1, 2), 150)]


@pytest.mark.db
@pytest.mark.parametrize("check_function", [v.check_heavy_steer, v.check_rba_fx])
def test_new_table_checks_pass_on_current_data(con, statuses, check_function):
    check_function(con)
    assert statuses and "FAIL" not in statuses


@pytest.mark.db
def test_validator_runs_end_to_end(statuses, monkeypatch):
    """The whole validator runs read-only against the real database and raw pages."""
    from conftest import ROOT
    monkeypatch.chdir(ROOT)
    v.main()
    assert len(statuses) > 30


def freshness_statuses(last_day, today, label="AUD/USD"):
    con = duckdb.connect()
    con.execute("CREATE TABLE t (d DATE)")
    con.execute("INSERT INTO t VALUES (?)", [last_day])
    collected = []
    original = v.STATUSES
    v.STATUSES = collected
    try:
        v.check_freshness(con, label, "t", "d", today=today)
    finally:
        v.STATUSES = original
    return collected[0]  # the freshness check; [1] is "no future dates"


@pytest.mark.parametrize("last_day, today, expected", [
    (date(2026, 12, 24), date(2027, 1, 6), "PASS"),   # 13 days, inside the year-end pause
    (date(2026, 12, 24), date(2027, 1, 20), "FAIL"),  # 27 days: more than 7 + 16
    (date(2026, 11, 20), date(2026, 12, 3), "FAIL"),  # 13 days in November: stale
    (date(2027, 1, 10), date(2027, 1, 16), "PASS"),   # 6 days, normal limit
])
def test_freshness_allows_year_end_break_only(last_day, today, expected):
    assert freshness_statuses(last_day, today) == expected


def price_table(rows):
    """In-memory table shaped like the MLA daily tables: (date, price, head)."""
    con = duckdb.connect()
    con.execute("CREATE TABLE prices (calendar_date DATE, indicator_value DOUBLE, head_count DOUBLE)")
    con.executemany("INSERT INTO prices VALUES (?, ?, ?)", rows)
    return con


def test_price_jumps_warn_and_list_the_dates(statuses):
    """A move above 10% from the previous published day (here across a
    two-day gap) is a WARN that names the day and the day it is compared with."""
    con = price_table([("2024-12-23", 300.0, 900), ("2024-12-24", 310.0, 800),
                       ("2024-12-27", 230.0, 700), ("2024-12-28", 240.0, 700)])
    jumps = v.price_jumps(con, "prices")
    assert [(str(d), str(p)) for d, p, *_ in jumps] == [("2024-12-27", "2024-12-24")]
    assert jumps[0][4] == pytest.approx(230 / 310 - 1)
    v.check_price_jumps(con, "prices")
    assert statuses == ["WARN"]
    assert v.price_jumps(con, "prices", threshold=0.30) == []


def test_price_jumps_pass_on_a_smooth_series(statuses):
    con = duckdb.connect()
    con.execute("""CREATE TABLE prices AS SELECT DATE '2024-01-01' + CAST(i AS INTEGER) AS calendar_date,
                   300.0 * pow(1.01, i) AS indicator_value, 1000.0 AS head_count FROM range(30) r(i)""")
    v.check_price_jumps(con, "prices")
    assert statuses == ["PASS"]


def test_price_jumps_leave_out_thin_trade_days(statuses):
    """The 2024 pattern: 324 on 24 December, 230 on 5 head on Christmas Day,
    357 on 6 January. The thin day is neither reported nor used as the
    previous day, so 6 January is compared with 24 December (+10.0%)."""
    con = price_table([("2024-12-24", 324.24, 67), ("2024-12-25", 230.0, 5),
                       ("2025-01-06", 356.71, 272)])
    assert v.price_jumps(con, "prices", threshold=0.15) == []
    jumps = v.price_jumps(con, "prices", threshold=0.05)
    assert [(str(d), str(p)) for d, p, *_ in jumps] == [("2025-01-06", "2024-12-24")]


@pytest.mark.parametrize("day, expected", [("2024-12-25", "PASS"), ("2024-03-12", "WARN")])
def test_thin_trade_is_a_warn_only_outside_the_year_end_break(statuses, day, expected):
    con = price_table([("2024-12-24", 324.0, 67), (day, 230.0, 5)])
    assert [(str(d), h) for d, h, _ in v.thin_trade_days(con, "prices")] == [(day, 5.0)]
    v.check_thin_trade(con, "prices")
    assert statuses == [expected]


def test_thin_trade_known_exceptions_do_not_warn_but_new_days_do(statuses):
    con = price_table([("2023-01-06", 850.0, 1), ("2023-03-14", 400.0, 2)])
    v.check_thin_trade(con, "prices", known={date(2023, 1, 6): "checked"})
    v.check_thin_trade(con, "prices", known={date(2023, 1, 6): "checked",
                                             date(2023, 3, 14): "checked"})
    assert statuses == ["WARN", "PASS"]


def test_every_known_thin_trade_day_has_a_reason_and_is_outside_the_break():
    for table, days in v.KNOWN_THIN_TRADE.items():
        for day, reason in days.items():
            assert reason.strip(), (table, day)
            assert not v.in_year_end_break(day), (table, day)


@pytest.mark.db
def test_known_thin_trade_days_are_still_in_the_data(con):
    """An exception that no longer matches the data should be removed."""
    for table, days in v.KNOWN_THIN_TRADE.items():
        thin = {d for d, _, _ in v.thin_trade_days(con, table)}
        assert set(days) <= thin, (table, set(days) - thin)


@pytest.mark.parametrize("last_day, expected", [
    (date(2026, 12, 3), "PASS"),   # today: the RBA published 3 December on 3 December
    (date(2026, 12, 2), "PASS"),
    (date(2026, 12, 4), "FAIL"),   # tomorrow is still in the future
])
def test_no_future_dates_allows_today(statuses, last_day, expected):
    v.check_no_future_dates(last_day, today=date(2026, 12, 3))
    assert statuses == [expected]


def test_freshness_with_a_row_dated_today_passes_both_checks(statuses):
    con = duckdb.connect()
    con.execute("CREATE TABLE t (d DATE)")
    con.execute("INSERT INTO t VALUES (DATE '2026-12-03')")
    v.check_freshness(con, "AUD/USD", "t", "d", today=date(2026, 12, 3))
    assert statuses == ["PASS", "PASS"]


@pytest.mark.parametrize("utc_instant, brisbane_date", [
    (datetime(2026, 12, 2, 20, 0, tzinfo=timezone.utc), date(2026, 12, 3)),  # 06:00 AEST
    (datetime(2026, 12, 3, 13, 59, tzinfo=timezone.utc), date(2026, 12, 3)),  # 23:59 AEST
    (datetime(2026, 12, 3, 14, 0, tzinfo=timezone.utc), date(2026, 12, 4)),   # midnight AEST
])
def test_today_is_the_date_in_brisbane_whatever_the_machine_zone(utc_instant, brisbane_date):
    """A machine in UTC at 20:00 on 2 December is already on 3 December in
    Brisbane; the checks must use the Brisbane date."""
    assert v.today_in_australia(utc_instant) == brisbane_date
