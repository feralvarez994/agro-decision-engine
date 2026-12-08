"""Power BI tables (src/export/dashboard_tables.py): the schemas cannot change
without saying so.

A change to a table must be made in three places, and these tests fail until
all three agree: SCHEMAS in the script, EXPECTED below, and the column
dictionary in outputs/dashboard/README.md.
"""

import re

import pandas as pd
import pytest

import dashboard_tables as d
import make_forecasts
import sell_or_wait as s
from conftest import ROOT

# Frozen copy of the schemas. Edit it only on purpose, together with the
# README dictionary, because a Power BI report reads these columns by name.
EXPECTED = {
    "heavy_steer_band": [
        ("run_date", "object"), ("forecast_week", "object"), ("target_week", "object"),
        ("target_known_on", "object"), ("horizon_weeks", "int64"), ("history_windows", "int64"),
        ("price_now", "float64"), ("p05", "float64"), ("p10", "float64"), ("p25", "float64"),
        ("p50", "float64"), ("p90", "float64"), ("no_change", "float64"), ("p50_no_drift", "float64"),
    ],
    "margin_simulations": [
        ("scenario", "object"), ("scenario_label", "object"), ("cost_case", "object"),
        ("cost_case_label", "object"), ("simulation", "int64"), ("margin_aud", "float64"),
    ],
    "decision_summary": [
        ("scenario", "object"), ("scenario_label", "object"), ("cost_case", "object"),
        ("cost_case_label", "object"), ("forecast_week", "object"), ("price_now", "float64"),
        ("break_even_change", "float64"), ("aud_per_point", "float64"),
        ("cost_per_kg_gained", "float64"), ("kg_value", "float64"),
        ("median", "float64"), ("median_low", "float64"), ("median_high", "float64"),
        ("mean", "float64"), ("p10", "float64"), ("worst_10_mean", "float64"), ("p90", "float64"),
        ("p_win", "float64"), ("loss_limit", "float64"), ("p_large_loss", "float64"),
    ],
    "season_by_week": [
        ("week", "int64"), ("windows", "int64"), ("typical_windows", "float64"),
        ("low_confidence", "bool"), ("season_median_change", "float64"),
        ("all_median_change", "float64"), ("difference", "float64"),
        ("difference_low", "float64"), ("difference_high", "float64"),
        ("interval_excludes_zero_uncorrected", "bool"), ("is_decision_week", "bool"),
    ],
    "season_year_week": [
        ("year", "int64"), ("iso_week", "int64"), ("window_start", "object"),
        ("change_8w", "float64"), ("crosses_year_end", "bool"),
        ("beats_break_even_feedlot", "bool"), ("beats_break_even_pasture", "bool"),
    ],
}
EXPECTED_LOG = [
    "run_at", "model_version", "git_commit", "config_sha256", "library_versions",
    "series", "model", "forecast_week", "target_week", "target_known_on",
    "price_now", "predicted_price", "p05", "p10", "p25", "p50", "p90", "p50_no_drift",
    "train_rows", "data_last_week",
]
# Raw MLA columns that must never reach the dashboard.
RAW_COLUMNS = {"indicator_value", "head_count", "calendar_date", "week_start", "price",
               "indicator_id", "indicator_desc", "species_id"}


def test_schemas_match_the_frozen_copy():
    assert {name: list(cols.items()) for name, cols in d.SCHEMAS.items()} == EXPECTED


def test_log_copy_keeps_the_log_columns():
    assert make_forecasts.LOG_COLUMNS == EXPECTED_LOG


def test_no_raw_mla_columns():
    for name, cols in d.SCHEMAS.items():
        assert not RAW_COLUMNS & set(cols), name


def readme_dictionary():
    """{file stem: [columns in order]} from the README tables."""
    text = (ROOT / "outputs" / "dashboard" / "README.md").read_text(encoding="utf-8")
    out = {}
    for section in re.split(r"^## ", text, flags=re.M)[1:]:
        title = section.splitlines()[0].strip()
        out[title.removesuffix(".csv")] = re.findall(r"^\| `([^`]+)` \|", section, flags=re.M)
    return out


def test_readme_documents_every_column_in_order():
    docs = readme_dictionary()
    assert set(docs) == set(d.SCHEMAS) | {d.LOG_COPY}
    for name, cols in d.SCHEMAS.items():
        assert docs[name] == list(cols), name


@pytest.fixture(scope="module")
def tables(con):
    return d.build_tables(con)


@pytest.mark.db
@pytest.mark.slow
def test_built_tables_have_the_schema_and_the_expected_rows(tables):
    for name, table in tables.items():
        assert list(zip(table.columns, table.dtypes.astype(str))) == EXPECTED[name], name
    assert len(tables["heavy_steer_band"]) == 1
    assert len(tables["decision_summary"]) == len(s.SCENARIOS) * len(d.COST_CASES)
    assert len(tables["margin_simulations"]) == len(s.SCENARIOS) * len(d.COST_CASES) * s.N_SIMULATIONS
    assert list(tables["season_by_week"]["week"]) == list(range(1, 53))
    assert tables["season_by_week"]["is_decision_week"].sum() == 1


@pytest.mark.db
@pytest.mark.slow
def test_summary_agrees_with_the_simulated_margins(tables):
    sims, summary = tables["margin_simulations"], tables["decision_summary"]
    for _, row in summary.iterrows():
        m = sims[(sims.scenario == row.scenario) & (sims.cost_case == row.cost_case)]["margin_aud"]
        assert m.median() == pytest.approx(row["median"])
        assert (m > 0).mean() == pytest.approx(row["p_win"])
        assert row.median_low <= row["median"] <= row.median_high


@pytest.mark.db
@pytest.mark.slow
def test_written_csv_reads_back_with_the_same_columns(tables, tmp_path):
    paths = d.write_tables(tables, out_dir=tmp_path)
    for name in d.SCHEMAS:
        assert list(pd.read_csv(tmp_path / f"{name}.csv").columns) == list(d.SCHEMAS[name])
    log = pd.read_csv(tmp_path / f"{d.LOG_COPY}.csv")
    assert list(log.columns) == EXPECTED_LOG
    assert (tmp_path / f"{d.LOG_COPY}.csv").read_bytes() == d.LOG_PATH.read_bytes()
    assert len(paths) == len(d.SCHEMAS) + 1


@pytest.mark.db
def test_window_table_has_one_row_per_simulated_window(con):
    """One row per change the simulation draws from: 812 in the published
    week, one more for each later week, with the windows that span New Year
    marked."""
    inputs = s.decision_inputs(con)
    w = d.window_table(inputs)
    assert list(zip(w.columns, w.dtypes.astype(str))) == EXPECTED["season_year_week"]
    changes = inputs["changes"]
    assert len(w) == len(changes) == 812
    assert len(d.window_table(s.decision_inputs(con, "latest"))) >= 812
    assert w["window_start"].is_unique
    assert w["change_8w"].to_numpy() == pytest.approx(changes.to_numpy())
    # Crossing, checked independently: the window's two days are the Sundays
    # of the start week and of the week 8 weeks later.
    start = pd.to_datetime(w["window_start"])
    first = start + pd.Timedelta(days=6)
    last = start + pd.Timedelta(days=6 + 7 * s.HORIZON_WEEKS)
    crosses = first.dt.year != last.dt.year
    assert (w["crosses_year_end"] == crosses).all()
    assert 0 < w["crosses_year_end"].sum() < len(w)
    for _, row in w[w["crosses_year_end"]].iterrows():
        jan_1 = pd.Timestamp(year=row.year + 1, month=1, day=1)
        assert pd.Timestamp(row.window_start) < jan_1 <= pd.Timestamp(row.window_start) + pd.Timedelta(weeks=9)


@pytest.mark.db
def test_window_table_break_even_marks(con):
    inputs = s.decision_inputs(con)
    w = d.window_table(inputs)
    for key, scenario in s.SCENARIOS.items():
        be = s.full_cost_break_even(inputs["price_now"], scenario)
        assert (w[f"beats_break_even_{key}"] == (w["change_8w"] > be)).all(), key


@pytest.mark.db
def test_published_band_is_the_band_in_the_forecast_log(tables):
    """By default the dashboard shows the published week, and its band is the
    one make_forecasts.py logged for that week."""
    band = tables["heavy_steer_band"].iloc[0]
    assert band.forecast_week == s.PUBLISHED_AS_OF.date().isoformat()
    log = pd.read_csv(d.LOG_PATH)
    logged = log[(log.model == "bootstrap_since_2010") & (log.forecast_week == band.forecast_week)]
    assert len(logged) >= 1
    for col in ("price_now", "p05", "p10", "p25", "p50", "p90", "p50_no_drift"):
        assert band[col] == pytest.approx(logged.iloc[0][col], abs=0.006), col


@pytest.mark.parametrize("as_of, expected", [
    (pd.Timestamp("2026-11-23"), "2026-11-30"),   # Monday of the week -> next Monday
    (pd.Timestamp("2026-11-29"), "2026-12-06"),   # Sunday of the week: still that week
])
def test_band_run_date_uses_exactly_the_as_of_week(as_of, expected):
    assert d.band_run_date(as_of).isoformat() == expected


def test_as_of_argument():
    assert d.parse_as_of("latest") == "latest"
    assert d.parse_as_of("2026-11-23") == pd.Timestamp("2026-11-23")
