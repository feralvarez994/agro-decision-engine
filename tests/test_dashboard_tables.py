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
        ("difference_established", "bool"), ("is_decision_week", "bool"),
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
