"""Market loader (src/load/mla_market_to_duckdb.py)."""

import pandas as pd
import pytest

import mla_market_to_duckdb as loader


def test_zero_prices_are_removed_and_counted():
    df = pd.DataFrame({"indicator_value": [230.5, 0.0, -1.0, None, 228.1]})
    cleaned, removed = loader.drop_non_positive_prices(df, "indicator_value")
    assert removed == 2
    assert len(cleaned) == 3
    assert cleaned["indicator_value"].isna().sum() == 1  # empty values are not prices <= 0
    assert (cleaned["indicator_value"].dropna() > 0).all()


def test_only_price_reports_drop_zeros():
    """Export volumes of 0 are real data and must be kept."""
    flags = {name: spec[4] for name, spec in loader.REPORTS.items()}
    assert flags == {"us_cattle": True, "us_imported_beef": True, "exports": False}


@pytest.mark.db
@pytest.mark.parametrize("table", ["raw_mla_us_cattle", "raw_mla_us_imported_beef"])
def test_loaded_prices_are_positive(con, table):
    (bad,) = con.execute(f"SELECT COUNT(*) FROM {table} WHERE indicator_value <= 0").fetchone()
    assert bad == 0
