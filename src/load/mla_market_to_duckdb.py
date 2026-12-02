"""Load the raw MLA market reports into DuckDB and show their coverage.

Three tables are created: raw_mla_us_cattle, raw_mla_us_imported_beef and
raw_mla_exports. For the two US reports we also print, for every price
series, the first and last date and the number of rows. This tells us which
series have enough history to be used as model inputs.
"""

import json
from pathlib import Path

import duckdb
import pandas as pd

RAW_DIR = Path("data/raw/mla")
DB_PATH = Path("data/agro.duckdb")

# Local name -> (table name, date column, value column, columns that
# identify one series, whether the value is a price). These column names
# come from the API responses.
REPORTS = {
    "us_cattle": ("raw_mla_us_cattle", "indicator_date", "indicator_value",
                  ["indicator_name"], True),
    "us_imported_beef": ("raw_mla_us_imported_beef", "indicator_date",
                         "indicator_value", ["indicator_name"], True),
    # Export volumes can be 0 (nothing shipped that month): that is real data.
    "exports": ("raw_mla_exports", "result_date", "weight_amt",
                ["country_desc", "meat_type_group_desc"], False),
}


def drop_non_positive_prices(df, value_col):
    """Remove price rows whose value is 0 or negative.

    MLA publishes some US cow price series as 0 in weeks without a quote
    (US public holidays, for example 4 July 2019 and Thanksgiving 2020). A
    price of 0 is not a price: kept, it would look like a crash to 0. The
    rows are removed rather than set to empty, so that "latest observation"
    look-ups fall back to the previous real quote. The raw pages are not
    changed.

    Returns:
        A tuple (DataFrame without those rows, number of rows removed).
    """
    keep = ~(df[value_col] <= 0)  # NaN values are kept and counted elsewhere
    return df[keep].reset_index(drop=True), int((~keep).sum())


def load_report(name, date_col, value_col, key_cols, is_price):
    """Read every saved page of one report into a single DataFrame.

    Args:
        name: Local report name (the folder is <name>_by_year).
        date_col: Name of the date column in the API records.
        value_col: Name of the value column in the API records.
        key_cols: Columns that, together with the date, identify one row.
        is_price: True for price reports, whose values must be positive.

    Returns:
        A tuple (DataFrame, number of non-numeric values, number of
        duplicated rows, number of non-positive prices removed).
    """
    folder = RAW_DIR / f"{name}_by_year"
    records = []
    for path in sorted(folder.glob("*_page_*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        records.extend(payload["data"])  # extend adds each record to the list
    df = pd.DataFrame(records)

    # The API sends values as text (for example "228.09"), so we convert
    # them to numbers. Anything that cannot be converted becomes empty (NaN)
    # and we count those cases instead of hiding them.
    original_missing = df[value_col].isna().sum()
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    not_numeric = int(df[value_col].isna().sum() - original_missing)

    removed = 0
    if is_price:
        df, removed = drop_non_positive_prices(df, value_col)

    df[date_col] = pd.to_datetime(df[date_col])
    duplicates = int(df.duplicated(subset=[date_col] + key_cols).sum())
    return df, not_numeric, duplicates, removed


def main():
    """Load all reports into DuckDB and print the coverage summary."""
    con = duckdb.connect(str(DB_PATH))

    for name, (table, date_col, value_col, key_cols, is_price) in REPORTS.items():
        df, not_numeric, duplicates, removed = load_report(
            name, date_col, value_col, key_cols, is_price)
        con.register("data_df", df)
        # CREATE OR REPLACE lets us re-run without duplicating rows.
        con.execute(f"CREATE OR REPLACE TABLE {table} AS SELECT * FROM data_df")
        con.unregister("data_df")
        print(f"\n=== {table} ===")
        print(f"Rows: {len(df)} | from {df[date_col].min().date()} "
              f"to {df[date_col].max().date()}")
        print(f"Non-numeric values: {not_numeric} | duplicated rows: {duplicates} | "
              f"non-positive prices removed: {removed}")

    # Coverage per series for the two US reports: which ones start early
    # enough for our evaluation (test years from 2012 on)?
    for table in ["raw_mla_us_cattle", "raw_mla_us_imported_beef"]:
        coverage = con.execute(f"""
            SELECT indicator_name,
                   MIN(indicator_units) AS units,
                   CAST(MIN(indicator_date) AS DATE) AS first_date,
                   CAST(MAX(indicator_date) AS DATE) AS last_date,
                   COUNT(*) AS n_rows
            FROM {table}
            GROUP BY indicator_name
            ORDER BY first_date, indicator_name
        """).df()
        print(f"\n=== Series coverage in {table} ===")
        print(coverage.to_string(index=False))


if __name__ == "__main__":
    main()