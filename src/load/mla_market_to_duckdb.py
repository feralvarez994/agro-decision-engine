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
# identify one series). These column names come from the API responses.
REPORTS = {
    "us_cattle": ("raw_mla_us_cattle", "indicator_date", "indicator_value",
                  ["indicator_name"]),
    "us_imported_beef": ("raw_mla_us_imported_beef", "indicator_date",
                         "indicator_value", ["indicator_name"]),
    "exports": ("raw_mla_exports", "result_date", "weight_amt",
                ["country_desc", "meat_type_group_desc"]),
}


def load_report(name, date_col, value_col, key_cols):
    """Read every saved page of one report into a single DataFrame.

    Args:
        name: Local report name (the folder is <name>_by_year).
        date_col: Name of the date column in the API records.
        value_col: Name of the value column in the API records.
        key_cols: Columns that, together with the date, identify one row.

    Returns:
        A tuple (DataFrame, number of non-numeric values, number of
        duplicated rows).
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

    df[date_col] = pd.to_datetime(df[date_col])
    duplicates = int(df.duplicated(subset=[date_col] + key_cols).sum())
    return df, not_numeric, duplicates


def main():
    """Load all reports into DuckDB and print the coverage summary."""
    con = duckdb.connect(str(DB_PATH))

    for name, (table, date_col, value_col, key_cols) in REPORTS.items():
        df, not_numeric, duplicates = load_report(name, date_col, value_col, key_cols)
        con.register("data_df", df)
        # CREATE OR REPLACE lets us re-run without duplicating rows.
        con.execute(f"CREATE OR REPLACE TABLE {table} AS SELECT * FROM data_df")
        con.unregister("data_df")
        print(f"\n=== {table} ===")
        print(f"Rows: {len(df)} | from {df[date_col].min().date()} "
              f"to {df[date_col].max().date()}")
        print(f"Non-numeric values: {not_numeric} | duplicated rows: {duplicates}")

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