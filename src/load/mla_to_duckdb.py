"""Load the raw MLA indicator pages into the local DuckDB database.

The download script saved one JSON file per year and page. Here we read
every page, stack the records into a single table and store it as
raw_mla_indicator_daily.
"""

import json
from pathlib import Path

import duckdb
import pandas as pd

RAW_DIR = Path("data/raw/mla")
DB_PATH = Path("data/agro.duckdb")
INDICATOR_IDS = [0]  # must match the indicators downloaded by mla_indicators.py


def load_indicator(indicator_id):
    """Read every saved page of one indicator into a single DataFrame.

    Args:
        indicator_id: The MLA indicator ID to load.

    Returns:
        A DataFrame with one row per day and indicator.
    """
    folder = RAW_DIR / f"report5_indicator{indicator_id}_by_year"

    # File names start with the year (for example 2003_page_002.json), so
    # sorting them alphabetically also sorts the records by date.
    records = []
    for path in sorted(folder.glob("*_page_*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        records.extend(payload["data"])  # extend adds each record to the list

    df = pd.DataFrame(records)
    # Convert the date from text to a real date type.
    df["calendar_date"] = pd.to_datetime(df["calendar_date"])

    # Safety check: the same day must not appear twice.
    duplicates = df.duplicated(subset=["indicator_id", "calendar_date"]).sum()
    if duplicates:
        raise RuntimeError(f"Found {duplicates} duplicated days")
    return df


def main():
    """Load all indicators into DuckDB and print a short confirmation."""
    data = pd.concat(
        [load_indicator(i) for i in INDICATOR_IDS], ignore_index=True
    )

    con = duckdb.connect(str(DB_PATH))
    con.register("data_df", data)
    # CREATE OR REPLACE lets us re-run without duplicating rows.
    con.execute("CREATE OR REPLACE TABLE raw_mla_indicator_daily AS SELECT * FROM data_df")

    count = con.execute("SELECT COUNT(*) FROM raw_mla_indicator_daily").fetchone()[0]
    print(f"Loaded {count} rows into raw_mla_indicator_daily")


if __name__ == "__main__":
    main()