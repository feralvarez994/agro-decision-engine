"""Load the raw SILO CSV files into a local DuckDB database.

DuckDB is a database that lives in a single file on your computer. It lets us
query data with SQL without installing or running a database server.
"""

from pathlib import Path

import duckdb
import pandas as pd

RAW_DIR = Path("data/raw/silo")
DB_PATH = Path("data/agro.duckdb")  # the database file that will be created


def load_file(path):
    """Read one raw SILO CSV and return it as a tidy table (DataFrame).

    A DataFrame is a pandas table: rows, named columns, and a type per column.

    Args:
        path: Path to a raw CSV file, such as central_qld_20000101_20261129.csv.
    """
    # The file name looks like "central_qld_20000101_20261129". Splitting on
    # "_" and dropping the last two pieces (the dates) leaves "central_qld".
    location = "_".join(path.stem.split("_")[:-2])

    # skipinitialspace removes the extra spaces SILO puts before each value
    # (for example "    0.0"), so the columns are read as numbers.
    df = pd.read_csv(path, skipinitialspace=True)

    # The "metadata" column holds file information (elevation, extraction
    # date) in its first rows. It is not daily data, so we drop it.
    df = df.drop(columns=["metadata"])

    # Rename the date column to something simpler and convert it from text
    # to a real date type, so we can filter and group by date later.
    df = df.rename(columns={"YYYY-MM-DD": "date"})
    df["date"] = pd.to_datetime(df["date"])

    # Add a column so we can tell the locations apart once combined.
    df["location"] = location
    return df


def main():
    """Load every raw file into one table and print a quality-check summary."""
    # Load each CSV in the raw folder, then stack them into a single table.
    frames = [load_file(p) for p in sorted(RAW_DIR.glob("*.csv"))]
    data = pd.concat(frames, ignore_index=True)

        # If a location was downloaded on different days, several files overlap.
    # Keep one row per location and day, taking the newest file (the file
    # names end with the download date, so the last one is the newest).
    data = data.drop_duplicates(subset=["location", "date"], keep="last")

    # Open (or create) the database file.
    con = duckdb.connect(str(DB_PATH))

    # Make the pandas table visible to DuckDB, then save it as a real table.
    # CREATE OR REPLACE means we can re-run the script without duplicating data.
    con.register("data_df", data)
    con.execute("CREATE OR REPLACE TABLE raw_silo_daily AS SELECT * FROM data_df")

    # Data quality check: one row per location summarising what we loaded.
    # If something looks wrong here (missing days, impossible values),
    # we catch it before it reaches the model.
    summary = con.execute("""
        SELECT location,
               COUNT(*)        AS days,
               MIN(date)       AS first_day,
               MAX(date)       AS last_day,
               SUM(CASE WHEN daily_rain IS NULL THEN 1 ELSE 0 END) AS rain_nulls,
               MAX(daily_rain) AS max_rain_mm,
               MIN(min_temp)   AS lowest_temp,
               MAX(max_temp)   AS highest_temp
        FROM raw_silo_daily
        GROUP BY location
        ORDER BY location
    """).df()
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()