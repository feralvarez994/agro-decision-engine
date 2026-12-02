"""Load the RBA daily AUD/USD exchange rate into DuckDB and validate it.

Each RBA file has a few header rows (Title, Description, Frequency, Units,
Series ID...) followed by one row per day. We look for the row whose first
cell is "Title", find the column titled "A$1=USD" in that row, and keep the
rows below it whose first cell is a date.
"""

import csv
import warnings
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd

RAW_DIR = Path("data/raw/rba")
DB_PATH = Path("data/agro.duckdb")
USD_TITLE = "A$1=USD"

# Pandas warns when a column mixes dates and text; here that is expected
# because the header rows sit above the data.
warnings.filterwarnings("ignore", message="Could not infer format")
# Harmless notice: the library that reads old .xls files will be replaced
# in a future pandas version.
warnings.filterwarnings("ignore", message="The xlrd engine is deprecated")


def read_sheet(raw):
    """Extract (date, aud_usd) from one sheet read without a header.

    Args:
        raw: A DataFrame with every cell of the sheet.

    Returns:
        A DataFrame with the columns date and aud_usd, or None if this sheet
        has no "Title" row (for example a notes sheet).
    """
    first_col = raw[0].astype(str).str.strip().str.lower()
    title_rows = raw.index[first_col == "title"]
    if len(title_rows) == 0:
        return None
    title_row = title_rows[0]

    titles = raw.loc[title_row].astype(str).str.strip()
    columns = titles.index[titles == USD_TITLE]
    if len(columns) != 1:
        seen = [t for t in titles.tolist() if t not in ("nan", "")][:15]
        raise RuntimeError(f"Column '{USD_TITLE}' not found. Titles seen: {seen}")

    body = raw.iloc[title_row + 1:]
    dates = pd.to_datetime(body[0], errors="coerce", dayfirst=True)
    values = pd.to_numeric(body[columns[0]], errors="coerce")
    df = pd.DataFrame({"date": dates, "aud_usd": values}).dropna()

    # Guard against dates read wrongly (for example Excel serial numbers
    # turned into 1970): keep only dates after the 1983 float.
    return df[(df["date"] >= "1983-01-01") & (df["date"].dt.date <= date.today())]


def read_csv_rows(path):
    """Read a CSV whose rows have different lengths into a DataFrame.

    RBA CSV files start with short title lines and then have wide data rows.
    Pandas would size the table by the first line and discard the wider rows,
    so we read the rows with the csv module and pad them to the same length.

    Args:
        path: Path of the CSV file.
    """
    with open(path, newline="", encoding="latin-1") as handle:
        rows = list(csv.reader(handle))
    width = max(len(row) for row in rows)
    padded = [row + [""] * (width - len(row)) for row in rows]
    return pd.DataFrame(padded)


def read_file(path):
    """Read one RBA file (.xls, .xlsx or .csv) and return its daily rates."""
    if path.suffix.lower() == ".csv":
        sheets = [read_csv_rows(path)]
    else:
        # sheet_name=None reads every sheet; we pick the one with the data.
        sheets = list(pd.read_excel(path, header=None, sheet_name=None).values())

    for raw in sheets:
        df = read_sheet(raw)
        if df is not None and len(df):
            return df
    raise RuntimeError(f"No daily AUD/USD data found in {path.name}")


def main():
    """Load all files, keep one value per day and print a validation summary."""
    files = sorted(RAW_DIR.glob("*.xls")) + sorted(RAW_DIR.glob("*.xlsx")) \
        + sorted(RAW_DIR.glob("*.csv"))
    if not files:
        raise SystemExit(f"No files in {RAW_DIR}. Run rba_fx.py first.")

    frames = []
    for path in files:
        df = read_file(path)
        print(f"{path.name}: {len(df)} rows, {df['date'].min().date()} "
              f"to {df['date'].max().date()}")
        frames.append(df)
    data = pd.concat(frames, ignore_index=True)

    # Files can overlap. Check whether overlapping days disagree, then keep
    # the last file (the CSV, which is the most recent, is read last).
    spread = data.groupby("date")["aud_usd"].agg(lambda s: s.max() - s.min())
    print(f"\nDays present in more than one file: {(data.groupby('date').size() > 1).sum()}")
    print(f"Days where overlapping files disagree: {(spread > 1e-6).sum()}")
    data = data.drop_duplicates(subset="date", keep="last").sort_values("date")

    # Keep the study period only.
    data = data[data["date"] >= "2000-01-01"]

    con = duckdb.connect(str(DB_PATH))
    con.register("data_df", data)
    con.execute("""
        CREATE OR REPLACE TABLE raw_rba_aud_usd AS
        SELECT CAST(date AS DATE) AS date, aud_usd FROM data_df""")

    # Validation summary.
    print(f"\nRows: {len(data)} | from {data['date'].min().date()} "
          f"to {data['date'].max().date()}")
    low = data.loc[data["aud_usd"].idxmin()]
    high = data.loc[data["aud_usd"].idxmax()]
    print(f"Lowest:  {low['aud_usd']:.4f} on {low['date'].date()}")
    print(f"Highest: {high['aud_usd']:.4f} on {high['date'].date()}")
    print("Rows per year (a full year has roughly 250-260 business days):")
    print(data.groupby(data["date"].dt.year).size().to_string())


if __name__ == "__main__":
    main()