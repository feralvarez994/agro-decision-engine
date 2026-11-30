"""Print the MLA indicator and saleyard catalogues as readable tables.

This reads the raw JSON files already saved by mla_catalog.py, so it does
not call the API again.
"""

import json
from pathlib import Path

import pandas as pd

RAW_DIR = Path("data/raw/mla")


def load_catalogue(name):
    """Load the most recent raw catalogue file for a given catalogue name.

    The file names end with the download date (YYYYMMDD), so sorting them
    alphabetically puts the newest file last.

    Args:
        name: Catalogue name, such as "indicator" or "saleyard".

    Returns:
        A pandas DataFrame with one row per catalogue item.
    """
    files = sorted(RAW_DIR.glob(f"catalogue_{name}_*.json"))
    payload = json.loads(files[-1].read_text(encoding="utf-8"))
    # The actual records live under the "data" key of the response.
    return pd.DataFrame(payload["data"])


def main():
    """Print all indicators and the QLD/NSW saleyards."""
    indicators = load_catalogue("indicator")
    print("=== All indicators ===")
    print(indicators.to_string(index=False))

    saleyards = load_catalogue("saleyard")
    # isin() keeps only the rows whose state is in the given list.
    qld_nsw = saleyards[saleyards["state_id"].isin(["QLD", "NSW"])]
    print("\n=== Saleyards in QLD and NSW ===")
    print(qld_nsw.to_string(index=False))


if __name__ == "__main__":
    main()