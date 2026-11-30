"""Download the MLA Statistics API catalogues and save them as raw JSON.

The MLA API is organised as a catalogue of reports. Before requesting any
prices we need to know which indicators and saleyards exist, because the
price reports ask for their IDs. This script downloads those lists.

The API needs no authentication, but MLA throttles or blocks abusive use,
so we keep the number of requests low and pause between them.
"""

import time
from datetime import datetime, timezone
from pathlib import Path

import requests

BASE_URL = "https://api-mlastatistics.mla.com.au"

# Raw files go inside data/, which .gitignore excludes from GitHub.
RAW_DIR = Path("data/raw/mla")

# Catalogue name -> API route.
CATALOGUES = {
    "report": "/report",
    "indicator": "/indicator",
    "saleyard": "/saleyard",
}


def fetch_catalogue(name, endpoint):
    """Download one catalogue, save it as raw JSON and print a short summary.

    Args:
        name: A label used in the output file name (e.g. "indicator").
        endpoint: The API route to request (e.g. "/indicator").
    """
    # Ask the API for JSON. The timeout stops the script from hanging.
    response = requests.get(
        BASE_URL + endpoint,
        headers={"accept": "application/json"},
        timeout=60,
    )

    # Stop with a clear error if the server answered with a failure code.
    response.raise_for_status()

    # Save the response exactly as received. The date in the file name records
    # when we downloaded it, because MLA can change its data at any time.
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    path = RAW_DIR / f"catalogue_{name}_{stamp}.json"
    path.write_text(response.text, encoding="utf-8")

    # Print a summary so we can see the structure without opening the file.
    payload = response.json()
    print(f"\n=== {name} ({endpoint}) saved to {path} ===")
    print("Top-level keys:", list(payload.keys()))
    items = payload.get("data", [])
    print("Number of items in 'data':", len(items))
    print("First items:")
    for item in items[:5]:
        print("  ", item)


def main():
    """Download every catalogue, pausing one second between requests."""
    for name, endpoint in CATALOGUES.items():
        fetch_catalogue(name, endpoint)
        time.sleep(1)  # be polite: avoid being throttled


if __name__ == "__main__":
    main()