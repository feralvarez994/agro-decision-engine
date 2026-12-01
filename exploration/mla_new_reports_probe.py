"""Probe four MLA reports to see their structure before downloading them.

For each report we make ONE request for a recent window, save the raw
response and print its shape: how many rows it holds, what the fields are
called and how often the data is published. We do not yet know any of this.
"""

import time
from datetime import date, timedelta
from pathlib import Path

import requests

BASE_URL = "https://api-mlastatistics.mla.com.au"
RAW_DIR = Path("data/raw/mla")

FROM_DATE = "2024-01-01"
# The API rejects today's date, so we ask up to yesterday.
TO_DATE = (date.today() - timedelta(days=1)).isoformat()

# Report name -> route, taken from the MLA report catalogue.
REPORTS = {
    "us_cattle_prices": "/report/8",
    "us_imported_beef_prices": "/report/9",
    "red_meat_exports": "/report/1",
    "nlrs_slaughter": "/report/10",
}


def probe(name, endpoint):
    """Request one report, save the raw response and print its structure.

    Args:
        name: A label used in the output file name.
        endpoint: The API route to request (for example "/report/8").
    """
    print(f"\n=== {name} ({endpoint}) ===")
    response = requests.get(
        BASE_URL + endpoint,
        params={"fromDate": FROM_DATE, "toDate": TO_DATE},
        headers={"accept": "application/json"},
        timeout=90,
    )
    print("Status code:", response.status_code)

    # If the API rejected the request, show its message and move on.
    if not response.ok:
        print("Error response:", response.text[:400])
        return

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = RAW_DIR / f"probe_{name}.json"
    path.write_text(response.text, encoding="utf-8")

    payload = response.json()
    print("Top-level keys:", list(payload.keys()))
    print("Total rows announced:", payload.get("total number rows"))

    records = payload.get("data", [])
    print("Records in this response:", len(records))
    print("First 3 records:")
    for record in records[:3]:
        print("  ", record)
    if records:
        print("Last record:", records[-1])


def main():
    """Probe every report, pausing between requests."""
    for name, endpoint in REPORTS.items():
        probe(name, endpoint)
        time.sleep(1)  # be polite: MLA throttles abusive use


if __name__ == "__main__":
    main()