"""Check how far back each MLA report goes and which series it contains.

The first probe showed the structure of four reports but only for 2024, so
we do not know how much history each one has or which indicators it holds.
Here we request one full year at five points in time and count the rows,
then list the distinct names found in a two-month sample window.
"""

import time
from pathlib import Path

import requests

BASE_URL = "https://api-mlastatistics.mla.com.au"

REPORTS = {
    "us_cattle_prices": "/report/8",
    "us_imported_beef_prices": "/report/9",
    "red_meat_exports": "/report/1",
    "nlrs_slaughter": "/report/10",
}

SAMPLE_YEARS = [2000, 2005, 2010, 2015, 2020]
# A fixed window inside the data we already know exists. It is also more than
# 7 days before today, which the slaughter report requires.
SAMPLE_WINDOW = ("2024-06-01", "2024-07-31")


def request(endpoint, from_date, to_date):
    """Request one report window and return the decoded JSON.

    Args:
        endpoint: The API route (for example "/report/8").
        from_date: First day, as YYYY-MM-DD.
        to_date: Last day, as YYYY-MM-DD.

    Returns:
        The decoded response, or None if the API rejected the request.
    """
    response = requests.get(
        BASE_URL + endpoint,
        params={"fromDate": from_date, "toDate": to_date},
        headers={"accept": "application/json"},
        timeout=90,
    )
    time.sleep(1)  # be polite: MLA throttles abusive use
    if not response.ok:
        print(f"    failed ({response.status_code}): {response.text[:200]}")
        return None
    return response.json()


def date_field(record):
    """Return the name of the date column of a record (it differs by report)."""
    for key in record:
        if "date" in key:
            return key
    return None


def check_coverage(name, endpoint):
    """Print how many rows the report has in each sample year."""
    print(f"\n=== {name}: rows per sample year ===")
    for year in SAMPLE_YEARS:
        payload = request(endpoint, f"{year}-01-01", f"{year}-12-31")
        if payload is None:
            continue
        records = payload.get("data", [])
        total = payload.get("total number rows", len(records))
        first = records[0][date_field(records[0])] if records else None
        print(f"  {year}: {total} rows, first date {first}")


def list_names(name, endpoint):
    """Print the distinct names found in the sample window.

    Only the first page (up to 100 rows) is read, so very large windows may
    show just part of the names.
    """
    print(f"\n=== {name}: series found in {SAMPLE_WINDOW[0]} to {SAMPLE_WINDOW[1]} ===")
    payload = request(endpoint, *SAMPLE_WINDOW)
    if payload is None:
        return
    records = payload.get("data", [])
    print(f"  Rows read: {len(records)}")
    if not records:
        return
    print("  Fields:", list(records[0].keys()))
    for key in records[0]:
        if key.endswith(("_name", "_desc")):
            values = sorted({str(r[key]) for r in records})
            print(f"  {key} ({len(values)} values): {values}")
    print("  First 2 records:", records[:2])


def main():
    """Check coverage and series for every report."""
    for name, endpoint in REPORTS.items():
        check_coverage(name, endpoint)
        list_names(name, endpoint)


if __name__ == "__main__":
    main()