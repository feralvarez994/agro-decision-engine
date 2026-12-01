"""Probe the MLA indicator price report with one small request.

We do not know yet how pagination works or what the price records look
like, so this script makes ONE request, saves the raw response and prints
its structure. Once we understand it, we write the full download.
"""

from datetime import date, timedelta
from pathlib import Path

import requests

BASE_URL = "https://api-mlastatistics.mla.com.au"
RAW_DIR = Path("data/raw/mla")

INDICATOR_ID = 0           # Eastern Young Cattle Indicator
FROM_DATE = "2000-01-01"   # assumed format: YYYY-MM-DD
TO_DATE = (date.today() - timedelta(days=1)).isoformat()


def main():
    """Request one page of indicator prices, save it and print its shape."""
    # requests turns this dictionary into "?indicatorID=0&fromDate=...".
    params = {
        "indicatorID": INDICATOR_ID,
        "fromDate": FROM_DATE,
        "toDate": TO_DATE,
    }
    response = requests.get(
        f"{BASE_URL}/report/5",
        params=params,
        headers={"accept": "application/json"},
        timeout=60,
    )

    print("Status code:", response.status_code)
    print("Request URL:", response.url)

    # If the API rejected the request, show its message and stop here.
    # (response.ok is True for status codes 200-399.)
    if not response.ok:
        print("Error response:", response.text[:500])
        return

    # Save exactly what the API returned.
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = RAW_DIR / f"report5_indicator{INDICATOR_ID}_probe_{TO_DATE}.json"
    path.write_text(response.text, encoding="utf-8")
    print("Saved to:", path)

    payload = response.json()
    print("Top-level keys:", list(payload.keys()))

    # Print every key except the data and the legal disclaimer. This is where
    # pagination information such as "total number rows" should appear.
    for key, value in payload.items():
        if key not in ("data", "Disclaimer"):
            print(f"{key}: {value}")

    records = payload.get("data", [])
    print("Records in this response:", len(records))
    print("First 3 records:")
    for record in records[:3]:
        print("  ", record)
    # The last record tells us whether results come oldest-first or newest-first.
    if records:
        print("Last record:", records[-1])


if __name__ == "__main__":
    main()