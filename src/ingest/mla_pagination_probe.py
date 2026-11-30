"""Find out how pagination works in the MLA Statistics API.

The indicator report holds 9,645 rows but returns at most 100 per response.
The API documentation says to iterate through pages but the catalogue does
not name the page parameter. This script tries a few likely names and
reports which one returns different records than the first page.
"""

import time
from datetime import date, timedelta

import requests

BASE_URL = "https://api-mlastatistics.mla.com.au"
ENDPOINT = "/report/5"

BASE_PARAMS = {
    "indicatorID": 0,
    "fromDate": "2000-01-01",
    # The API rejects today's date, so we ask up to yesterday.
    "toDate": (date.today() - timedelta(days=1)).isoformat(),
}

# Likely names for the page parameter. These are guesses to be tested.
CANDIDATE_NAMES = ["page", "pageNumber", "pageNo", "page_number"]


def first_date(params):
    """Request one page and return the date of its first record.

    Args:
        params: The query parameters to send.

    Returns:
        The calendar_date of the first record, or None if the request failed
        or returned no records.
    """
    response = requests.get(
        BASE_URL + ENDPOINT,
        params=params,
        headers={"accept": "application/json"},
        timeout=60,
    )
    if not response.ok:
        print("  request failed:", response.status_code, response.text[:200])
        return None
    records = response.json().get("data", [])
    return records[0]["calendar_date"] if records else None


def main():
    """Compare page 1 with page 2 for each candidate parameter name."""
    baseline = first_date(BASE_PARAMS)
    print("Page 1 starts at:", baseline)
    print("If page 2 works it should start at 2000-04-10.\n")

    for name in CANDIDATE_NAMES:
        # {**BASE_PARAMS, name: 2} copies the base parameters and adds one more.
        result = first_date({**BASE_PARAMS, name: 2})
        print(f"{name}=2 -> first date: {result}")
        if result and result != baseline:
            print(f"  -> '{name}' returns different records: it looks like the page parameter")
        time.sleep(1)  # be polite to the API


if __name__ == "__main__":
    main()