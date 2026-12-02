"""Check how much history each MLA price indicator has, one year at a time.

A first version asked for the whole history at once and failed: the MLA server
times out on the last pages of very large windows (the same thing happened
when downloading the EYCI). Here we request small one-year windows instead.

For every indicator we sample a few years and report how many rows each has and
the first date found in it. A year with 0 rows means the indicator does not
exist yet; a year with fewer rows than days means it starts mid-year or has
gaps. We also read the newest records to see the last date.
"""

import math
import time
from datetime import date, timedelta

import pandas as pd
import requests

BASE_URL = "https://api-mlastatistics.mla.com.au"
PAGE_SIZE = 100  # maximum records per response, per MLA documentation

# Indicator ID -> name, taken from the MLA indicator catalogue.
INDICATORS = {
    4: "National Heavy Steer Indicator",
    2: "National Restocker Yearling Steer Indicator",
    3: "National Feeder Steer Indicator",
    14: "National Young Cattle Indicator",
}

SAMPLE_YEARS = [2000, 2005, 2010, 2015, 2020, 2025]
# The API rejects today's date, so the newest day we can ask for is yesterday.
YESTERDAY = date.today() - timedelta(days=1)


def fetch(indicator_id, from_date, to_date, page):
    """Request one page of an indicator, retrying on temporary server errors.

    Args:
        indicator_id: The MLA indicator ID.
        from_date: First day of the window, as YYYY-MM-DD.
        to_date: Last day of the window, as YYYY-MM-DD.
        page: The page number inside the window, starting at 1.

    Returns:
        The decoded JSON response.
    """
    params = {"indicatorID": indicator_id, "fromDate": from_date, "toDate": to_date}
    # Page 1 is the default, so we only send the parameter from page 2 on.
    if page > 1:
        params["page"] = page

    for attempt in range(1, 5):
        try:
            response = requests.get(
                f"{BASE_URL}/report/5",
                params=params,
                headers={"accept": "application/json"},
                timeout=90,
            )
        except requests.exceptions.RequestException as error:
            print(f"  connection problem ({type(error).__name__})")
        else:
            if response.ok:
                time.sleep(1)  # be polite: MLA throttles abusive use
                return response.json()
            if response.status_code < 500:
                # The request itself is wrong: retrying will not fix it.
                raise RuntimeError(f"Rejected ({response.status_code}): {response.text[:300]}")
            print(f"  server error {response.status_code}")
        if attempt < 4:
            time.sleep(5 * 3 ** (attempt - 1))  # wait 5, 15, 45 seconds
    raise RuntimeError(f"Indicator {indicator_id} {from_date} page {page} failed")


def probe_year(indicator_id, year):
    """Return the number of rows and the first date of one indicator in one year.

    Args:
        indicator_id: The MLA indicator ID.
        year: The calendar year to sample.
    """
    start = date(year, 1, 1).isoformat()
    end = min(date(year, 12, 31), YESTERDAY).isoformat()
    page = fetch(indicator_id, start, end, 1)
    total = page.get("total number rows", len(page["data"]))
    if total == 0:
        return {"rows": 0, "first_date": "-", "units": "-"}
    return {
        "rows": total,
        "first_date": page["data"][0]["calendar_date"],
        "units": page["data"][0]["indicator_units"],
    }


def probe_latest(indicator_id):
    """Return the newest date available for one indicator.

    We request the current year and read its last page. If the records are
    sorted from oldest to newest (as they were for the EYCI), the last record
    of the last page is the newest one.
    """
    start = date(YESTERDAY.year, 1, 1).isoformat()
    first = fetch(indicator_id, start, YESTERDAY.isoformat(), 1)
    total = first.get("total number rows", len(first["data"]))
    last_page = max(1, math.ceil(total / PAGE_SIZE))
    last = first if last_page == 1 else fetch(indicator_id, start, YESTERDAY.isoformat(), last_page)
    return last["data"][-1]["calendar_date"] if last["data"] else "-"


def main():
    """Probe every indicator and print the summary tables."""
    records = []
    latest = {}
    for indicator_id, name in INDICATORS.items():
        label = f"{indicator_id} {name}"
        print(f"Probing {label}...")
        for year in SAMPLE_YEARS:
            try:
                result = probe_year(indicator_id, year)
            except RuntimeError as error:
                print(f"  {year}: {error}")
                result = {"rows": None, "first_date": "failed", "units": "-"}
            records.append({"indicator": label, "year": year, **result})
        try:
            latest[label] = probe_latest(indicator_id)
        except RuntimeError as error:
            print(f"  latest: {error}")
            latest[label] = "failed"

    table = pd.DataFrame(records)
    print("\nRows in each sampled year (a full year has about 365):")
    print(table.pivot(index="indicator", columns="year", values="rows").to_string())
    print("\nFirst date found in each sampled year:")
    print(table.pivot(index="indicator", columns="year", values="first_date").to_string())
    print("\nUnits:")
    print(table.groupby("indicator")["units"].agg(lambda s: next((u for u in s if u != "-"), "-")).to_string())
    print("\nNewest date found:")
    for label, newest in latest.items():
        print(f"  {label}: {newest}")


if __name__ == "__main__":
    main()