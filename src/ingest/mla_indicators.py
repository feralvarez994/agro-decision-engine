"""Download the full history of MLA price indicators, one calendar year at a time.

The MLA Statistics API returns at most 100 records per response and
sometimes times out on large queries. Asking for one year at a time keeps
every request small. Each page is saved as its own file as soon as it
arrives, so an interrupted run resumes where it stopped.
"""

import json
import math
import time
from datetime import date, timedelta
from pathlib import Path

import requests

BASE_URL = "https://api-mlastatistics.mla.com.au"
RAW_DIR = Path("data/raw/mla")

PAGE_SIZE = 100            # maximum records per response, per MLA documentation
INDICATOR_IDS = [0]        # 0 = Eastern Young Cattle Indicator (see the catalogue)
FIRST_YEAR = 2000
# The API rejects today's date, so the newest day we can ask for is yesterday.
YESTERDAY = date.today() - timedelta(days=1)

MAX_ATTEMPTS = 4           # tries per page before giving up
REQUEST_TIMEOUT = 90       # seconds to wait for one response


def year_window(year):
    """Return the (from_date, to_date) strings covering one calendar year.

    The current year is cut at yesterday because the API does not accept
    dates from today onwards.
    """
    start = date(year, 1, 1)
    end = min(date(year, 12, 31), YESTERDAY)
    return start.isoformat(), end.isoformat()


def fetch_page(indicator_id, from_date, to_date, page):
    """Request one page of the indicator price report, retrying on failures.

    Server errors (5xx) and connection problems are usually temporary, so we
    wait and try again. Client errors (4xx) mean our request is wrong, so
    retrying would not help and we stop immediately.

    Args:
        indicator_id: The MLA indicator ID (for example 0).
        from_date: First day of the window, as YYYY-MM-DD.
        to_date: Last day of the window, as YYYY-MM-DD.
        page: The page number inside this window, starting at 1.

    Returns:
        The raw response text (JSON) exactly as the API sent it.
    """
    params = {
        "indicatorID": indicator_id,
        "fromDate": from_date,
        "toDate": to_date,
    }
    # Page 1 is the default, so we only send the parameter from page 2 on.
    if page > 1:
        params["page"] = page

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = requests.get(
                f"{BASE_URL}/report/5",
                params=params,
                headers={"accept": "application/json"},
                timeout=REQUEST_TIMEOUT,
            )
        except requests.exceptions.RequestException as error:
            # No response at all: timeout, dropped connection, etc.
            print(f"  {from_date} page {page}: connection problem ({type(error).__name__})")
        else:
            if response.ok:
                return response.text
            if response.status_code < 500:
                # The request itself is wrong: retrying will not fix it.
                raise RuntimeError(
                    f"Request rejected ({response.status_code}): {response.text[:300]}"
                )
            print(f"  {from_date} page {page}: server error {response.status_code}")

        if attempt < MAX_ATTEMPTS:
            wait = 5 * 3 ** (attempt - 1)  # 5, 15, 45 seconds
            print(f"  waiting {wait}s before attempt {attempt + 1} of {MAX_ATTEMPTS}")
            time.sleep(wait)

    raise RuntimeError(f"{from_date} page {page} failed after {MAX_ATTEMPTS} attempts")


def save_page(path, text):
    """Write a page to disk safely.

    We write to a temporary file first and rename it at the end, so an
    interruption in the middle of writing can never leave a half-written
    page that looks complete.
    """
    temp_path = path.with_suffix(".tmp")
    temp_path.write_text(text, encoding="utf-8")
    temp_path.replace(path)


def download_year(indicator_id, folder, year):
    """Download every page of one calendar year and check it is complete.

    Args:
        indicator_id: The MLA indicator ID to download.
        folder: The folder where this indicator's pages are stored.
        year: The calendar year to download.

    Returns:
        The number of rows saved for that year.
    """
    from_date, to_date = year_window(year)

    # The current year changes every day, so cached pages could be stale.
    # We delete them and download the year again. Past years are reused.
    if year == YESTERDAY.year:
        for old_page in folder.glob(f"{year}_page_*.json"):
            old_page.unlink()

    # The first page also tells us how many rows this window holds.
    first_path = folder / f"{year}_page_001.json"
    if not first_path.exists():
        time.sleep(1)  # be polite: MLA throttles abusive use
        save_page(first_path, fetch_page(indicator_id, from_date, to_date, 1))
    first = json.loads(first_path.read_text(encoding="utf-8"))
    total_rows = first.get("total number rows", 0)
    total_pages = math.ceil(total_rows / PAGE_SIZE)  # round up: 3.65 -> 4

    for page in range(2, total_pages + 1):
        path = folder / f"{year}_page_{page:03d}.json"
        if path.exists():
            continue  # already downloaded in a previous run
        time.sleep(1)
        save_page(path, fetch_page(indicator_id, from_date, to_date, page))

    # Completeness check: what we saved must match what the API announced.
    received = 0
    for path in sorted(folder.glob(f"{year}_page_*.json")):
        received += len(json.loads(path.read_text(encoding="utf-8"))["data"])
    if received != total_rows:
        raise RuntimeError(f"{year}: expected {total_rows} rows but found {received}")

    print(f"  {year}: {received} rows")
    return received


def download_indicator(indicator_id):
    """Download every year of one indicator into its own folder.

    Args:
        indicator_id: The MLA indicator ID to download.
    """
    folder = RAW_DIR / f"report5_indicator{indicator_id}_by_year"
    folder.mkdir(parents=True, exist_ok=True)
    print(f"Indicator {indicator_id}:")

    total = 0
    for year in range(FIRST_YEAR, YESTERDAY.year + 1):
        total += download_year(indicator_id, folder, year)
    print(f"Indicator {indicator_id}: complete, {total} rows saved in {folder}")


def main():
    """Download every indicator listed in INDICATOR_IDS."""
    for indicator_id in INDICATOR_IDS:
        download_indicator(indicator_id)


if __name__ == "__main__":
    main()