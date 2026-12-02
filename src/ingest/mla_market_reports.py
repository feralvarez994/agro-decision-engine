"""Download three MLA market reports year by year and save the raw pages.

Reports (from the MLA report catalogue):
- /report/8  US cattle prices (weekly, several price series)
- /report/9  US imported beef prices (weekly, several price series)
- /report/1  Australian red meat exports (monthly, by country)

Same approach as the EYCI download: one calendar year per request window.
Retries, the page cache and the completeness check are in mla_pages.py.
"""

from datetime import date, timedelta
from pathlib import Path

import mla_pages

BASE_URL = "https://api-mlastatistics.mla.com.au"
RAW_DIR = Path("data/raw/mla")

# Local name -> API route. The name is used for the output folder.
REPORTS = {
    "us_cattle": "/report/8",
    "us_imported_beef": "/report/9",
    "exports": "/report/1",
}

FIRST_YEAR = 2000
# The API rejects today's date, so the newest day we can ask for is yesterday.
YESTERDAY = date.today() - timedelta(days=1)


def year_window(year):
    """Return the (from_date, to_date) strings covering one calendar year.

    The current year is cut at yesterday because the API does not accept
    dates from today onwards.
    """
    start = date(year, 1, 1)
    end = min(date(year, 12, 31), YESTERDAY)
    return start.isoformat(), end.isoformat()


def fetch_page(endpoint, from_date, to_date, page):
    """Request one page of a report.

    Args:
        endpoint: The API route, for example "/report/8".
        from_date: First day of the window, as YYYY-MM-DD.
        to_date: Last day of the window, as YYYY-MM-DD.
        page: The page number inside this window, starting at 1.

    Returns:
        The raw response text (JSON) exactly as the API sent it.
    """
    params = {"fromDate": from_date, "toDate": to_date}
    # Page 1 is the default, so we only send the parameter from page 2 on.
    if page > 1:
        params["page"] = page
    return mla_pages.get_with_retry(
        BASE_URL + endpoint, params, f"{endpoint} {from_date} page {page}"
    )


def download_year(endpoint, folder, year):
    """Download one calendar year if its cache is missing or stale.

    See mla_pages.download_year: the existing pages are only replaced once
    the whole year has arrived and passed the completeness check.

    Returns:
        The number of rows saved for that year.
    """
    from_date, to_date = year_window(year)
    return mla_pages.download_year(
        lambda page: fetch_page(endpoint, from_date, to_date, page),
        folder, year, to_date, YESTERDAY.year,
    )


def download_report(name, endpoint):
    """Download every year of one report into its own folder.

    Args:
        name: Local name of the report (used for the folder).
        endpoint: The API route of the report.
    """
    folder = RAW_DIR / f"{name}_by_year"
    folder.mkdir(parents=True, exist_ok=True)
    print(f"\n{name} ({endpoint}):")

    total = 0
    for year in range(FIRST_YEAR, YESTERDAY.year + 1):
        total += download_year(endpoint, folder, year)
    print(f"{name}: complete, {total} rows saved in {folder}")


def main():
    """Download every report listed in REPORTS."""
    for name, endpoint in REPORTS.items():
        download_report(name, endpoint)


if __name__ == "__main__":
    main()