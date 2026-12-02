"""Download the full history of MLA price indicators, one calendar year at a time.

The MLA Statistics API returns at most 100 records per response and
sometimes times out on large queries. Asking for one year at a time keeps
every request small. Retries, the page cache and the completeness check are
in mla_pages.py, shared with mla_market_reports.py.
"""

from datetime import date, timedelta
from pathlib import Path

import mla_pages

BASE_URL = "https://api-mlastatistics.mla.com.au"
RAW_DIR = Path("data/raw/mla")

INDICATOR_IDS = [0]        # 0 = Eastern Young Cattle Indicator (see the catalogue)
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


def fetch_page(indicator_id, from_date, to_date, page):
    """Request one page of the indicator price report (report 5).

    Args:
        indicator_id: The MLA indicator ID (for example 0).
        from_date: First day of the window, as YYYY-MM-DD.
        to_date: Last day of the window, as YYYY-MM-DD.
        page: The page number inside this window, starting at 1.

    Returns:
        The raw response text (JSON) exactly as the API sent it.
    """
    params = {"indicatorID": indicator_id, "fromDate": from_date, "toDate": to_date}
    # Page 1 is the default, so we only send the parameter from page 2 on.
    if page > 1:
        params["page"] = page
    return mla_pages.get_with_retry(
        f"{BASE_URL}/report/5", params, f"indicator {indicator_id} {from_date} page {page}"
    )


def download_year(indicator_id, folder, year):
    """Download one calendar year if its cache is missing or stale.

    See mla_pages.download_year: the existing pages are only replaced once
    the whole year has arrived and passed the completeness check.

    Returns:
        The number of rows saved for that year.
    """
    from_date, to_date = year_window(year)
    return mla_pages.download_year(
        lambda page: fetch_page(indicator_id, from_date, to_date, page),
        folder, year, to_date, YESTERDAY.year,
    )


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