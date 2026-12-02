"""Download the RBA daily exchange-rate files (AUD/USD is one column in them).

The RBA publishes daily exchange rates in several files, one per period, plus
the current table. We try the most likely file names and report which ones
could be downloaded. If a file is missing, download it by hand from
https://www.rba.gov.au/statistics/historical-data.html (section "Exchange
Rates", daily files) and save it in the same folder.
"""

import time
from pathlib import Path

import requests

RAW_DIR = Path("data/raw/rba")
HIST_URL = "https://www.rba.gov.au/statistics/tables/xls-hist/{name}.xls"
CURRENT_URL = "https://www.rba.gov.au/statistics/tables/csv/f11.1-data.csv"

# Historical files, named after the period they cover. These names come from
# an older snapshot of the RBA page, so some may no longer exist.
HIST_NAMES = [
    "1999-2002", "2003-2006", "2007-2009", "2010-2013",
    "2014-2017", "2018-2022", "2018-current",
]


def is_updated_by_rba(url):
    """Tell whether the RBA keeps adding data to this file.

    The current table and the "...-current" historical file grow every day,
    so a local copy goes stale. The closed periods (for example 2010-2013)
    never change and are downloaded only once.
    """
    return url == CURRENT_URL or "current" in url.rsplit("/", 1)[-1]


def download(url):
    """Make one file available in RAW_DIR, downloading it if needed.

    Closed periods are downloaded only if missing. Files that the RBA keeps
    updating are downloaded on every run. A new copy is written through a
    temporary file, so a failed download leaves the previous copy intact.

    Args:
        url: The full address of the file.

    Returns:
        True if a fresh or still-valid copy is available locally, False if the
        download failed (a stale copy of an updated file may remain).
    """
    path = RAW_DIR / url.rsplit("/", 1)[-1]
    if path.exists() and not is_updated_by_rba(url):
        print(f"already have {path.name}")
        return True

    try:
        # Some sites reject requests without a browser-like identification.
        response = requests.get(
            url, headers={"User-Agent": "Mozilla/5.0 (data project)"}, timeout=60
        )
    except requests.exceptions.RequestException as error:
        print(f"NOT available: {url} (connection problem: {type(error).__name__})")
        return False
    time.sleep(1)  # be polite
    content_type = response.headers.get("Content-Type", "")
    if response.status_code != 200 or "text/html" in content_type:
        print(f"NOT available: {url} (status {response.status_code})")
        return False

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(path.name + ".tmp")
    temp_path.write_bytes(response.content)  # save exactly as received
    temp_path.replace(path)
    print(f"saved {path.name} ({len(response.content) // 1024} KB)")
    return True


def main():
    """Try every candidate file, print a summary and fail if the current table is stale.

    Some historical names may no longer exist on the RBA site, so a missing
    historical file is only reported. The current table holds the newest
    rates: if it cannot be downloaded the run fails, so a stale exchange rate
    is never used without notice.
    """
    hist_urls = [HIST_URL.format(name=n) for n in HIST_NAMES]
    ok = sum(download(u) for u in hist_urls)
    current_ok = download(CURRENT_URL)
    print(f"\n{ok + current_ok} of {len(hist_urls) + 1} files available in {RAW_DIR}")
    if not current_ok:
        raise RuntimeError(
            f"Could not download the current table {CURRENT_URL}. Any local copy "
            "was kept but is stale: retry later or download it by hand."
        )
    print("Check the load step below: it reports which years are covered.")


if __name__ == "__main__":
    main()
