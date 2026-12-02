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


def download(url):
    """Download one file into RAW_DIR unless it already exists.

    Args:
        url: The full address of the file.

    Returns:
        True if the file is available locally after the call.
    """
    path = RAW_DIR / url.rsplit("/", 1)[-1]
    if path.exists():
        print(f"already have {path.name}")
        return True

    # Some sites reject requests without a browser-like identification.
    response = requests.get(
        url, headers={"User-Agent": "Mozilla/5.0 (data project)"}, timeout=60
    )
    time.sleep(1)  # be polite
    content_type = response.headers.get("Content-Type", "")
    if response.status_code != 200 or "text/html" in content_type:
        print(f"NOT available: {url} (status {response.status_code})")
        return False

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    path.write_bytes(response.content)  # save exactly as received
    print(f"saved {path.name} ({len(response.content) // 1024} KB)")
    return True


def main():
    """Try every candidate file and print a summary."""
    urls = [HIST_URL.format(name=n) for n in HIST_NAMES] + [CURRENT_URL]
    ok = sum(download(u) for u in urls)
    print(f"\n{ok} of {len(urls)} files available in {RAW_DIR}")
    print("Check the load step below: it reports which years are covered.")


if __name__ == "__main__":
    main()