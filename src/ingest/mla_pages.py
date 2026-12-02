"""Shared download logic for the MLA Statistics API: retries and the yearly page cache.

Used by mla_indicators.py and mla_market_reports.py, which only differ in the
API route and parameters.

How a year is cached in a report folder:
- YYYY_page_NNN.json: the pages, exactly as the API sent them. The loaders in
  src/load read only these files.
- YYYY_manifest.json: the window that was downloaded (to_date) and the number
  of rows. It tells whether the year was still in progress when it was saved.

A year is downloaded into a staging subfolder first. The pages in the report
folder are only replaced once the whole year has arrived and passed the
completeness check, so a failed run never leaves a partial or empty year.
"""

import json
import math
import shutil
import time
from datetime import date

import requests

PAGE_SIZE = 100            # maximum records per response, per MLA documentation
MAX_ATTEMPTS = 4           # tries per page before giving up
REQUEST_TIMEOUT = 90       # seconds to wait for one response
# 408 (timeout) and 429 (too many requests) are temporary: the same request
# can succeed later. Any other 4xx means the request itself is wrong.
RETRYABLE_STATUS = {408, 429}
MAX_RETRY_AFTER = 300      # never wait longer than this for one retry, in seconds


def retry_wait(response, attempt):
    """Return how many seconds to wait before the next attempt.

    The server's Retry-After header wins if it gives a number of seconds;
    otherwise the wait grows 5, 15, 45 seconds.
    """
    header = response.headers.get("Retry-After", "") if response is not None else ""
    if header.strip().isdigit():
        return min(int(header), MAX_RETRY_AFTER)
    return 5 * 3 ** (attempt - 1)


def get_with_retry(url, params, label):
    """Request one page, retrying on temporary failures.

    Retried: connection problems, server errors (5xx), 408 and 429.
    Not retried: any other 4xx, because the request itself is wrong.

    Args:
        url: Full address of the API route.
        params: Query parameters.
        label: Short text used in the progress messages.

    Returns:
        The raw response text (JSON) exactly as the API sent it.
    """
    for attempt in range(1, MAX_ATTEMPTS + 1):
        response = None
        try:
            response = requests.get(
                url, params=params,
                headers={"accept": "application/json"},
                timeout=REQUEST_TIMEOUT,
            )
        except requests.exceptions.RequestException as error:
            print(f"  {label}: connection problem ({type(error).__name__})")
        else:
            if response.ok:
                return response.text
            if response.status_code < 500 and response.status_code not in RETRYABLE_STATUS:
                raise RuntimeError(
                    f"Request rejected ({response.status_code}): {response.text[:300]}"
                )
            print(f"  {label}: temporary error {response.status_code}")

        if attempt < MAX_ATTEMPTS:
            wait = retry_wait(response, attempt)
            print(f"  waiting {wait}s before attempt {attempt + 1} of {MAX_ATTEMPTS}")
            time.sleep(wait)

    raise RuntimeError(f"{label} failed after {MAX_ATTEMPTS} attempts")


def save_text(path, text):
    """Write a file through a temporary file, so it is never half-written."""
    temp_path = path.with_suffix(".tmp")
    temp_path.write_text(text, encoding="utf-8")
    temp_path.replace(path)


def read_page(path):
    """Return the records of one saved page, checking its structure."""
    content = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(content.get("data"), list):
        raise RuntimeError(f"{path.name}: the answer has no 'data' list")
    return content


def cache_is_complete(folder, year, current_year):
    """Tell whether the cached pages of a year can be reused without downloading.

    - With a manifest: only if it was saved after the year ended (to_date is
      31 December). A year saved while in progress is downloaded again, also
      after the year has ended, so its last months are not lost.
    - Without a manifest (pages saved by an older version of this code): the
      years that ended more than a year ago are trusted; the previous and the
      current year are downloaded again once, which writes a manifest.
    """
    if not list(folder.glob(f"{year}_page_*.json")):
        return False
    manifest_path = folder / f"{year}_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        return manifest.get("to_date") == f"{year}-12-31"
    return year < current_year - 1


def count_rows(folder, year):
    """Return the number of records in the cached pages of a year."""
    return sum(len(read_page(p)["data"]) for p in sorted(folder.glob(f"{year}_page_*.json")))


def download_year(fetch, folder, year, to_date, current_year):
    """Download every page of one year and replace the cache only if it is complete.

    Args:
        fetch: Function that takes a page number and returns the raw JSON text
            of that page for this year's window.
        folder: The report folder where the pages are kept.
        year: The calendar year to download.
        to_date: Last day of the window (YYYY-MM-DD), saved in the manifest.
        current_year: The year of the newest day the API accepts.

    Returns:
        The number of rows saved for that year.
    """
    if cache_is_complete(folder, year, current_year):
        rows = count_rows(folder, year)
        print(f"  {year}: {rows} rows (cached)")
        return rows

    # Pages go to a staging folder named after the window, so an interrupted
    # run resumes there, and a staging folder of an older window is not reused.
    staging = folder / f".staging_{year}_{to_date}"
    staging.mkdir(parents=True, exist_ok=True)

    def get_page(number):
        path = staging / f"{year}_page_{number:03d}.json"
        if not path.exists():
            time.sleep(1)  # be polite: MLA throttles abusive use
            save_text(path, fetch(number))
        return read_page(path)

    # The first page tells how many rows the window holds. If the API does not
    # say it, or says 0, the year cannot be checked and is not accepted.
    first = get_page(1)
    total_rows = first.get("total number rows")
    if not isinstance(total_rows, int) or total_rows <= 0:
        raise RuntimeError(
            f"{year}: the API did not report a positive 'total number rows' "
            f"(got {total_rows!r}); nothing was replaced"
        )
    total_pages = math.ceil(total_rows / PAGE_SIZE)  # round up: 3.65 -> 4

    received = len(first["data"])
    for number in range(2, total_pages + 1):
        received += len(get_page(number)["data"])
    if received != total_rows:
        raise RuntimeError(
            f"{year}: expected {total_rows} rows but received {received}; nothing was replaced"
        )

    # The year is complete: move the new pages in, then remove old pages that
    # the new download does not have, then record the window in the manifest.
    new_names = set()
    for path in sorted(staging.glob(f"{year}_page_*.json")):
        path.replace(folder / path.name)
        new_names.add(path.name)
    for old_page in folder.glob(f"{year}_page_*.json"):
        if old_page.name not in new_names:
            old_page.unlink()
    manifest = {"year": year, "to_date": to_date, "total_rows": total_rows,
                "downloaded_on": date.today().isoformat()}
    save_text(folder / f"{year}_manifest.json", json.dumps(manifest, indent=2))

    # Remove this staging folder and any left over from older windows.
    for leftover in folder.glob(f".staging_{year}_*"):
        shutil.rmtree(leftover, ignore_errors=True)

    print(f"  {year}: {received} rows")
    return received
