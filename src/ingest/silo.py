"""Download daily climate data from the SILO API and save it as raw CSV files.

SILO (Scientific Information for Land Owners) is a Queensland Government
climate database. The "Data Drill" endpoint returns interpolated daily data
for any point on a ~5 km grid covering Australia.

Raw means we save the response exactly as received. Cleaning happens later.
"""

import os
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import requests

# The web address of the SILO Data Drill service.
BASE_URL = "https://www.longpaddock.qld.gov.au/cgi-bin/silo/DataDrillDataset.php"

# Folder where the raw files are saved. It is inside data/, which .gitignore
# excludes, so downloaded data never gets uploaded to GitHub.
RAW_DIR = Path("data/raw/silo")

# Grid points to download, as (latitude, longitude).
# SILO only accepts values that are multiples of 0.05 degrees.
# These are example locations that we can change later.
LOCATIONS = {
    "central_qld": (-23.40, 150.50),
    "riverina_nsw": (-35.10, 147.35),
}

START_DATE = "20000101"  # format YYYYMMDD, as required by the API
# SILO data is available up to yesterday, so we use today minus one day.
END_DATE = (date.today() - timedelta(days=1)).strftime("%Y%m%d")

# A temporary server problem (status 429 or 5xx, a timeout or a dropped
# connection) is retried, waiting RETRY_WAIT_SECONDS x attempt in between.
MAX_ATTEMPTS = 3
RETRY_WAIT_SECONDS = 10


def expected_rows(start=None, finish=None):
    """Number of days from start to finish, both included (one row per day)."""
    start = datetime.strptime(start or START_DATE, "%Y%m%d").date()
    finish = datetime.strptime(finish or END_DATE, "%Y%m%d").date()
    return (finish - start).days + 1


def get_with_retries(params):
    """Send the request, retrying temporary failures. Other client errors
    (for example 401 or 404) are raised at once: repeating will not help."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = requests.get(BASE_URL, params=params, timeout=120)
            temporary = response.status_code == 429 or response.status_code >= 500
            if not temporary or attempt == MAX_ATTEMPTS:
                response.raise_for_status()
                return response
            reason = f"status {response.status_code}"
        except (requests.ConnectionError, requests.Timeout) as exc:
            if attempt == MAX_ATTEMPTS:
                raise
            reason = type(exc).__name__
        print(f"  {reason}, retrying ({attempt + 1} of {MAX_ATTEMPTS})")
        time.sleep(RETRY_WAIT_SECONDS * attempt)


def fetch_point(name, lat, lon, email):
    """Download the daily climate series for one location and save it as CSV.

    Args:
        name: A label for the location, used in the output file name.
        lat: Latitude of the grid point (multiple of 0.05).
        lon: Longitude of the grid point (multiple of 0.05).
        email: Your email address. SILO requires it as the "username".
    """
    # These are the query parameters the API expects. requests turns this
    # dictionary into the "?lat=...&lon=..." part of the web address.
    params = {
        "lat": f"{lat:.2f}",
        "lon": f"{lon:.2f}",
        "start": START_DATE,
        "finish": END_DATE,
        "format": "csv",
        "comment": "RXN",  # variables to request: R = rain, X = max temp, N = min temp
        "username": email,
        "password": "apirequest",  # any alphanumeric string works for Data Drill
    }

    # Send the request (temporary server errors are retried). If it still
    # fails, stop here with a clear message instead of saving a broken file.
    response = get_with_retries(params)

    # A complete answer has a header and one row per requested day. Anything
    # shorter (a cut connection, an error page sent with status 200) is
    # rejected and nothing is written.
    rows = [line for line in response.text.splitlines()[1:] if line.strip()]
    expected = expected_rows()
    if len(rows) != expected:
        raise ValueError(f"{name}: SILO answered {len(rows)} rows, expected {expected} "
                         f"(one per day from {START_DATE} to {END_DATE}); file not saved")

    RAW_DIR.mkdir(parents=True, exist_ok=True)  # create the folder if missing
    path = RAW_DIR / f"{name}_{START_DATE}_{END_DATE}.csv"
    path.write_text(response.text, encoding="utf-8")  # save exactly as received

    lines = response.text.splitlines()
    print(f"{name}: saved to {path} ({len(lines)} lines)")
    print("First lines:")
    print("\n".join(lines[:5]))


def main():
    """Read the email from the environment and download every location."""
    # An environment variable keeps your email out of the code, so it is
    # never uploaded to a public GitHub repository.
    email = os.environ.get("SILO_EMAIL")
    if not email:
        sys.exit("Missing environment variable SILO_EMAIL")

    for name, (lat, lon) in LOCATIONS.items():
        fetch_point(name, lat, lon, email)


# This block runs only when you execute the file directly
# (python src\ingest\silo.py), not when another file imports it.
if __name__ == "__main__":
    main()
    