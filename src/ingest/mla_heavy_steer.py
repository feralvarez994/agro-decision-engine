"""Download the full history of the National Heavy Steer Indicator (MLA indicator 4).

Reuses the year-by-year download of mla_indicators.py, which saves each page as
its own file, so an interrupted run continues where it stopped. The files go
to their own folder (report5_indicator4_by_year) and do not touch the EYCI files.
"""

from mla_indicators import download_indicator

HEAVY_STEER_ID = 4

if __name__ == "__main__":
    download_indicator(HEAVY_STEER_ID)