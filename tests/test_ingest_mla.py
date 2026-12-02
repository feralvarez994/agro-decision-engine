"""Ingest of MLA indicators: cache, partial downloads and API errors.

All tests run offline: fetch_page / requests.get are replaced by fakes and
pages are written to pytest's tmp_path.
"""

import json
from datetime import date

import pytest

import mla_indicators as m
import mla_pages


def page(total, n_rows, first_date="2026-01-01"):
    return json.dumps({"total number rows": total,
                       "data": [{"calendar_date": first_date}] * n_rows})


@pytest.fixture
def no_sleep(monkeypatch):
    monkeypatch.setattr(mla_pages.time, "sleep", lambda seconds: None)


def test_alta1_previous_year_is_refreshed_after_new_year(tmp_path, monkeypatch, no_sleep):
    """ALTA 1 - mla_indicators.py:122-131.

    2026 was cached in mid-June (1 row). On 2027-01-04 2026 is a "past year",
    so the stale cache is reused forever and Jun-Dec 2026 is silently missing.
    """
    (tmp_path / "2026_page_001.json").write_text(page(1, 1, "2026-06-14"))
    monkeypatch.setattr(m, "YESTERDAY", date(2027, 1, 4))
    calls = []

    def fake_fetch(*args):
        calls.append(args)
        return page(250, 100) if args[3] == 1 else page(250, 100 if args[3] == 2 else 50)

    monkeypatch.setattr(m, "fetch_page", fake_fetch)
    m.download_year(4, tmp_path, 2026)
    assert calls, "2026 was not downloaded again after the year ended (stale cache reused)"


def test_alta2_failed_refresh_keeps_previous_pages(tmp_path, monkeypatch, no_sleep):
    """ALTA 2 - mla_indicators.py:122-124.

    The current year's pages are deleted BEFORE the new download. If the API
    then fails, the year is left empty or partial on disk and the loader
    (mla_to_duckdb.py:33-35) loads it as if it were complete.
    """
    (tmp_path / "2026_page_001.json").write_text(page(150, 100))
    (tmp_path / "2026_page_002.json").write_text(page(150, 50))
    monkeypatch.setattr(m, "YESTERDAY", date(2026, 12, 2))

    def api_down(*args):
        raise RuntimeError("API down")

    monkeypatch.setattr(m, "fetch_page", api_down)
    with pytest.raises(RuntimeError):
        m.download_year(4, tmp_path, 2026)
    assert sorted(p.name for p in tmp_path.glob("2026_page_*.json")) == [
        "2026_page_001.json", "2026_page_002.json"
    ], "a failed refresh deleted the previous good pages"


def test_alta2_partial_refresh_does_not_leave_partial_year(tmp_path, monkeypatch, no_sleep):
    """ALTA 2 (variant): page 1 arrives, page 2 fails -> only page 1 on disk."""
    monkeypatch.setattr(m, "YESTERDAY", date(2026, 12, 2))

    def flaky(indicator_id, from_date, to_date, page_number):
        if page_number == 1:
            return page(150, 100)
        raise RuntimeError("Request rejected (429)")

    monkeypatch.setattr(m, "fetch_page", flaky)
    with pytest.raises(RuntimeError):
        m.download_year(4, tmp_path, 2026)
    assert not list(tmp_path.glob("2026_page_*.json")), (
        "a partial year was left on disk; the loader would treat it as complete")


class FakeResponse:
    def __init__(self, status, text=""):
        self.status_code = status
        self.text = text
        self.ok = status < 400
        self.headers = {"Retry-After": "1"} if status == 429 else {}


def test_media5_http_429_is_retried(monkeypatch, no_sleep):
    """MEDIA 5 - mla_indicators.py:80-84. Every status < 500 aborts, 429 too."""
    responses = iter([FakeResponse(429), FakeResponse(200, '{"data": []}')])
    monkeypatch.setattr(mla_pages.requests, "get", lambda *a, **k: next(responses))
    assert m.fetch_page(4, "2026-01-01", "2026-12-01", 1) == '{"data": []}'


def test_media6_empty_answer_is_not_a_success(tmp_path, monkeypatch, no_sleep):
    """MEDIA 6 - mla_indicators.py:132-133.

    No "total number rows" and empty data -> total 0, received 0, the
    completeness check passes and the empty past year is cached forever.
    """
    monkeypatch.setattr(m, "YESTERDAY", date(2026, 12, 2))
    monkeypatch.setattr(m, "fetch_page", lambda *a: json.dumps({"data": []}))
    with pytest.raises(RuntimeError):
        m.download_year(4, tmp_path, 2015)


def test_media6_missing_total_is_not_a_success(tmp_path, monkeypatch, no_sleep):
    """MEDIA 6 (variant): a full first page without the total key is a truncation risk."""
    monkeypatch.setattr(m, "YESTERDAY", date(2026, 12, 2))
    monkeypatch.setattr(m, "fetch_page", lambda *a: json.dumps({"data": [{}] * 100}))
    with pytest.raises(RuntimeError):
        m.download_year(4, tmp_path, 2015)


# --- Behaviour of the fix (mla_pages.py) that the audit tests do not cover ---

def test_complete_year_with_manifest_is_not_downloaded(tmp_path, monkeypatch, no_sleep):
    """A year saved after it ended (manifest to_date = 31 Dec) is reused."""
    (tmp_path / "2025_page_001.json").write_text(page(1, 1))
    (tmp_path / "2025_manifest.json").write_text(json.dumps({"to_date": "2025-12-31"}))
    monkeypatch.setattr(m, "YESTERDAY", date(2026, 12, 2))
    monkeypatch.setattr(m, "fetch_page", lambda *a: pytest.fail("should not download"))
    assert m.download_year(4, tmp_path, 2025) == 1


def test_year_saved_in_progress_is_downloaded_again(tmp_path, monkeypatch, no_sleep):
    """A manifest with to_date before 31 Dec means the year was in progress."""
    (tmp_path / "2025_page_001.json").write_text(page(1, 1))
    (tmp_path / "2025_manifest.json").write_text(json.dumps({"to_date": "2025-06-14"}))
    monkeypatch.setattr(m, "YESTERDAY", date(2026, 12, 2))
    monkeypatch.setattr(m, "fetch_page", lambda *a: page(2, 2))
    assert m.download_year(4, tmp_path, 2025) == 2
    manifest = json.loads((tmp_path / "2025_manifest.json").read_text())
    assert manifest["to_date"] == "2025-12-31"
    assert not list(tmp_path.glob(".staging_*")), "staging folder left behind"


def test_interrupted_download_resumes_from_staging(tmp_path, monkeypatch, no_sleep):
    """Pages already in staging are not requested again."""
    monkeypatch.setattr(m, "YESTERDAY", date(2026, 12, 2))
    staging = tmp_path / ".staging_2026_2026-12-02"
    staging.mkdir()
    (staging / "2026_page_001.json").write_text(page(150, 100))
    requested = []
    monkeypatch.setattr(m, "fetch_page", lambda *a: requested.append(a[3]) or page(150, 50))
    assert m.download_year(4, tmp_path, 2026) == 150
    assert requested == [2]


def test_client_error_other_than_429_is_not_retried(monkeypatch, no_sleep):
    """A 400 means the request is wrong: fail at once, without retrying."""
    calls = []
    monkeypatch.setattr(mla_pages.requests, "get",
                        lambda *a, **k: calls.append(1) or FakeResponse(400, "bad"))
    with pytest.raises(RuntimeError, match="400"):
        m.fetch_page(4, "2026-01-01", "2026-12-01", 1)
    assert len(calls) == 1
