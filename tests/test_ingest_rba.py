"""Ingest of the RBA exchange-rate files (offline, in tmp_path)."""

import rba_fx


class FakeResponse:
    def __init__(self, status, content=b"x"):
        self.status_code = status
        self.content = content
        self.headers = {"Content-Type": "text/csv"}


def test_media7_current_table_is_refreshed(tmp_path, monkeypatch):
    """MEDIA 7 - rba_fx.py:37-39.

    f11.1-data.csv is the CURRENT table and changes every day, but an
    existing copy is never downloaded again, so AUD/USD silently ages.
    """
    monkeypatch.setattr(rba_fx, "RAW_DIR", tmp_path)
    monkeypatch.setattr(rba_fx.time, "sleep", lambda s: None)
    (tmp_path / "f11.1-data.csv").write_bytes(b"old")
    calls = []
    monkeypatch.setattr(rba_fx.requests, "get",
                        lambda url, **k: calls.append(url) or FakeResponse(200, b"new"))
    rba_fx.download(rba_fx.CURRENT_URL)
    assert calls, "the current RBA table was not downloaded again"
    assert (tmp_path / "f11.1-data.csv").read_bytes() == b"new"


def test_media7_failure_on_current_table_is_an_error(tmp_path, monkeypatch):
    """MEDIA 7 - rba_fx.py:47-49. If the current table cannot be downloaded,
    main() only prints "NOT available" and exits successfully."""
    monkeypatch.setattr(rba_fx, "RAW_DIR", tmp_path)
    monkeypatch.setattr(rba_fx.time, "sleep", lambda s: None)
    monkeypatch.setattr(rba_fx.requests, "get", lambda url, **k: FakeResponse(404))
    raised = False
    try:
        rba_fx.main()
    except (RuntimeError, SystemExit):
        raised = True
    assert raised, "main() finished without error although no file could be downloaded"
