"""Ingest of SILO climate files (offline, in tmp_path)."""

import pytest

import silo


class FakeResponse:
    def __init__(self, status, text=""):
        self.status_code = status
        self.text = text

    def raise_for_status(self):
        if self.status_code >= 400:
            raise silo.requests.HTTPError(str(self.status_code))


def test_baja9_temporary_server_error_is_retried(tmp_path, monkeypatch):
    """BAJA 9 - silo.py:60-68: one 503 aborts the whole download."""
    monkeypatch.setattr(silo, "RAW_DIR", tmp_path)
    responses = iter([FakeResponse(503), FakeResponse(200, "date,daily_rain\n2000-01-01,0\n")])
    monkeypatch.setattr(silo.requests, "get", lambda *a, **k: next(responses))
    if hasattr(silo, "time"):
        monkeypatch.setattr(silo.time, "sleep", lambda s: None)
    silo.fetch_point("test", -23.40, 150.50, "nobody@example.com")


def test_baja9_truncated_answer_is_rejected(tmp_path, monkeypatch):
    """BAJA 9 - silo.py:67: the body is saved without checking that it holds
    one row per requested day."""
    monkeypatch.setattr(silo, "RAW_DIR", tmp_path)
    monkeypatch.setattr(silo.requests, "get",
                        lambda *a, **k: FakeResponse(200, "date,daily_rain\n2000-01-01,0\n"))
    with pytest.raises(Exception):
        silo.fetch_point("test", -23.40, 150.50, "nobody@example.com")
