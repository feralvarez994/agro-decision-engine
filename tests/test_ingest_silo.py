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


def complete_body():
    """A SILO answer with one row per requested day."""
    return "date,daily_rain\n" + "".join(f"day{i},0\n" for i in range(silo.expected_rows()))


def test_baja9_temporary_server_error_is_retried(tmp_path, monkeypatch):
    """BAJA 9 - silo.py:60-68: one 503 aborts the whole download."""
    monkeypatch.setattr(silo, "RAW_DIR", tmp_path)
    responses = iter([FakeResponse(503), FakeResponse(200, complete_body())])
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


def test_baja9_client_error_is_not_retried(tmp_path, monkeypatch):
    """A 404 or 401 will not fix itself: it is raised on the first attempt."""
    monkeypatch.setattr(silo, "RAW_DIR", tmp_path)
    calls = []
    monkeypatch.setattr(silo.requests, "get", lambda *a, **k: calls.append(1) or FakeResponse(404))
    monkeypatch.setattr(silo.time, "sleep", lambda s: None)
    with pytest.raises(silo.requests.HTTPError):
        silo.fetch_point("test", -23.40, 150.50, "nobody@example.com")
    assert len(calls) == 1
    assert not list(tmp_path.iterdir())
