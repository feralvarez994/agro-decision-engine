"""Live forecasts (src/forecast/make_forecasts.py): safety checks, no look-ahead, append-only log."""

import csv
import json
import subprocess
import sys
from datetime import date

import pandas as pd
import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT / "src" / "forecast"))
import make_forecasts as mf  # noqa: E402
from baseline_vs_climate import MODEL_PARAMS, target_known_on  # noqa: E402

CONFIG = json.loads((ROOT / "config" / "forecast_model.json").read_text(encoding="utf-8"))


# --- Config ------------------------------------------------------------------

def test_config_hyperparameters_match_evaluation():
    assert CONFIG["eyci"]["hyperparameters"] == MODEL_PARAMS


@pytest.mark.db
def test_config_features_match_evaluated_variants(con):
    from rolling_evaluation_fx import build_fx_dataset
    _, variants = build_fx_dataset(con)
    mf.require_same_features(CONFIG["eyci"]["models"], variants)  # raises if not


def test_log_in_repo_has_expected_header():
    with (ROOT / "forecasts" / "forecast_log.csv").open(newline="", encoding="utf-8") as f:
        assert next(csv.reader(f)) == mf.LOG_COLUMNS


# --- Clean git tree ----------------------------------------------------------

def git(repo, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
                   cwd=repo, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    git(tmp_path, "init", "-q")
    (tmp_path / ".gitignore").write_text("data/\n")
    (tmp_path / "code.py").write_text("x = 1\n")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-q", "-m", "init")
    return tmp_path


def test_clean_tree_returns_commit(repo):
    commit = mf.require_clean_tree(repo)
    assert len(commit) == 40


def test_ignored_files_do_not_make_the_tree_dirty(repo):
    (repo / "data").mkdir()
    (repo / "data" / "agro.duckdb").write_text("db")
    mf.require_clean_tree(repo)


@pytest.mark.parametrize("change", ["modified", "untracked"])
def test_dirty_tree_refuses(repo, change):
    if change == "modified":
        (repo / "code.py").write_text("x = 2\n")
    else:
        (repo / "new.py").write_text("y = 1\n")
    with pytest.raises(mf.RefusedToRun, match="not clean"):
        mf.require_clean_tree(repo)


def test_main_refuses_dirty_tree_before_writing(tmp_path, monkeypatch):
    log = tmp_path / "log.csv"
    monkeypatch.setattr(mf, "LOG_PATH", log)
    monkeypatch.setattr(mf, "git_state", lambda root=mf.ROOT: ("a" * 40, ["README.md"]))
    monkeypatch.setattr(mf, "require_valid_pipeline", lambda: pytest.fail("ran after refusal"))
    with pytest.raises(mf.RefusedToRun):
        mf.main()
    assert not log.exists()


def test_main_refuses_when_validator_fails(monkeypatch):
    monkeypatch.setattr(mf, "git_state", lambda root=mf.ROOT: ("a" * 40, []))

    def failing_validator():
        mf.validate_pipeline.STATUSES = ["PASS", "FAIL"]

    monkeypatch.setattr(mf.validate_pipeline, "main", failing_validator)
    with pytest.raises(mf.RefusedToRun, match="1 FAIL"):
        mf.main()


# --- Freshness ---------------------------------------------------------------

@pytest.mark.parametrize("week, run_date, refused", [
    ("2026-11-23", date(2026, 12, 3), False),   # ended 29 Nov, 4 days ago
    ("2026-11-02", date(2026, 12, 3), True),    # ended 8 Nov, 25 days ago
    ("2026-12-21", date(2027, 1, 20), False),   # ended 27 Dec, year-end pause allowed
])
def test_fresh_week(week, run_date, refused):
    if refused:
        with pytest.raises(mf.RefusedToRun):
            mf.require_fresh_week(pd.Timestamp(week), run_date, 14)
    else:
        mf.require_fresh_week(pd.Timestamp(week), run_date, 14)


# --- No look-ahead -----------------------------------------------------------

@pytest.fixture(scope="module")
def fx_data(con):
    from rolling_evaluation_fx import build_fx_dataset
    return build_fx_dataset(con, keep_unknown_targets=True)


@pytest.mark.db
def test_as_of_hides_unfinished_weeks_and_unpublished_targets(fx_data):
    data, _ = fx_data
    cutoff = pd.Timestamp("2025-06-04")  # a Wednesday
    visible = mf.as_of(data, cutoff)
    assert (visible.index + pd.Timedelta(days=6) < cutoff).all()
    known = visible.dropna(subset=["target_price"])
    assert (target_known_on(known.index) < cutoff).all()
    assert visible.index.max() == pd.Timestamp("2025-05-26")


@pytest.mark.db
def test_forecast_does_not_change_when_the_future_changes(fx_data):
    """Garbling every value published on or after the run date must not move
    any forecast: proof that no future information is used."""
    data, _ = fx_data
    models = {"baseline": [], "R_base": CONFIG["eyci"]["models"]["R_base"]}
    run_date = date(2025, 6, 4)
    before = mf.eyci_forecasts(data, models, MODEL_PARAMS, run_date)

    garbled = data.copy()
    cutoff = pd.Timestamp(run_date)
    future_week = garbled.index + pd.Timedelta(days=6) >= cutoff
    future_target = target_known_on(garbled.index) >= cutoff
    feature_cols = [c for c in garbled.columns if c not in ("target_price", "target_change")]
    garbled.loc[future_week, feature_cols] = 1e6
    garbled.loc[future_target, ["target_price", "target_change"]] = 1e6
    after = mf.eyci_forecasts(garbled, models, MODEL_PARAMS, run_date)

    assert [r["predicted_price"] for r in before] == [r["predicted_price"] for r in after]
    assert before[0]["forecast_week"] == pd.Timestamp("2025-05-26")


@pytest.mark.db
def test_heavy_steer_band_is_ordered_and_in_the_past(heavy_steer_weekly):
    band = mf.heavy_steer_band(heavy_steer_weekly, date(2026, 12, 3), "2010-01-01", [0.1, 0.5, 0.9])
    assert band["p10"] < band["p50"] < band["p90"]
    assert band["forecast_week"] + pd.Timedelta(days=6) < pd.Timestamp("2026-12-03")


# --- Append-only log ---------------------------------------------------------

def sample_rows():
    rows = [{"series": "eyci", "model": "baseline", "forecast_week": pd.Timestamp("2026-11-23"),
             "price_now": 1053.37, "predicted_price": 1053.37, "train_rows": 0}]
    return mf.complete_rows(rows, "2026-12-03T00:00:00+00:00", "c" * 40, "f" * 64, 8, "2026-11-23")


def test_log_row_dates():
    row = sample_rows()[0]
    assert (row["forecast_week"], row["target_week"], row["target_known_on"]) == (
        "2026-11-23", "2027-01-18", "2027-01-24")


def test_second_run_does_not_rewrite_the_log(tmp_path):
    log = tmp_path / "log.csv"
    assert mf.append_to_log(sample_rows(), log) == 1
    content = log.read_bytes()
    changed = sample_rows()
    changed[0]["predicted_price"] = "9999.00"  # a re-run must not replace the first forecast
    assert mf.append_to_log(changed, log) == 0
    assert log.read_bytes() == content


def test_new_model_version_is_appended(tmp_path):
    log = tmp_path / "log.csv"
    mf.append_to_log(sample_rows(), log)
    other = sample_rows()
    other[0]["model_version"] = "other-version"
    assert mf.append_to_log(other, log) == 1
    assert len(log.read_text(encoding="utf-8").splitlines()) == 3


def test_log_with_other_columns_is_refused(tmp_path):
    log = tmp_path / "log.csv"
    log.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(mf.RefusedToRun, match="unexpected columns"):
        mf.append_to_log(sample_rows(), log)


def test_config_hash_ignores_line_endings_and_key_order():
    text = (ROOT / "config" / "forecast_model.json").read_text(encoding="utf-8")
    lf = json.loads(text.replace("\r\n", "\n"))
    crlf = json.loads(text.replace("\r\n", "\n").replace("\n", "\r\n"))
    assert mf.config_hash(lf) == mf.config_hash(crlf)
    changed = json.loads(text)
    changed["horizon_weeks"] = 9
    assert mf.config_hash(changed) != mf.config_hash(lf)
