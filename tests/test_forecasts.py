"""Live forecasts (src/forecast/make_forecasts.py): safety checks, no look-ahead, append-only log."""

import csv
import json
import shutil
import subprocess
import sys
from datetime import date

import pandas as pd
import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT / "src" / "forecast"))
import live_model as lm  # noqa: E402
import make_forecasts as mf  # noqa: E402
from live_model import MODEL_PARAMS, target_known_on  # noqa: E402

CONFIG = json.loads((ROOT / "config" / "forecast_model.json").read_text(encoding="utf-8"))


# --- Config ------------------------------------------------------------------

def test_config_hyperparameters_match_evaluation():
    assert CONFIG["eyci"]["hyperparameters"] == MODEL_PARAMS


@pytest.mark.db
def test_config_features_match_evaluated_variants(con):
    from live_model import build_fx_dataset
    _, variants = build_fx_dataset(con)
    mf.require_same_features(CONFIG["eyci"]["models"], variants)  # raises if not


def test_protocol_documents_every_log_column_and_model():
    """Option 7: the scoring protocol explains every column and model, and
    the config points to it outside the hashed sections."""
    protocol = (ROOT / "docs" / "forecast_protocol.md").read_text(encoding="utf-8")
    for column in mf.LOG_COLUMNS:
        assert f"`{column}`" in protocol, f"protocol does not explain {column}"
    for model in list(CONFIG["eyci"]["models"]) + ["no_change", "bootstrap_since_2010"]:
        assert f"`{model}`" in protocol, f"protocol does not name {model}"
    assert CONFIG["scoring_protocol"].startswith("docs/forecast_protocol.md")
    assert "scoring_protocol" not in mf.CONFIG_SECTIONS.values()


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
    from live_model import build_fx_dataset
    return build_fx_dataset(con, keep_unknown_targets=True)


@pytest.mark.db
def test_as_of_hides_unfinished_weeks_and_unpublished_targets(fx_data):
    data, _ = fx_data
    cutoff = pd.Timestamp("2025-06-04")  # a Wednesday
    visible = lm.as_of(data, cutoff)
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
    before = lm.eyci_forecasts(data, models, MODEL_PARAMS, run_date)

    garbled = data.copy()
    cutoff = pd.Timestamp(run_date)
    future_week = garbled.index + pd.Timedelta(days=6) >= cutoff
    future_target = target_known_on(garbled.index) >= cutoff
    feature_cols = [c for c in garbled.columns if c not in ("target_price", "target_change")]
    garbled.loc[future_week, feature_cols] = 1e6
    garbled.loc[future_target, ["target_price", "target_change"]] = 1e6
    after = lm.eyci_forecasts(garbled, models, MODEL_PARAMS, run_date)

    assert [r["predicted_price"] for r in before] == [r["predicted_price"] for r in after]
    assert before[0]["forecast_week"] == pd.Timestamp("2025-05-26")


BAND_CFG = CONFIG["heavy_steer_band"]


@pytest.mark.db
def test_heavy_steer_band_is_ordered_and_in_the_past(heavy_steer_weekly):
    band = lm.heavy_steer_band(heavy_steer_weekly, date(2026, 12, 3), BAND_CFG["quantiles"])
    assert band["p05"] < band["p10"] < band["p25"] < band["p50"] < band["p90"]
    assert band["forecast_week"] + pd.Timedelta(days=6) < pd.Timestamp("2026-12-03")


@pytest.mark.db
def test_heavy_steer_rows_band_and_no_change(heavy_steer_weekly):
    """Option 6: predicted_price is the p50 with drift; a no_change row is
    logged next to it; p50_no_drift removes the mean change."""
    band, naive = lm.heavy_steer_forecasts(heavy_steer_weekly, date(2026, 12, 3),
                                           BAND_CFG["quantiles"])
    assert band["predicted_price"] == band["p50"]
    assert (naive["model"], naive["predicted_price"]) == ("no_change", naive["price_now"])
    assert naive["forecast_week"] == band["forecast_week"]

    visible = heavy_steer_weekly[heavy_steer_weekly.index + pd.Timedelta(days=6)
                                 < pd.Timestamp("2026-12-03")]
    changes = (visible.shift(-8) / visible - 1)
    changes = changes[changes.index >= lm.HISTORY_START].dropna()
    expected = band["price_now"] * (1 + changes.median() - changes.mean())
    assert band["p50_no_drift"] == pytest.approx(expected)


def test_every_logged_quantile_has_a_column():
    for q in BAND_CFG["quantiles"]:
        assert lm.quantile_column(q) in mf.LOG_COLUMNS
    assert {"p05", "p25", "p50_no_drift"} <= set(mf.PRICE_COLUMNS)


def test_history_start_has_one_definition():
    """Option 8: the history start is defined only in live_model.py."""
    import mla_heavy_steer_to_duckdb as load_heavy
    import sell_or_wait
    import sell_or_wait_compare
    assert "history_start" not in CONFIG["heavy_steer_band"]
    assert sell_or_wait.HISTORY_START is lm.HISTORY_START
    assert sell_or_wait_compare.HISTORY_START is lm.HISTORY_START
    assert load_heavy.HISTORY_START is lm.HISTORY_START
    for path in ["src/simulation/sell_or_wait.py", "src/simulation/sell_or_wait_compare.py",
                 "src/load/mla_heavy_steer_to_duckdb.py", "src/forecast/make_forecasts.py"]:
        text = (ROOT / path).read_text(encoding="utf-8")
        assert lm.HISTORY_START not in text, f"{path} repeats the history start date"


def test_band_without_median_is_refused(heavy_steer_weekly):
    with pytest.raises(ValueError, match="0.5"):
        lm.heavy_steer_band(heavy_steer_weekly, date(2026, 12, 3), [0.1, 0.9])


# --- Append-only log ---------------------------------------------------------

def sample_rows():
    rows = [{"series": "eyci", "model": "baseline", "forecast_week": pd.Timestamp("2026-11-23"),
             "price_now": 1053.37, "predicted_price": 1053.37, "train_rows": 0}]
    versions = {"eyci": ("eyci-abc", "f" * 64)}
    return mf.complete_rows(rows, "2026-12-03T00:00:00+00:00", "c" * 40, versions, 8, "2026-11-23",
                            "numpy=1.0;pandas=2.0;scikit-learn=3.0")


def test_log_records_library_versions_outside_the_key():
    assert "library_versions" in mf.LOG_COLUMNS
    assert "library_versions" not in mf.LOG_KEY
    assert sample_rows()[0]["library_versions"] == "numpy=1.0;pandas=2.0;scikit-learn=3.0"


def test_library_versions_are_the_installed_ones_and_pinned():
    """The recorded versions are the installed ones, and requirements.txt
    pins exactly those, so a fresh install reproduces the logged forecasts."""
    from importlib import metadata
    recorded = dict(item.split("=") for item in mf.library_versions().split(";"))
    assert list(recorded) == ["numpy", "pandas", "scikit-learn"]
    pins = dict(line.strip().split("==") for line in
                (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
                if "==" in line)
    for name, version in recorded.items():
        assert version == metadata.version(name)
        assert pins.get(name) == version, f"requirements.txt pins {name}=={pins.get(name)}, installed {version}"


def test_second_run_with_other_library_versions_does_not_rewrite_the_log(tmp_path):
    log = tmp_path / "log.csv"
    assert mf.append_to_log(sample_rows(), log) == 1
    upgraded = sample_rows()
    upgraded[0]["library_versions"] = "numpy=9.9;pandas=9.9;scikit-learn=9.9"
    assert mf.append_to_log(upgraded, log) == 0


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



# --- model_version -----------------------------------------------------------

# Files that use the model without defining it: they must not change its version.
NON_MODEL_FILES = {"src/forecast/make_forecasts.py", "src/model/rolling_evaluation_fx.py",
                   "src/model/baseline_vs_climate.py", "src/simulation/sell_or_wait.py"}


@pytest.fixture
def model_repo(tmp_path):
    """A git repo holding a copy of the real model files, config and log, plus
    files that use the model without defining it."""
    paths = sorted({p for files in mf.MODEL_FILES.values() for p in files}
                   | {"config/forecast_model.json", "forecasts/forecast_log.csv"}
                   | NON_MODEL_FILES)
    for path in paths:
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / path, tmp_path / path)
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-q", "-m", "model")
    return tmp_path


def versions_in(repo):
    config = json.loads((repo / "config" / "forecast_model.json").read_text(encoding="utf-8"))
    return mf.model_versions(config, repo)


def commit_file(repo, path, text, message):
    target = repo / path
    target.write_text(target.read_text(encoding="utf-8") + text, encoding="utf-8")
    git(repo, "add", path)
    git(repo, "commit", "-q", "-m", message)


def test_committing_only_the_log_keeps_model_version(model_repo):
    """Two commits that only touch forecast_log.csv give the same model_version."""
    before = versions_in(model_repo)
    commit_file(model_repo, "forecasts/forecast_log.csv", "week 1 row\n", "log week 1")
    after_one = versions_in(model_repo)
    commit_file(model_repo, "forecasts/forecast_log.csv", "week 2 row\n", "log week 2")
    after_two = versions_in(model_repo)
    assert before == after_one == after_two


def test_unrelated_commit_keeps_model_version(model_repo):
    before = versions_in(model_repo)
    (model_repo / "README.md").write_text("notes\n")
    git(model_repo, "add", "README.md")
    git(model_repo, "commit", "-q", "-m", "docs")
    assert versions_in(model_repo) == before


def test_weekly_table_change_bumps_only_eyci(model_repo):
    before = versions_in(model_repo)
    commit_file(model_repo, "src/transform/build_weekly.py", "\n# changed\n", "weekly")
    after = versions_in(model_repo)
    assert after["eyci"] != before["eyci"]
    assert after["heavy_steer"] == before["heavy_steer"]


def test_live_model_change_bumps_both_series(model_repo):
    before = versions_in(model_repo)
    commit_file(model_repo, "src/forecast/live_model.py", "\n# changed\n", "model")
    after = versions_in(model_repo)
    assert after["eyci"] != before["eyci"]
    assert after["heavy_steer"] != before["heavy_steer"]


@pytest.mark.parametrize("path, old, new", [
    ("src/forecast/make_forecasts.py", "new rows written to", "new rows (edited) written to"),
    ("src/forecast/make_forecasts.py", '"""Make this week', '"""Edited docstring. Make this week'),
    ("src/model/rolling_evaluation_fx.py", "Neither period is out-of-sample",
     "Edited: neither period is out-of-sample"),
    ("src/model/rolling_evaluation_fx.py", '"""', '"""Edited docstring. '),
    ("src/model/baseline_vs_climate.py", '"""', '"""Edited docstring. '),
    ("src/simulation/sell_or_wait.py", "Heavy steer indicator: latest price",
     "Edited: heavy steer indicator, latest price"),
])
def test_editing_runner_or_experiment_keeps_model_version(model_repo, path, old, new):
    """A print or docstring edit in the script that runs the model, or in an
    experiment that reuses it, does not change model_version."""
    before = versions_in(model_repo)
    target = model_repo / path
    text = target.read_text(encoding="utf-8")
    assert old in text, f"{old!r} not in {path}"
    target.write_text(text.replace(old, new, 1), encoding="utf-8")
    git(model_repo, "commit", "-q", "-am", f"edit {path}")
    assert versions_in(model_repo) == before


def test_runner_and_experiments_are_not_model_files():
    listed = {p for files in mf.MODEL_FILES.values() for p in files}
    assert not listed & NON_MODEL_FILES
    assert not any(p.startswith(("src/model/", "src/simulation/")) for p in listed)


def test_live_model_imports_no_project_module():
    """live_model.py is hashed on its own: if it imported another project
    module, a change there would move the forecasts without a new version."""
    import ast
    tree = ast.parse((ROOT / "src" / "forecast" / "live_model.py").read_text(encoding="utf-8"))
    imported = {alias.name.split(".")[0] for node in ast.walk(tree)
                if isinstance(node, ast.Import) for alias in node.names}
    imported |= {node.module.split(".")[0] for node in ast.walk(tree)
                 if isinstance(node, ast.ImportFrom) and node.module}
    project = {f.stem for f in (ROOT / "src").rglob("*.py")}
    assert not imported & project, imported & project


def test_config_change_bumps_only_its_series(model_repo):
    before = versions_in(model_repo)
    path = model_repo / "config" / "forecast_model.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    config["heavy_steer_band"]["quantiles"] = [0.1, 0.5, 0.9]
    path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    git(model_repo, "commit", "-q", "-am", "band")
    after = versions_in(model_repo)
    assert after["heavy_steer"] != before["heavy_steer"]
    assert after["eyci"] == before["eyci"]


def test_line_endings_do_not_change_model_version(model_repo):
    """Committing a model file again with CRLF (same text) keeps the version."""
    before = versions_in(model_repo)
    path = model_repo / "src" / "forecast" / "live_model.py"
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    path.write_bytes(text.replace("\n", "\r\n").encode("utf-8"))
    git(model_repo, "-c", "core.autocrlf=true", "add", ".")
    git(model_repo, "commit", "-q", "--allow-empty", "-m", "crlf")
    assert versions_in(model_repo) == before


def test_library_versions_do_not_change_model_version(model_repo, monkeypatch):
    """Library versions are recorded per row, not hashed into model_version."""
    before = versions_in(model_repo)
    monkeypatch.setattr(mf.metadata, "version", lambda name: "0.0.0")
    assert mf.library_versions() == "numpy=0.0.0;pandas=0.0.0;scikit-learn=0.0.0"
    assert versions_in(model_repo) == before


def test_uncommitted_model_file_is_refused(model_repo):
    git(model_repo, "rm", "-q", "src/transform/build_weekly.py")
    git(model_repo, "commit", "-q", "-m", "remove")
    config = json.loads((model_repo / "config" / "forecast_model.json").read_text(encoding="utf-8"))
    with pytest.raises(mf.RefusedToRun, match="build_weekly.py"):
        mf.model_versions(config, model_repo)


def test_all_model_files_are_committed_in_this_repo():
    config = json.loads((ROOT / "config" / "forecast_model.json").read_text(encoding="utf-8"))
    versions = mf.model_versions(config)  # raises if a listed file is not committed
    assert set(versions) == {"eyci", "heavy_steer"}
