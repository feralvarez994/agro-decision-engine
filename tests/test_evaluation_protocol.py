"""Forecast evaluation protocol: holdout purity and leakage between periods."""

import inspect
import re
import subprocess

import pandas as pd
import pytest

from conftest import ROOT

HOLDOUT_START = pd.Timestamp("2024-01-01")
EARLIER_EXPERIMENTS = ["rolling_evaluation", "rolling_evaluation_market",
                       "rolling_evaluation_v2", "baseline_vs_climate"]


@pytest.mark.parametrize("module_name", EARLIER_EXPERIMENTS)
def test_alta6_earlier_experiments_never_tested_on_holdout(module_name):
    """ALTA 6 - rolling_evaluation_fx.py:3-6 says the protocol was fixed before
    looking at 2024-2026, but the experiments that chose its features
    (rolling_evaluation_v2.py:139 and the others) test every year up to the
    last one in the data."""
    module = __import__(module_name)
    source = inspect.getsource(module.main)
    assert not re.search(r"index\.max\(\)\.year\s*\+\s*1", source), (
        f"{module_name}.main() evaluates every year up to the newest data, holdout included")
    assert "HOLDOUT_START" in source, (
        f"{module_name}.main() does not stop its test rows before HOLDOUT_START")


@pytest.mark.xfail(strict=True, reason=(
    "Known and irreversible: 2024-2026 was evaluated on 2026-12-01/02, before the "
    "'holdout' protocol of commit 8e753b0. Documented in rolling_evaluation_fx.py. "
    "If this ever passes, the git history was rewritten."))
def test_alta6_holdout_was_seen_before_protocol_commit():
    """ALTA 6 - git history: before commit 8e753b0 (AUD/USD with holdout),
    rolling_evaluation_v2.py already looped up to the newest year."""
    try:
        old = subprocess.run(
            ["git", "show", "8e753b0~1:src/model/rolling_evaluation_v2.py"],
            cwd=ROOT, capture_output=True, text=True, check=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip("git history not available")
    assert not re.search(r"index\.max\(\)\.year\s*\+\s*1", old), (
        "the holdout years 2024-2026 were already evaluated before the protocol was written")


@pytest.mark.db
def test_baja1_development_targets_stay_before_holdout(con, monkeypatch):
    """BAJA 1 - rolling_evaluation_fx.py: test rows of Oct-Dec 2023 had their
    8-week-ahead target in 2024, and that error selected the variant. The
    rows that run_years really evaluates in development are captured here."""
    import rolling_evaluation_fx as fx
    from baseline_vs_climate import build_dataset, target_known_on

    evaluated = []

    def capture(name, features, train, test):
        evaluated.append(test.index)
        return {"model": name, "mae_c_per_kg": 0.0}

    monkeypatch.setattr(fx, "evaluate", capture)
    fx.run_years(build_dataset(con), fx.DEV_YEARS, {"any": []},
                 targets_known_before_date=fx.HOLDOUT_START)
    last_known = max(target_known_on(index).max() for index in evaluated)
    assert last_known < HOLDOUT_START, (
        f"development targets reach {last_known.date()}, inside the 2024-2026 period")


def test_baja10_readme_is_not_truncated():
    """BAJA 10 - README.md ends in the middle of a sentence."""
    text = (ROOT / "README.md").read_text(encoding="utf-8").rstrip()
    assert re.search(r"[.!?)`|]$", text), f"README ends with: ...{text[-60:]!r}"
