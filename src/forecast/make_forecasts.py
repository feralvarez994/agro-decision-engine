"""Make this week's 8-week forecasts and append them to forecasts/forecast_log.csv.

This is the only source of out-of-sample evidence: every year up to 2026 was
seen while the models were designed (see rolling_evaluation_fx.py). Each
forecast is written BEFORE its outcome exists, and the log is versioned in
git, so the commit date proves when it was made. The forecasts are scored
later, once their outcome is published (score_forecasts.py, from January 2027),
following docs/forecast_protocol.md, which fixes in advance how they are
scored and what result would lead to adopting or retiring a model.

What is logged, for the latest complete week:
- EYCI price in 8 weeks: the naive baseline, R_base and the selected
  variant, exactly as frozen in config/forecast_model.json.
- Heavy steer price band of the sell-or-wait simulation (5th, 10th, 25th,
  50th and 90th percentiles, plus the median without drift), to check later
  whether it is well calibrated, and the naive "no_change" heavy steer
  forecast to score the band's median against.

The script refuses to run when:
- the git working tree is not clean (the code that made a forecast must be
  exactly the commit recorded in the log);
- the pipeline validator reports any FAIL;
- the newest complete week is older than max_data_age_days;
- the feature lists of the config and of the code differ, or a feature is
  empty in the forecast week.

The model itself (features, training, band) is in live_model.py; this script
only runs it: safety checks, messages and the log.

Each series has a model_version: a hash of its config section and of the
committed content of its MODEL_FILES. It does not depend on the git commit,
nor on this script, the experiments or any other file, so committing the log
or editing a message keeps the version; the commit is still recorded in the
git_commit column. The installed versions of numpy, pandas and scikit-learn
are recorded in library_versions, outside the hash: an upgrade can move a
forecast slightly, and that column shows when it happened.

The log is append-only: a forecast already logged for the same series,
model, week and model version is never rewritten. Run it once a week, from
the project root, after the ingest, load, build_weekly and validation steps:

    python src/forecast/make_forecasts.py

Then commit forecasts/forecast_log.csv.
"""

import csv
import hashlib
import json
import subprocess
from importlib import metadata
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import duckdb
import pandas as pd

import live_model

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "checks"))
import validate_pipeline  # noqa: E402

DB_PATH = ROOT / "data" / "agro.duckdb"
CONFIG_PATH = ROOT / "config" / "forecast_model.json"
LOG_PATH = ROOT / "forecasts" / "forecast_log.csv"

LOG_COLUMNS = [
    "run_at", "model_version", "git_commit", "config_sha256", "library_versions",
    "series", "model", "forecast_week", "target_week", "target_known_on",
    "price_now", "predicted_price", "p05", "p10", "p25", "p50", "p90", "p50_no_drift",
    "train_rows", "data_last_week",
]
PRICE_COLUMNS = ["price_now", "predicted_price", "p05", "p10", "p25", "p50", "p90", "p50_no_drift"]
# Libraries whose version is recorded with every row (pinned in requirements.txt).
LIBRARIES = ("numpy", "pandas", "scikit-learn")

# One forecast is identified by these columns; a second run never rewrites it.
LOG_KEY = ["series", "model", "forecast_week", "model_version"]

# The files whose content changes each series' forecasts. A change to any of
# them gives that series a new model_version. Nothing else is listed:
# - this script only checks, prints and logs;
# - the experiments (src/model, src/simulation) import from live_model.py;
# - loaders and ingest scripts change the data, which is recorded per row
#   (data_last_week), not the model.
MODEL_FILES = {
    "eyci": [
        "src/forecast/live_model.py",       # features, target, training, as_of
        "src/transform/build_weekly.py",    # weekly EYCI price and climate tables it reads
    ],
    "heavy_steer": [
        "src/forecast/live_model.py",       # weekly heavy steer prices, band, horizon
    ],
}
# The config section that defines each series (plus horizon_weeks).
# max_data_age_days is an operating rule, not part of any model.
CONFIG_SECTIONS = {"eyci": "eyci", "heavy_steer": "heavy_steer_band"}


class RefusedToRun(RuntimeError):
    """A safety condition failed: nothing was forecast or written."""


# --- Safety checks -----------------------------------------------------------

def git_state(root=ROOT):
    """Return (commit hash, list of uncommitted or untracked paths).

    Ignored files (data/, .venv/) do not count: they are not code.
    """
    def git(*args):
        return subprocess.run(["git", *args], cwd=root, capture_output=True,
                              text=True, check=True).stdout
    commit = git("rev-parse", "HEAD").strip()
    dirty = [line[3:] for line in git("status", "--porcelain", "--untracked-files=all").splitlines()]
    return commit, dirty


def require_clean_tree(root=ROOT):
    """Refuse to run unless every file in the working tree is committed."""
    commit, dirty = git_state(root)
    if dirty:
        shown = "\n  ".join(dirty[:20])
        raise RefusedToRun(
            f"The git working tree is not clean ({len(dirty)} paths). Commit or stash "
            f"them first, so the forecast can be traced to one commit:\n  {shown}")
    return commit


def require_valid_pipeline():
    """Run the pipeline validator and refuse to run if any check FAILs."""
    validate_pipeline.STATUSES = []
    validate_pipeline.main()
    failures = validate_pipeline.STATUSES.count("FAIL")
    if failures:
        raise RefusedToRun(f"The pipeline validator reported {failures} FAIL")


def require_fresh_week(week, run_date, max_age_days):
    """Refuse to forecast from a week that ended too long ago.

    The Christmas pause is allowed, as in validate_pipeline.check_freshness.
    """
    week_end = (week + pd.Timedelta(days=6)).date()
    allowed = max_age_days
    if validate_pipeline.in_year_end_break(week_end):
        allowed += validate_pipeline.YEAR_END_BREAK_DAYS
    age = (run_date - week_end).days
    if age > allowed:
        raise RefusedToRun(f"The newest complete week ended on {week_end}, "
                           f"{age} days ago (limit {allowed}): load fresh data first")


def require_same_features(config_models, code_variants):
    """Refuse if the frozen feature lists no longer match the evaluated ones."""
    for model, features in config_models.items():
        if model == "baseline":
            continue
        if code_variants.get(model) != features:
            raise RefusedToRun(
                f"{model}: the features in {CONFIG_PATH.name} differ from "
                f"live_model.build_fx_dataset. Update the config on purpose.")


# --- Log ---------------------------------------------------------------------

def library_versions():
    """Return the installed versions of LIBRARIES, e.g.
    "numpy=2.5.5;pandas=3.1.1;scikit-learn=1.9.1"."""
    return ";".join(f"{name}={metadata.version(name)}" for name in LIBRARIES)


def complete_rows(rows, run_at, commit, versions, horizon_weeks, data_last_week, libraries):
    """Add the identification and timing columns to every forecast row.

    Args:
        versions: Output of model_versions(): series -> (model_version,
            hash of that series' config section).
        libraries: Output of library_versions(); recorded, not hashed.
    """
    for row in rows:
        week = row["forecast_week"]
        version, config_sha = versions[row["series"]]
        row.update({
            "run_at": run_at, "model_version": version, "git_commit": commit,
            "config_sha256": config_sha, "library_versions": libraries,
            "target_week": (week + pd.Timedelta(weeks=horizon_weeks)).date().isoformat(),
            "target_known_on": live_model.target_known_on(pd.DatetimeIndex([week]))[0].date().isoformat(),
            "forecast_week": week.date().isoformat(),
            "data_last_week": data_last_week,
        })
        for column in PRICE_COLUMNS:
            if row.get(column) is not None:
                row[column] = f"{row[column]:.2f}"
    return rows


def append_to_log(rows, path=LOG_PATH):
    """Append new forecasts; forecasts already in the log are left untouched.

    Returns:
        The number of rows written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = set()
    if path.exists() and path.stat().st_size > 0:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != LOG_COLUMNS:
                raise RefusedToRun(f"{path.name} has unexpected columns: {reader.fieldnames}")
            existing = {tuple(r[k] for k in LOG_KEY) for r in reader}

    new = [r for r in rows if tuple(str(r[k]) for k in LOG_KEY) not in existing]
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=LOG_COLUMNS, extrasaction="raise")
        if write_header:
            writer.writeheader()
        for row in new:
            writer.writerow({c: row.get(c, "") for c in LOG_COLUMNS})
    return len(new)


# --- Main --------------------------------------------------------------------

def config_hash(config):
    """Return a SHA-256 of the config's content, not of its bytes.

    Git may rewrite line endings (LF/CRLF) on checkout; hashing a canonical
    JSON form keeps the model version stable unless a value really changes.
    """
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def committed_blob(path, root=ROOT):
    """Return git's id of a file's content in HEAD.

    Git stores content with normalised line endings, so the id only changes
    when the text changes. The tree is clean when this is called, so HEAD
    holds exactly the files that run.
    """
    result = subprocess.run(["git", "rev-parse", f"HEAD:{path}"], cwd=root,
                            capture_output=True, text=True)
    if result.returncode != 0:
        raise RefusedToRun(f"{path} (listed in MODEL_FILES) is not committed")
    return result.stdout.strip()


def model_versions(config, root=ROOT):
    """Return series -> (model_version, hash of the series' config section).

    The version depends ONLY on what defines the model: the series' section
    of the config and the content of its MODEL_FILES. It does not depend on
    the git commit, so committing the log (or any unrelated file) keeps the
    same version and the same forecasts stay comparable over the weeks.
    """
    versions = {}
    for series, section in CONFIG_SECTIONS.items():
        part = {"horizon_weeks": config["horizon_weeks"], section: config[section]}
        config_sha = config_hash(part)
        files = {path: committed_blob(path, root) for path in sorted(MODEL_FILES[series])}
        digest = config_hash({"config": config_sha, "files": files})
        versions[series] = (f"{series}-{digest[:16]}", config_sha)
    return versions


def main():
    """Check everything, forecast, and append to the log."""
    commit = require_clean_tree()
    require_valid_pipeline()

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    versions = model_versions(config)
    eyci_cfg = config["eyci"]
    if eyci_cfg["hyperparameters"] != live_model.MODEL_PARAMS:
        raise RefusedToRun("Hyperparameters in the config differ from the evaluated ones "
                           "(live_model.MODEL_PARAMS)")

    run_date = date.today()
    con = duckdb.connect(str(DB_PATH), read_only=True)
    data, variants = live_model.build_fx_dataset(con, keep_unknown_targets=True)
    require_same_features(eyci_cfg["models"], variants)

    try:
        rows = live_model.eyci_forecasts(data, eyci_cfg["models"],
                                         eyci_cfg["hyperparameters"], run_date)
    except live_model.MissingFeatures as error:
        raise RefusedToRun(str(error)) from error
    require_fresh_week(rows[0]["forecast_week"], run_date, config["max_data_age_days"])

    band_cfg = config["heavy_steer_band"]
    heavy = live_model.heavy_steer_forecasts(live_model.load_heavy_steer_weekly(con), run_date,
                                             band_cfg["quantiles"])
    require_fresh_week(heavy[0]["forecast_week"], run_date, config["max_data_age_days"])
    rows.extend(heavy)

    run_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    complete_rows(rows, run_at, commit, versions, config["horizon_weeks"],
                  max(r["forecast_week"] for r in rows).date().isoformat(),
                  library_versions())
    written = append_to_log(rows)

    print(f"\nForecasts for the week of {rows[0]['forecast_week']} "
          f"(outcome known on {rows[0]['target_known_on']}):")
    for row in rows:
        band_text = (f" [p05 {row['p05']}, p10 {row['p10']}, p25 {row['p25']}, p90 {row['p90']}; "
                     f"p50 without drift {row['p50_no_drift']}]" if row.get("p10") else "")
        print(f"  {row['series']:12s} {row['model']:22s} now {row['price_now']:>8s} "
              f"-> {row['predicted_price']:>8s}{band_text}")
    print(f"\n{written} new rows written to {LOG_PATH.relative_to(ROOT)} "
          f"({len(rows) - written} already logged). Commit that file now.")


if __name__ == "__main__":
    try:
        main()
    except RefusedToRun as error:
        print(f"REFUSED: {error}", file=sys.stderr)
        sys.exit(1)
