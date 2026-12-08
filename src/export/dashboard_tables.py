"""Write the CSV tables of the Power BI dashboard to outputs/dashboard/.

Every figure comes from the functions the project already uses, so the
dashboard shows exactly what sell_or_wait.py prints and what
make_forecasts.py logs:

  heavy_steer_band.csv     today's 8-week heavy steer band (live_model)
  margin_simulations.csv   simulated A$ per animal, by scenario and cost case
  decision_summary.csv     break-even and risk figures, by scenario and cost case
  season_by_week.csv       season coverage and difference, by decision week
  season_year_week.csv     every historical 8-week change, by year and week
  forecast_log.csv         a copy of forecasts/forecast_log.csv

Only derived data is written: no daily or weekly MLA price series, no head
counts. The single MLA value per row that the figures are built on, the
latest weekly price (price_now), is included because a band or a margin
cannot be read without it; the forecast log has the same column.

SCHEMAS fixes the columns and types of every table; tests/test_dashboard_tables.py
fails if they change, and outputs/dashboard/README.md describes each column.

By default the tables show the published analysis, fixed at the week of
sell_or_wait.PUBLISHED_AS_OF, so they match the README and docs/index.html.
--as-of latest uses every week in the database; --as-of YYYY-MM-DD any week.
The copy of the forecast log is always the whole log.

Read-only: it opens the database read-only. Run from the project root:
    python src/export/dashboard_tables.py
    python src/export/dashboard_tables.py --as-of latest
"""

import argparse
import json
import shutil
import sys
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src" / "forecast"), str(ROOT / "src" / "simulation")]
import live_model  # noqa: E402
import sell_or_wait as s  # noqa: E402

DB_PATH = ROOT / "data" / "agro.duckdb"
CONFIG_PATH = ROOT / "config" / "forecast_model.json"
LOG_PATH = ROOT / "forecasts" / "forecast_log.csv"
OUT_DIR = ROOT / "outputs" / "dashboard"

COST_CASES = {"full_costs": "Full costs", "feed_only": "Feed only"}

# Column -> pandas dtype of every table. Changing a table means changing this
# and outputs/dashboard/README.md, and the test says so.
SCHEMAS = {
    "heavy_steer_band": {
        "run_date": "object", "forecast_week": "object", "target_week": "object",
        "target_known_on": "object", "horizon_weeks": "int64", "history_windows": "int64",
        "price_now": "float64", "p05": "float64", "p10": "float64", "p25": "float64",
        "p50": "float64", "p90": "float64", "no_change": "float64", "p50_no_drift": "float64",
    },
    "margin_simulations": {
        "scenario": "object", "scenario_label": "object", "cost_case": "object",
        "cost_case_label": "object", "simulation": "int64", "margin_aud": "float64",
    },
    "decision_summary": {
        "scenario": "object", "scenario_label": "object", "cost_case": "object",
        "cost_case_label": "object", "forecast_week": "object", "price_now": "float64",
        "break_even_change": "float64", "aud_per_point": "float64",
        "cost_per_kg_gained": "float64", "kg_value": "float64",
        "median": "float64", "median_low": "float64", "median_high": "float64",
        "mean": "float64", "p10": "float64", "worst_10_mean": "float64", "p90": "float64",
        "p_win": "float64", "loss_limit": "float64", "p_large_loss": "float64",
    },
    "season_by_week": {
        "week": "int64", "windows": "int64", "typical_windows": "float64",
        "low_confidence": "bool", "season_median_change": "float64",
        "all_median_change": "float64", "difference": "float64",
        "difference_low": "float64", "difference_high": "float64",
        "interval_excludes_zero_uncorrected": "bool", "is_decision_week": "bool",
    },
    "season_year_week": {
        "year": "int64", "iso_week": "int64", "window_start": "object",
        "change_8w": "float64", "crosses_year_end": "bool",
        "beats_break_even_feedlot": "bool", "beats_break_even_pasture": "bool",
    },
}
LOG_COPY = "forecast_log"


def band_table(con, run_date):
    """One row: the heavy steer band that make_forecasts.py logs when it runs
    on `run_date` (it uses the newest complete week that ended before then)."""
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    quantiles = config["heavy_steer_band"]["quantiles"]
    prices = live_model.load_heavy_steer_weekly(con)
    band, naive = live_model.heavy_steer_forecasts(prices, run_date, quantiles)
    week = band["forecast_week"]
    row = {
        "run_date": run_date.isoformat(),
        "forecast_week": week.date().isoformat(),
        "target_week": (week + pd.Timedelta(weeks=live_model.HORIZON_WEEKS)).date().isoformat(),
        "target_known_on": live_model.target_known_on(pd.DatetimeIndex([week]))[0].date().isoformat(),
        "horizon_weeks": live_model.HORIZON_WEEKS,
        "history_windows": band["train_rows"],
        "price_now": band["price_now"],
        **{live_model.quantile_column(q): band[live_model.quantile_column(q)] for q in quantiles},
        "no_change": naive["predicted_price"],
        "p50_no_drift": band["p50_no_drift"],
    }
    return pd.DataFrame([row])


def margin_tables(inputs):
    """The simulated margins (long table) and the decision and risk summary,
    for every scenario x cost case, from the functions sell_or_wait.py prints."""
    price_now, changes = inputs["price_now"], inputs["changes"]
    sims, summary = [], []
    for key, scenario in s.SCENARIOS.items():
        rule = s.decision_rule(price_now, scenario)
        cases = s.cost_cases(price_now, scenario)
        for case, margin_of in cases.items():
            margin = margin_of(changes)
            labels = {"scenario": key, "scenario_label": scenario["label"],
                      "cost_case": case, "cost_case_label": COST_CASES[case]}
            sims.append(pd.DataFrame({**labels, "simulation": np.arange(len(margin)),
                                      "margin_aud": margin}))
            low, high = s.median_interval(changes, margin_of)
            risk = s.risk_summary(margin, inputs["loss_limit"])
            if case == "full_costs":
                break_even, per_kg = rule["break_even"], rule["gain_cost_full"]
            else:
                break_even = s.break_even_change(price_now, scenario["live_gain"], scenario["feed_cost"])
                per_kg = rule["gain_cost_feed"]
            summary.append({
                **labels, "forecast_week": inputs["last_week"].date().isoformat(),
                "price_now": price_now, "break_even_change": break_even,
                "aud_per_point": rule["per_point"], "cost_per_kg_gained": per_kg,
                "kg_value": rule["kg_value"],
                "median": risk["median"], "median_low": low, "median_high": high,
                "mean": risk["mean"], "p10": risk["p10"], "worst_10_mean": risk["worst_10_mean"],
                "p90": risk["p90"], "p_win": risk["p_win"],
                "loss_limit": inputs["loss_limit"], "p_large_loss": risk["p_large_loss"],
            })
    return pd.concat(sims, ignore_index=True), pd.DataFrame(summary)


def season_table(inputs):
    """One row per decision week 1-52: how many historical windows the season
    has (and the LOW CONFIDENCE mark), and how its median change differs from
    all windows, with the block-bootstrap interval of sell_or_wait.py."""
    changes = inputs["changes"]
    decision_week = int(s.week_of_year([inputs["last_week"]])[0])
    all_median = float(changes.median())
    rows = []
    for week in range(1, 53):
        # Any date in that ISO week works: the functions only use its week number.
        day = pd.Timestamp(date.fromisocalendar(2025, week, 1))
        count, typical, low_conf = s.season_coverage(changes, day)
        diff, low, high = s.season_difference(changes, day)
        rows.append({
            "week": week, "windows": count, "typical_windows": typical,
            "low_confidence": bool(low_conf),
            "season_median_change": float(s.season_changes(changes, day).median()),
            "all_median_change": all_median,
            "difference": diff, "difference_low": low, "difference_high": high,
            "interval_excludes_zero_uncorrected": bool(low > 0 or high < 0),
            "is_decision_week": week == decision_week,
        })
    return pd.DataFrame(rows)


def window_table(inputs):
    """One row per historical 8-week window the simulation draws from (the
    same changes as sell_or_wait.py): its year and week, the change, whether
    it spans New Year, and whether it beats today's full-cost break-even of
    each scenario. Only percentage changes: no prices."""
    changes = inputs["changes"]
    starts = changes.index
    # A window compares the last day of its start week with the last day of
    # the week HORIZON_WEEKS later; it crosses the year end if they fall in
    # different calendar years.
    first_day = starts + pd.Timedelta(days=6)
    last_day = starts + pd.Timedelta(weeks=s.HORIZON_WEEKS, days=6)
    table = pd.DataFrame({
        "year": starts.year,
        "iso_week": s.week_of_year(starts),
        "window_start": starts.strftime("%Y-%m-%d"),
        "change_8w": changes.to_numpy(),
        "crosses_year_end": first_day.year != last_day.year,
    })
    for key, scenario in s.SCENARIOS.items():
        break_even = s.full_cost_break_even(inputs["price_now"], scenario)
        table[f"beats_break_even_{key}"] = table["change_8w"] > break_even
    return table.astype(SCHEMAS["season_year_week"])


def band_run_date(as_of):
    """The run date at which the band uses exactly the week `as_of`: the
    Monday after it (that week ended the day before). Today for "latest"."""
    if isinstance(as_of, str) and as_of == "latest":
        return date.today()
    return (pd.Timestamp(as_of) + pd.Timedelta(weeks=1)).date()


def build_tables(con, as_of=s.PUBLISHED_AS_OF):
    """Return every dashboard table as {name: DataFrame}, columns in SCHEMAS
    order, with the prices up to the week `as_of` (the published week by
    default; "latest" for every week)."""
    run_date = band_run_date(as_of)
    inputs = s.decision_inputs(con, as_of)
    sims, summary = margin_tables(inputs)
    tables = {
        "heavy_steer_band": band_table(con, run_date),
        "margin_simulations": sims,
        "decision_summary": summary,
        "season_by_week": season_table(inputs),
        "season_year_week": window_table(inputs),
    }
    return {name: t[list(SCHEMAS[name])].astype(SCHEMAS[name]) for name, t in tables.items()}


def write_tables(tables, out_dir=OUT_DIR, log_path=LOG_PATH):
    """Write the tables and the copy of the forecast log; return the paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, table in tables.items():
        path = out_dir / f"{name}.csv"
        table.to_csv(path, index=False, float_format="%.6g")
        paths.append(path)
    log_copy = out_dir / f"{LOG_COPY}.csv"
    shutil.copyfile(log_path, log_copy)
    return paths + [log_copy]


def parse_as_of(text):
    """--as-of value: "latest", or a date whose week is used."""
    return "latest" if text == "latest" else pd.Timestamp(text)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Write the Power BI tables.")
    parser.add_argument("--as-of", type=parse_as_of, default=s.PUBLISHED_AS_OF,
                        help='week of the figures: "latest" or YYYY-MM-DD '
                             f"(default: the published week, {s.PUBLISHED_AS_OF.date()})")
    as_of = parser.parse_args(argv).as_of
    con = duckdb.connect(str(DB_PATH), read_only=True)
    tables = build_tables(con, as_of)
    print(f"Figures as of the week of {tables['decision_summary']['forecast_week'].iloc[0]}")
    for path in write_tables(tables):
        rows = sum(1 for _ in path.open(encoding="utf-8")) - 1
        print(f"{path.relative_to(ROOT)}: {rows} rows")


if __name__ == "__main__":
    main()
