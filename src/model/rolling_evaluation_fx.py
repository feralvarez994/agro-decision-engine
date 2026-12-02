"""Does the AUD/USD exchange rate improve the 8-week EYCI forecast?

Protocol:

1. Five model variants are defined below. All use only relative features
   (no price level), which worked better in the previous experiments.
2. Development years 2012-2023: each year is a test period, the models are
   trained only on earlier years (with an 8-week gap to avoid leakage).
   Only forecasts whose outcome is known before 2024-01-01 count, so no
   2024 price enters the development error.
3. The variant with the lowest average error in the development years is
   selected.
4. The selected variant, R_base and the naive baseline are then evaluated
   on 2024-2026.

2024-2026 is NOT a holdout. It was planned as one, but the earlier
experiments (baseline_vs_climate.py and the rolling_evaluation scripts)
had already evaluated every year up to the newest data on 2026-12-01/02,
and the features, hyperparameters and variants were chosen after seeing
those results. The 2024-2026 figures are therefore reported as "seen
during development". Out-of-sample evidence can only come from forecasts
made from now on (src/forecast/make_forecasts.py).

AUD/USD means US dollars per Australian dollar (RBA "A$1=USD"). A US price in
US dollars is converted to Australian dollars by dividing it by that rate.
"""

import sys
from pathlib import Path

import duckdb
import pandas as pd

# The shared model code lives in src/forecast/live_model.py.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "forecast"))
from baseline_vs_climate import (  # noqa: E402
    DB_PATH, HOLDOUT_START, evaluate, targets_known_before,
)
from live_model import HORIZON_WEEKS, build_fx_dataset  # noqa: E402
from rolling_evaluation_market import MIN_TEST_WEEKS  # noqa: E402

DEV_YEARS = range(2012, HOLDOUT_START.year)


def run_years(data, years, variants, targets_known_before_date=None):
    """Run one train/test experiment per year and return the MAE of each model.

    Args:
        data: The modelling table (features plus the 8-week-ahead target).
        years: The years to use, one at a time, as the test period.
        variants: A dict mapping a model name to its list of feature columns.
        targets_known_before_date: If given, test rows whose outcome is only
            known on or after this date are left out (for example the last
            weeks of 2023, whose targets are 2024 prices).

    Returns:
        A DataFrame with one row per year: the baseline MAE and the MAE of
        every variant, in c/kg.
    """
    rows = []
    for year in years:
        test_start = pd.Timestamp(f"{year}-01-01")
        test_end = pd.Timestamp(f"{year + 1}-01-01")

        # Train only on the past, leaving an 8-week gap: each training target
        # looks 8 weeks ahead and must not reach into the test year.
        train = data[data.index < test_start - pd.Timedelta(weeks=HORIZON_WEEKS)]
        test = data[(data.index >= test_start) & (data.index < test_end)]
        if targets_known_before_date is not None:
            test = targets_known_before(test, targets_known_before_date)
        if len(test) < MIN_TEST_WEEKS:
            continue

        # Baseline: the price in 8 weeks equals today's price.
        row = {
            "year": year,
            "baseline": (test["price_now"] - test["target_price"]).abs().mean(),
        }
        for label, columns in variants.items():
            row[label] = evaluate(label, columns, train, test)["mae_c_per_kg"]
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(results, labels):
    """Print the table and the average MAE with yearly win counts."""
    n = len(results)
    print(results.round(1).to_string(index=False))
    print(f"\nAverage MAE, years better than baseline, years better than R_base (of {n}):")
    print(f"  {'baseline':12s} {results['baseline'].mean():6.1f}")
    for label in labels:
        vs_base = (results[label] < results["baseline"]).sum()
        vs_r = "-" if label == "R_base" else f"{(results[label] < results['R_base']).sum():2d}"
        print(f"  {label:12s} {results[label].mean():6.1f}   {vs_base:2d}   {vs_r}")


def main():
    """Run the protocol: development years first, then 2024-2026."""
    con = duckdb.connect(str(DB_PATH), read_only=True)
    data, variants = build_fx_dataset(con)
    print(f"AUD/USD features available for {data['aud_usd_change_4w'].notna().mean():.0%} "
          f"of the {len(data)} modelling weeks\n")

    # Step 1: development years.
    print("=== DEVELOPMENT YEARS 2012-2023 (MAE in c/kg, lower is better) ===\n")
    dev = run_years(data, DEV_YEARS, variants, targets_known_before_date=HOLDOUT_START)
    summarize(dev, list(variants))

    # Step 2: select the variant with the lowest average error in development.
    selected = min(variants, key=lambda label: dev[label].mean())
    dev_beats_baseline = dev[selected].mean() < dev["baseline"].mean()
    print(f"\nSelected variant (lowest development error): {selected}")
    print(f"It beats the baseline on average in development: {dev_beats_baseline}")

    # Step 3: 2024-2026, which was seen during development (see the docstring).
    seen_years = range(HOLDOUT_START.year, data.index.max().year + 1)
    chosen = {"R_base": variants["R_base"]}
    chosen[selected] = variants[selected]
    print(f"\n=== {HOLDOUT_START.year}-{data.index.max().year} "
          f"(seen during development, NOT out-of-sample) ===\n")
    seen = run_years(data, seen_years, chosen)
    summarize(seen, list(chosen))

    improved = dev_beats_baseline and seen[selected].mean() < seen["baseline"].mean()
    print(f"\nVariant {selected} beats the baseline on average in both periods: {improved}")
    print("Neither period is out-of-sample: see forecasts/forecast_log.csv for that.")


if __name__ == "__main__":
    main()