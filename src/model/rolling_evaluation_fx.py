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

import duckdb
import pandas as pd

from baseline_vs_climate import (
    DB_PATH, HOLDOUT_START, HORIZON_WEEKS, build_dataset, evaluate, load_prices,
    targets_known_before,
)
from rolling_evaluation_market import MARKET_SERIES, MIN_TEST_WEEKS
from rolling_evaluation_v2 import load_series

DEV_YEARS = range(2012, HOLDOUT_START.year)


def load_fx(con):
    """Return the daily AUD/USD rate, oldest first (columns obs_date, value)."""
    df = con.execute("""
        SELECT CAST(date AS DATE) AS obs_date, aud_usd AS value
        FROM raw_rba_aud_usd ORDER BY obs_date
    """).df()
    df["obs_date"] = pd.to_datetime(df["obs_date"]).astype("datetime64[ns]")
    return df


def to_aud(usd_observations, fx):
    """Convert a US-dollar price series into Australian dollars.

    Each observation is matched with the latest exchange rate on or before
    its date (at most 5 days old). Because A$1 = x US dollars, a price in
    US dollars is divided by x to get Australian dollars.

    Args:
        usd_observations: DataFrame with obs_date and value (US dollars).
        fx: DataFrame with obs_date and value (the AUD/USD rate).

    Returns:
        A DataFrame with obs_date and value in Australian dollars.
    """
    rates = fx.rename(columns={"obs_date": "fx_date", "value": "fx_rate"})
    merged = pd.merge_asof(
        usd_observations, rates,
        left_on="obs_date", right_on="fx_date",
        direction="backward", tolerance=pd.Timedelta(days=5),
    )
    merged["value"] = merged["value"] / merged["fx_rate"]
    return merged.dropna(subset=["value"])[["obs_date", "value"]]


def weekly_features(observations, prefix, weeks):
    """Build weekly features from one observed series with a uniform lag.

    For each week, the latest observation dated on or before the Sunday
    before that week is used (at most 10 days old). The features are
    relative, so they do not depend on the units of the series.

    Args:
        observations: DataFrame with obs_date and value, oldest first.
        prefix: Prefix for the feature names.
        weeks: The Mondays that index the modelling table.

    Returns:
        A DataFrame indexed by week with three features.
    """
    calendar = pd.DataFrame({"week_start": weeks})
    calendar["reference_date"] = (
        calendar["week_start"] - pd.Timedelta(days=1)
    ).astype("datetime64[ns]")

    # merge_asof matches each reference date with the latest observation on
    # or before it ("backward").
    merged = pd.merge_asof(
        calendar, observations,
        left_on="reference_date", right_on="obs_date",
        direction="backward", tolerance=pd.Timedelta(days=10),
    )
    price = merged.set_index("week_start")["value"]

    features = pd.DataFrame(index=weeks)
    features[f"{prefix}_change_4w"] = price / price.shift(4) - 1
    features[f"{prefix}_change_12w"] = price / price.shift(12) - 1
    features[f"{prefix}_vs_52w"] = price / price.rolling(52, min_periods=40).mean() - 1
    return features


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


def build_fx_dataset(con, keep_unknown_targets=False):
    """Return the modelling table with every feature, and the model variants.

    Shared with src/forecast/make_forecasts.py, so live forecasts use exactly
    the features that were evaluated here.

    Args:
        con: A DuckDB connection.
        keep_unknown_targets: Also keep the latest weeks, whose target is not
            known yet (see build_dataset).

    Returns:
        A tuple (DataFrame indexed by week, dict of variant -> feature columns).
    """
    data = build_dataset(con, keep_unknown_targets=keep_unknown_targets)
    weeks = pd.date_range(
        data.index.min() - pd.Timedelta(weeks=60), data.index.max(), freq="W-MON"
    )

    # Exchange rate features, and the 90CL beef price converted to AUD.
    fx = load_fx(con)
    beef_usd = load_series(con, *MARKET_SERIES["beef_90cl"])
    features = pd.concat([
        weekly_features(fx, "aud_usd", weeks),
        weekly_features(to_aud(beef_usd, fx), "beef_90cl_aud", weeks),
    ], axis=1)
    data = data.join(features)

    # Distance of the EYCI to its 52-week average, computed on the complete
    # weekly calendar so that 52 rows really are 52 weeks.
    prices = load_prices(con)["eyci_price"]
    data["price_vs_52w"] = (
        prices / prices.rolling(52, min_periods=40).mean() - 1
    ).reindex(data.index)

    relative = ["price_change_4w", "price_vs_52w", "week_of_year"]
    climate = [c for c in data.columns if c.startswith(("rain_", "max_temp_"))]
    fx_cols = [c for c in data.columns if c.startswith("aud_usd_")]
    beef_cols = [c for c in data.columns if c.startswith("beef_90cl_aud_")]

    variants = {
        "R_base": relative,
        "R_clim": relative + climate,
        "R_fx": relative + fx_cols,
        "R_fx_beef": relative + fx_cols + beef_cols,
        "R_clim_fx": relative + climate + fx_cols,
    }
    return data, variants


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