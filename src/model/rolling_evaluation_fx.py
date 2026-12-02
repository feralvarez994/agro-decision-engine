"""Does the AUD/USD exchange rate improve the 8-week EYCI forecast?

Protocol, fixed BEFORE looking at any result:

1. Five model variants are defined below. All use only relative features
   (no price level), which worked better in the previous experiment.
2. Development years 2012-2023: each year is a test period, the models are
   trained only on earlier years (with an 8-week gap to avoid leakage).
3. The variant with the lowest average error in the development years is
   selected, without looking at 2024-2026.
4. The holdout years 2024-2026 are then evaluated ONCE, for the selected
   variant, for R_base and for the naive baseline.

A variant is only considered an improvement if it beats the naive baseline
on average both in the development years and in the holdout. After seeing
the holdout, the experiment must not be modified and re-run.

AUD/USD means US dollars per Australian dollar (RBA "A$1=USD"). A US price in
US dollars is converted to Australian dollars by dividing it by that rate.
"""

import duckdb
import pandas as pd

from baseline_vs_climate import DB_PATH, HORIZON_WEEKS, build_dataset, evaluate, load_prices
from rolling_evaluation_market import MARKET_SERIES, MIN_TEST_WEEKS
from rolling_evaluation_v2 import load_series

DEV_YEARS = range(2012, 2024)
HOLDOUT_FIRST_YEAR = 2024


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


def run_years(data, years, variants):
    """Run one train/test experiment per year and return the MAE of each model.

    Args:
        data: The modelling table (features plus the 8-week-ahead target).
        years: The years to use, one at a time, as the test period.
        variants: A dict mapping a model name to its list of feature columns.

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
    """Run the protocol: development years first, then the holdout once."""
    con = duckdb.connect(str(DB_PATH), read_only=True)
    data = build_dataset(con)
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
    print(f"AUD/USD features available for {data['aud_usd_change_4w'].notna().mean():.0%} "
          f"of the {len(data)} modelling weeks\n")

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

    # Step 1: development years.
    print("=== DEVELOPMENT YEARS 2012-2023 (MAE in c/kg, lower is better) ===\n")
    dev = run_years(data, DEV_YEARS, variants)
    summarize(dev, list(variants))

    # Step 2: select the variant with the lowest average error in development.
    selected = min(variants, key=lambda label: dev[label].mean())
    dev_beats_baseline = dev[selected].mean() < dev["baseline"].mean()
    print(f"\nSelected variant (lowest development error): {selected}")
    print(f"It beats the baseline on average in development: {dev_beats_baseline}")

    # Step 3: the holdout, evaluated once.
    holdout_years = range(HOLDOUT_FIRST_YEAR, data.index.max().year + 1)
    chosen = {"R_base": variants["R_base"]}
    chosen[selected] = variants[selected]
    print(f"\n=== HOLDOUT {HOLDOUT_FIRST_YEAR}-{data.index.max().year} (evaluated once) ===\n")
    holdout = run_years(data, holdout_years, chosen)
    summarize(holdout, list(chosen))

    improved = dev_beats_baseline and holdout[selected].mean() < holdout["baseline"].mean()
    print(f"\nVariant {selected} beats the baseline on average in BOTH periods: {improved}")


if __name__ == "__main__":
    main()