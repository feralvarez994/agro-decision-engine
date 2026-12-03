"""The live forecasting model: everything that turns the database into a forecast.

This module holds ONLY the code that changes the logged forecasts:
- the EYCI modelling table (weekly price, target, climate, AUD/USD and
  US beef features) and the model variants;
- the gradient-boosting settings and how a model is trained and applied;
- the heavy steer weekly prices and the sell-or-wait price band;
- the "as of" view that hides anything not yet known on the run date.

Its content defines model_version in forecasts/forecast_log.csv (see
MODEL_FILES in make_forecasts.py), so a change here starts a new version on
purpose. Running, checking and logging live in make_forecasts.py; the
experiments in src/model and src/simulation import their shared pieces from
here, so they evaluate exactly these features.

It imports nothing from the project, only libraries.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

HORIZON_WEEKS = 8   # how far ahead we forecast

# First start week of the historical heavy steer 8-week changes. The only
# definition: the live band, the sell-or-wait simulation, its comparison
# script and the heavy steer load checks all import it from here.
HISTORY_START = "2010-01-01"
# Shallow trees and a low learning rate limit overfitting, which is a real
# risk with only about 1,000 training weeks. config/forecast_model.json must
# use the same values (checked by make_forecasts.py and tests/test_forecasts.py).
MODEL_PARAMS = {"max_depth": 3, "learning_rate": 0.05, "max_iter": 200, "random_state": 42}

# The US imported beef price used as a feature: (DuckDB table, series name).
BEEF_90CL = ("raw_mla_us_imported_beef", "90CL Boneless Beef, NZ/Australia")


class MissingFeatures(ValueError):
    """A feature needed for the forecast week is empty."""


# --- Target timing -----------------------------------------------------------

def target_known_on(weeks):
    """Return the day each forecast's outcome is known.

    The target of the forecast made in week t is the price of week t + 8,
    which is complete on the Sunday that ends that week.

    Args:
        weeks: The Mondays that index the modelling table.
    """
    return weeks + pd.Timedelta(weeks=HORIZON_WEEKS, days=6)


# --- EYCI modelling table ----------------------------------------------------

def load_prices(con):
    """Return one price per week on a complete weekly calendar.

    We keep only complete weeks (7 days of price). The calendar is completed
    with empty rows for missing weeks, so that shifting N rows always means
    N real weeks. We never fill those empty rows with invented prices.
    """
    prices = con.execute("""
        SELECT week_start, eyci_price
        FROM weekly_price
        WHERE price_days = 7
        ORDER BY week_start
    """).df()
    prices["week_start"] = pd.to_datetime(prices["week_start"])
    prices = prices.set_index("week_start")
    full_index = pd.date_range(prices.index.min(), prices.index.max(), freq="W-MON")
    return prices.reindex(full_index)


def load_climate_features(con):
    """Build rolling rainfall and temperature features for each location.

    A rolling sum over 12 weeks means "total rain in the last 12 weeks",
    a way to capture how wet or dry the recent season has been.
    """
    climate = con.execute("""
        SELECT location, week_start, rain_mm, avg_max_temp
        FROM weekly_climate
    """).df()
    climate["week_start"] = pd.to_datetime(climate["week_start"])

    frames = []
    for location, group in climate.groupby("location"):
        group = group.sort_values("week_start").set_index("week_start")
        features = pd.DataFrame(index=group.index)
        features[f"rain_4w_{location}"] = group["rain_mm"].rolling(4).sum()
        features[f"rain_12w_{location}"] = group["rain_mm"].rolling(12).sum()
        features[f"rain_26w_{location}"] = group["rain_mm"].rolling(26).sum()
        features[f"max_temp_8w_{location}"] = group["avg_max_temp"].rolling(8).mean()
        frames.append(features)
    return pd.concat(frames, axis=1)


def build_dataset(con, keep_unknown_targets=False):
    """Combine prices and climate into one table with the forecast target.

    The target is the price HORIZON_WEEKS ahead. Each feature only uses
    information available at the time of the forecast.

    Args:
        keep_unknown_targets: Also keep the latest weeks, whose target is not
            known yet. They cannot be used for training or evaluation, but
            they are the weeks a live forecast is made for.
    """
    prices = load_prices(con)
    data = pd.DataFrame(index=prices.index)
    data["price_now"] = prices["eyci_price"]
    data["price_change_4w"] = data["price_now"] / data["price_now"].shift(4) - 1
    data["week_of_year"] = data.index.isocalendar().week.astype(int)
    data["target_price"] = data["price_now"].shift(-HORIZON_WEEKS)
    data["target_change"] = data["target_price"] / data["price_now"] - 1
    data = data.join(load_climate_features(con))
    # Keep only rows where the price, its recent change and the target exist.
    required = ["price_now", "price_change_4w"]
    if not keep_unknown_targets:
        required.append("target_price")
    return data.dropna(subset=required)


def load_series(con, table, indicator_name):
    """Return the observations of one price series, oldest first.

    Values that are zero or negative are not real prices, so they are
    dropped instead of distorting the percentage changes.

    Args:
        con: An open DuckDB connection.
        table: The raw table to read.
        indicator_name: The series name inside that table.

    Returns:
        A DataFrame with the columns obs_date and value.
    """
    df = con.execute(
        f"SELECT CAST(indicator_date AS DATE) AS obs_date, "
        f"indicator_value AS value FROM {table} "
        f"WHERE indicator_name = ? AND indicator_value > 0 ORDER BY obs_date",
        [indicator_name],
    ).df()
    df["obs_date"] = pd.to_datetime(df["obs_date"]).astype("datetime64[ns]")
    return df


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


def build_fx_dataset(con, keep_unknown_targets=False):
    """Return the modelling table with every feature, and the model variants.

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
    beef_usd = load_series(con, *BEEF_90CL)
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


# --- Training ----------------------------------------------------------------

def make_model(params=None):
    """Return an untrained gradient-boosting model (MODEL_PARAMS by default).

    The model predicts the percentage change of the price over the horizon.
    """
    return HistGradientBoostingRegressor(**(MODEL_PARAMS if params is None else params))


# --- Live forecasts ----------------------------------------------------------

def as_of(data, cutoff):
    """Return the modelling table as it was known on `cutoff`.

    Weeks that had not ended are removed, and targets that were not yet
    published are emptied, so nothing from the future can be used.
    """
    visible = data[data.index + pd.Timedelta(days=6) < pd.Timestamp(cutoff)].copy()
    unknown = target_known_on(visible.index) >= pd.Timestamp(cutoff)
    visible.loc[unknown, ["target_price", "target_change"]] = np.nan
    return visible


def eyci_forecasts(data, models, params, run_date):
    """Forecast the EYCI HORIZON_WEEKS after the newest complete week.

    Args:
        data: Output of build_fx_dataset(con, keep_unknown_targets=True).
        models: Model name -> feature columns ([] = naive baseline).
        params: Hyperparameters of the gradient-boosting models.
        run_date: The day the forecast is made.

    Returns:
        A list of forecast rows (dicts), one per model.

    Raises:
        MissingFeatures: A feature is empty in the forecast week.
    """
    visible = as_of(data, run_date)
    week = visible.index.max()
    row = visible.loc[[week]]
    price_now = float(row["price_now"].iloc[0])
    train = visible.dropna(subset=["target_change"])

    rows = []
    for model, features in models.items():
        if not features:
            predicted = price_now  # "the price stays the same"
        else:
            empty = [f for f in features if row[f].isna().any()]
            if empty:
                raise MissingFeatures(f"{model}: empty features in week {week.date()}: {empty}")
            regressor = make_model(params)
            regressor.fit(train[features], train["target_change"])
            predicted = price_now * (1 + float(regressor.predict(row[features])[0]))
        rows.append({
            "series": "eyci", "model": model, "forecast_week": week,
            "price_now": price_now, "predicted_price": predicted,
            "train_rows": 0 if not features else len(train),
        })
    return rows


# --- Heavy steer band --------------------------------------------------------

def load_heavy_steer_weekly(con):
    """Return one heavy steer price per week on a complete weekly calendar.

    Each week takes the value of its latest day (arg_max). Only complete weeks
    (7 days of data) are kept. Missing weeks stay empty (NaN) and are never
    filled, so shifting N rows always means N real weeks.
    """
    df = con.execute("""
        SELECT CAST(date_trunc('week', calendar_date) AS DATE) AS week_start,
               arg_max(indicator_value, calendar_date) AS price,
               COUNT(*) AS days
        FROM raw_mla_heavy_steer_daily
        GROUP BY week_start
        ORDER BY week_start
    """).df()
    df["week_start"] = pd.to_datetime(df["week_start"])
    prices = df[df["days"] == 7].set_index("week_start")["price"]
    full_index = pd.date_range(prices.index.min(), prices.index.max(), freq="W-MON")
    return prices.reindex(full_index)


def quantile_column(q):
    """Return the log column of a quantile: 0.05 -> "p05", 0.5 -> "p50"."""
    return f"p{round(q * 100):02d}"


def heavy_steer_band(prices, run_date, quantiles, history_start=HISTORY_START):
    """Return the sell-or-wait price band for the newest complete heavy steer week.

    The band is today's price times the historical HORIZON_WEEKS changes
    since `history_start`, at the given quantiles (one column per quantile,
    see quantile_column). predicted_price is the p50, which includes the
    historical drift of the price.

    p50_no_drift is the median price if the expected change were zero: every
    historical change is reduced by their MEAN before taking the median. It
    differs from today's price only by the skew of the changes. (Removing
    the median instead would give exactly today's price, which is already
    the "no_change" row of heavy_steer_forecasts.)
    """
    if 0.5 not in quantiles:
        raise ValueError("the heavy steer band needs the 0.5 quantile (its predicted_price)")
    visible = prices[prices.index + pd.Timedelta(days=6) < pd.Timestamp(run_date)]
    week = visible.dropna().index.max()
    price_now = float(visible.loc[week])
    changes = visible.shift(-HORIZON_WEEKS) / visible - 1
    changes = changes[changes.index >= history_start].dropna()
    row = {
        "series": "heavy_steer", "model": f"bootstrap_since_{history_start[:4]}",
        "forecast_week": week, "price_now": price_now, "train_rows": len(changes),
    }
    for q in quantiles:
        row[quantile_column(q)] = price_now * (1 + float(changes.quantile(q)))
    row["predicted_price"] = row["p50"]
    row["p50_no_drift"] = price_now * (1 + float((changes - changes.mean()).median()))
    return row


def heavy_steer_forecasts(prices, run_date, quantiles, history_start=HISTORY_START):
    """Return the two heavy steer rows of the log: the band, and the naive
    "no_change" forecast (the price stays the same), so that the band's p50
    can be scored against the simplest alternative."""
    band = heavy_steer_band(prices, run_date, quantiles, history_start)
    naive = {
        "series": "heavy_steer", "model": "no_change", "forecast_week": band["forecast_week"],
        "price_now": band["price_now"], "predicted_price": band["price_now"], "train_rows": 0,
    }
    return [band, naive]
