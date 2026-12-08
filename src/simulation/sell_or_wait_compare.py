"""Compare the sell-or-wait simulation across price indicators and history windows.

Three questions are answered in one run:
1. Does valuing the animal with the National Heavy Steer Indicator (c/kg live
   weight, grown steers bought by processors) change the result compared with
   the EYCI (c/kg carcass weight, young cattle)?
2. Does the result depend on which part of the history is used? (Volatility
   rose a lot after 2020.)
3. How much of the result comes from the upward drift of nominal prices?

The same animal is valued both ways: 480 kg live weight, which is 250 kg of
carcass at the assumed 52% dressing percentage. The scenarios (live-weight
gain and feed cost per day) are the ones of sell_or_wait.py.

Each median comes with its bootstrap interval (sell_or_wait.median_interval),
and the table marks the variants where that interval crosses 0.

This script only reads the database and prints a table.
"""

import duckdb
import numpy as np
import pandas as pd

from sell_or_wait import (
    DB_PATH, DRESSING_PERCENTAGE, HISTORY_START, HORIZON_DAYS, HORIZON_WEEKS, INTERVAL, LIVE_WEIGHT_KG,
    N_SIMULATIONS, PUBLISHED_AS_OF, RNG_SEED, SCENARIOS, load_heavy_steer_weekly, load_weekly_prices,
    decision_week, median_interval, prices_as_of,
)
SINCE_START = f"since {HISTORY_START[:4]}"
WINDOWS = [SINCE_START, "last 5 years", f"{SINCE_START}, no drift"]


def horizon_changes(prices):
    """Return the percentage change over HORIZON_WEEKS for every start week."""
    return (prices.shift(-HORIZON_WEEKS) / prices - 1).dropna()


def select_window(changes, window):
    """Return the part of the historical changes that belongs to a window.

    Args:
        changes: Historical price changes indexed by start week.
        window: One of the names in WINDOWS.
    """
    since_2010 = changes[changes.index >= HISTORY_START]
    if window == SINCE_START:
        return since_2010
    if window == "last 5 years":
        return changes[changes.index >= changes.index.max() - pd.DateOffset(years=5)]
    return remove_drift(since_2010)


def remove_drift(changes):
    """Reduce every change by the median, so the typical change becomes 0 and
    only the spread remains."""
    return changes - np.median(changes)


def simulate(price_now, changes, weight_now, weight_future, feed_cost):
    """Return the break-even price change and the simulated extra money per animal.

    Args:
        price_now: Latest price in cents per kg.
        changes: Historical price changes to sample from.
        weight_now: Weight today, in the unit of the price (kg).
        weight_future: Weight after waiting, in the same unit.
        feed_cost: Total feed cost of the waiting period, in AUD.

    Returns:
        A tuple (break-even price change, array of extra money per animal).
    """
    # A fresh generator with a fixed seed: every row draws changes in the
    # same random order, so rows can be compared fairly.
    rng = np.random.default_rng(RNG_SEED)
    drawn = rng.choice(np.asarray(changes), size=N_SIMULATIONS, replace=True)
    sell_now = price_now / 100 * weight_now
    wait = price_now * (1 + drawn) / 100 * weight_future
    break_even = (sell_now + feed_cost) / (price_now / 100 * weight_future) - 1
    return break_even, wait - feed_cost - sell_now


def load_series(con, as_of=PUBLISHED_AS_OF):
    """Return {name: (weekly prices, weight factor)} for the two indicators,
    up to the week `as_of` (the published week by default, see
    sell_or_wait.prices_as_of).

    The EYCI is a carcass price, so the animal is valued by its carcass
    weight (factor = dressing percentage); the heavy steer is a live-weight
    price (factor 1).
    """
    return {
        "EYCI (c/kg cwt)": (prices_as_of(load_weekly_prices(con), as_of), DRESSING_PERCENTAGE),
        "Heavy steer (c/kg lwt)": (prices_as_of(load_heavy_steer_weekly(con), as_of), 1.0),
    }


def comparison_table(series):
    """Return one row per indicator, scenario and history window.

    Each row has the break-even change, the percentiles of the margin, the
    median with its bootstrap interval (median_low, median_high) and whether
    that interval crosses 0.
    """
    rows = []
    for name, (prices, factor) in series.items():
        price_now = prices.loc[decision_week(prices)]
        weight_now = LIVE_WEIGHT_KG * factor
        changes = horizon_changes(prices)
        for scenario in SCENARIOS.values():
            # The animal gains live weight; convert to the weight of the price unit.
            gain = scenario["live_gain"] * HORIZON_DAYS * factor
            feed_cost = scenario["feed_cost"] * HORIZON_DAYS
            for window in WINDOWS:
                sample = select_window(changes, window)
                break_even, margin = simulate(price_now, sample, weight_now, weight_now + gain, feed_cost)

                # Interval of the median: resample the window's own history by
                # calendar year. The "no drift" variant removes the drift of
                # each resampled history, so its interval stays near its point.
                drift_free = window.endswith("no drift")
                history = select_window(changes, SINCE_START) if drift_free else sample

                def margin_of(c, p=price_now, wn=weight_now, g=gain, fc=feed_cost, df=drift_free):
                    return simulate(p, remove_drift(c) if df else c, wn, wn + g, fc)[1]

                low, high = median_interval(history, margin_of)
                rows.append({
                    "price": name,
                    "scenario": scenario["label"],
                    "history": window,
                    "windows": len(sample),
                    "std": f"{sample.std():.1%}",
                    "break_even": f"{break_even:+.1%}",
                    "p10": round(np.quantile(margin, 0.10)),
                    "median": round(np.median(margin)),
                    "median_low": round(low),
                    "median_high": round(high),
                    "crosses_0": low <= 0 <= high,
                    "p90": round(np.quantile(margin, 0.90)),
                    "P_wait_wins": f"{(margin > 0).mean():.0%}",
                })
    return pd.DataFrame(rows)


def main():
    """Print the comparison table."""
    con = duckdb.connect(str(DB_PATH), read_only=True)
    series = load_series(con)
    print(f"Animal: {LIVE_WEIGHT_KG:.0f} kg live ({LIVE_WEIGHT_KG * DRESSING_PERCENTAGE:.0f} kg carcass "
          f"at {DRESSING_PERCENTAGE:.0%}), waiting {HORIZON_WEEKS} weeks\n")
    for name, (prices, factor) in series.items():
        price_now = prices.loc[decision_week(prices)]
        print(f"{name}: latest price {price_now:.1f}, animal worth "
              f"A${price_now / 100 * LIVE_WEIGHT_KG * factor:,.0f} today")

    table = comparison_table(series)
    print("\nExtra money from waiting (A$ per animal); P_wait_wins = share of simulations above zero;")
    print(f"median_low/high = {INTERVAL:.0%} interval of the median (block bootstrap by calendar year);")
    print("crosses_0 = True means the sign of the median is not established.\n")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()