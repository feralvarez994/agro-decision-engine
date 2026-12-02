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

This script only reads the database and prints a table.
"""

import duckdb
import numpy as np
import pandas as pd

from sell_or_wait import (
    DB_PATH, DRESSING_PERCENTAGE, HORIZON_DAYS, HORIZON_WEEKS,
    N_SIMULATIONS, RNG_SEED, SCENARIOS, load_weekly_prices,
)

LIVE_WEIGHT_KG = 480.0   # ASSUMPTION: live weight of the animal today
WINDOWS = ["since 2010", "last 5 years", "since 2010, no drift"]


def load_heavy_steer_weekly(con):
    """Return one heavy steer price per week on a complete weekly calendar.

    Each week takes the value of its latest day. Only complete weeks (7 days
    of data) are kept. Missing weeks stay empty (NaN) and are never filled.
    """
    df = con.execute("""
        SELECT CAST(date_trunc('week', calendar_date) AS DATE) AS week_start,
               arg_max(indicator_value, calendar_date) AS price,
               COUNT(*) AS days
        FROM raw_mla_heavy_steer_daily
        GROUP BY week_start ORDER BY week_start
    """).df()
    df["week_start"] = pd.to_datetime(df["week_start"])
    prices = df[df["days"] == 7].set_index("week_start")["price"]
    full_index = pd.date_range(prices.index.min(), prices.index.max(), freq="W-MON")
    return prices.reindex(full_index)


def horizon_changes(prices):
    """Return the percentage change over HORIZON_WEEKS for every start week."""
    return (prices.shift(-HORIZON_WEEKS) / prices - 1).dropna()


def select_window(changes, window):
    """Return the part of the historical changes that belongs to a window.

    Args:
        changes: Historical price changes indexed by start week.
        window: One of the names in WINDOWS.
    """
    since_2010 = changes[changes.index >= "2010-01-01"]
    if window == "since 2010":
        return since_2010
    if window == "last 5 years":
        return changes[changes.index >= changes.index.max() - pd.DateOffset(years=5)]
    # Same history without the drift: every change is reduced by the median,
    # so the typical change becomes 0 and only the spread remains.
    return since_2010 - since_2010.median()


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
    drawn = rng.choice(changes.to_numpy(), size=N_SIMULATIONS, replace=True)
    sell_now = price_now / 100 * weight_now
    wait = price_now * (1 + drawn) / 100 * weight_future
    break_even = (sell_now + feed_cost) / (price_now / 100 * weight_future) - 1
    return break_even, wait - feed_cost - sell_now


def main():
    """Print the comparison table."""
    con = duckdb.connect(str(DB_PATH), read_only=True)
    series = {
        "EYCI (c/kg cwt)": load_weekly_prices(con),
        "Heavy steer (c/kg lwt)": load_heavy_steer_weekly(con),
    }
    # The EYCI is a carcass price, so the animal is valued by its carcass
    # weight; the heavy steer is a live-weight price.
    carcass_factor = {"EYCI (c/kg cwt)": DRESSING_PERCENTAGE, "Heavy steer (c/kg lwt)": 1.0}

    print(f"Animal: {LIVE_WEIGHT_KG:.0f} kg live ({LIVE_WEIGHT_KG * DRESSING_PERCENTAGE:.0f} kg carcass "
          f"at {DRESSING_PERCENTAGE:.0%}), waiting {HORIZON_WEEKS} weeks\n")
    rows = []
    for name, prices in series.items():
        price_now = prices.dropna().iloc[-1]
        weight_now = LIVE_WEIGHT_KG * carcass_factor[name]
        print(f"{name}: latest price {price_now:.1f}, animal worth "
              f"A${price_now / 100 * weight_now:,.0f} today")

        changes = horizon_changes(prices)
        for scenario in SCENARIOS.values():
            # The animal gains live weight; convert to the weight of the price unit.
            gain = scenario["live_gain"] * HORIZON_DAYS * carcass_factor[name]
            feed_cost = scenario["feed_cost"] * HORIZON_DAYS
            for window in WINDOWS:
                sample = select_window(changes, window)
                break_even, margin = simulate(price_now, sample, weight_now, weight_now + gain, feed_cost)
                rows.append({
                    "price": name,
                    "scenario": scenario["label"],
                    "history": window,
                    "windows": len(sample),
                    "std": f"{sample.std():.1%}",
                    "break_even": f"{break_even:+.1%}",
                    "p10": round(np.quantile(margin, 0.10)),
                    "median": round(np.median(margin)),
                    "p90": round(np.quantile(margin, 0.90)),
                    "P_wait_wins": f"{(margin > 0).mean():.0%}",
                })

    print("\nExtra money from waiting (A$ per animal); P_wait_wins = share of simulations above zero:\n")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()