"""Simulate a "sell now vs wait" decision for one head of cattle.

The forecasting models did not beat a naive baseline, so instead of
predicting the price we measure how much it has historically moved over
the decision horizon, and ask whether waiting is likely to pay off.

Method (empirical bootstrap):
1. Take the latest EYCI price.
2. Collect the historical percentage changes over the horizon.
3. Draw 10,000 of them at random and apply each to today's price.
4. Compare revenue from selling now against waiting, after feed costs.

The cost figures below are ILLUSTRATIVE PLACEHOLDERS, not real farm data.
Replace them before drawing any conclusion.
"""

from pathlib import Path

import duckdb
import matplotlib

matplotlib.use("Agg")  # draw to files only, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DB_PATH = Path("data/agro.duckdb")
OUTPUT_DIR = Path("docs")

HORIZON_WEEKS = 8
HISTORY_START = "2010-01-01"   # only changes from this date onwards are used
N_SIMULATIONS = 10_000
RNG_SEED = 42                  # fixed seed makes the results reproducible

# Illustrative placeholders (replace with real figures):
CARCASS_WEIGHT_KG = 250.0      # carcass weight per animal today
GAIN_KG_PER_WEEK = 2.0         # carcass weight gained per week
FEED_COST_PER_WEEK = 15.0      # AUD per animal per week

SOURCE_NOTE = "Source: Meat & Livestock Australia (NLRS). Reproduced courtesy of Meat & Livestock Australia Limited - www.mla.com.au"


def load_weekly_prices(con):
    """Return one EYCI price per week on a complete weekly calendar.

    Only complete weeks (7 days of price) are kept. Missing weeks, such as
    the year-end break, stay empty (NaN) and are never filled with
    invented prices, so shifting N rows always means N real weeks.
    """
    prices = con.execute("""
        SELECT week_start, eyci_price
        FROM weekly_price
        WHERE price_days = 7
        ORDER BY week_start
    """).df()
    prices["week_start"] = pd.to_datetime(prices["week_start"])
    prices = prices.set_index("week_start")["eyci_price"]
    full_index = pd.date_range(prices.index.min(), prices.index.max(), freq="W-MON")
    return prices.reindex(full_index)


def historical_changes(prices, weeks):
    """Return the percentage price change over `weeks`, for every start week.

    Each value answers: if I had waited `weeks` weeks from this week, by
    what fraction would the price have changed?
    """
    changes = prices.shift(-weeks) / prices - 1
    return changes[changes.index >= HISTORY_START].dropna()


def simulate_margin(price_now, changes, rng):
    """Simulate the extra money per animal from waiting instead of selling.

    Args:
        price_now: Latest price in cents per kg of carcass weight.
        changes: Historical price changes over the horizon (fractions).
        rng: A numpy random generator.

    Returns:
        An array with one value per simulation: AUD per animal gained
        (positive) or lost (negative) by waiting.
    """
    # Draw random historical changes, with replacement.
    drawn = rng.choice(changes.to_numpy(), size=N_SIMULATIONS, replace=True)

    # Revenue: price is in cents/kg, so divide by 100 to get dollars.
    sell_now = price_now / 100 * CARCASS_WEIGHT_KG
    future_weight = CARCASS_WEIGHT_KG + GAIN_KG_PER_WEEK * HORIZON_WEEKS
    wait = price_now * (1 + drawn) / 100 * future_weight
    holding_cost = FEED_COST_PER_WEEK * HORIZON_WEEKS
    return wait - holding_cost - sell_now


def plot_fan_chart(prices, last_week, path):
    """Draw the range of possible prices over the next HORIZON_WEEKS weeks.

    For each horizon h = 1..8 we take the historical h-week changes and
    plot their 10-90% and 25-75% ranges around the median.
    """
    price_now = prices.loc[last_week]
    horizons = list(range(HORIZON_WEEKS + 1))
    dates = [last_week + pd.Timedelta(weeks=h) for h in horizons]

    def band(quantile):
        values = [price_now]  # at horizon 0 the price is known
        for h in horizons[1:]:
            values.append(price_now * (1 + historical_changes(prices, h).quantile(quantile)))
        return values

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.fill_between(dates, band(0.10), band(0.90), alpha=0.25, label="10-90% range")
    ax.fill_between(dates, band(0.25), band(0.75), alpha=0.40, label="25-75% range")
    ax.plot(dates, band(0.50), linewidth=2, label="Median")
    ax.set_title(f"EYCI price: historical range of outcomes over {HORIZON_WEEKS} weeks")
    ax.set_ylabel("Price (c/kg carcass weight)")
    ax.legend()
    fig.text(0.01, 0.01, SOURCE_NOTE, fontsize=6)
    fig.autofmt_xdate()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_margin_distribution(margin, path):
    """Draw the distribution of the extra money from waiting, per animal."""
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(margin, bins=60, alpha=0.8)
    ax.axvline(0, linewidth=2, linestyle="--", label="Break-even")
    ax.axvline(np.median(margin), linewidth=2, label="Median")
    ax.set_title(f"Waiting {HORIZON_WEEKS} weeks vs selling now (illustrative costs)")
    ax.set_xlabel("AUD per animal gained (+) or lost (-) by waiting")
    ax.set_ylabel("Number of simulations")
    ax.legend()
    fig.text(0.01, 0.01, SOURCE_NOTE, fontsize=6)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    """Run the simulation, print a summary and save the two charts."""
    con = duckdb.connect(str(DB_PATH), read_only=True)
    prices = load_weekly_prices(con)
    last_week = prices.dropna().index.max()
    price_now = prices.loc[last_week]

    changes = historical_changes(prices, HORIZON_WEEKS)
    rng = np.random.default_rng(RNG_SEED)
    margin = simulate_margin(price_now, changes, rng)

    print(f"Latest price: {price_now:.1f} c/kg (week of {last_week.date()})")
    print(f"Historical {HORIZON_WEEKS}-week changes used: {len(changes)} "
          f"(since {HISTORY_START})")
    print(f"Typical change: 10th pct {changes.quantile(0.10):+.1%}, "
          f"median {changes.median():+.1%}, 90th pct {changes.quantile(0.90):+.1%}")
    print(f"\nExtra money from waiting {HORIZON_WEEKS} weeks (AUD per animal, "
          f"illustrative costs):")
    print(f"  10th percentile: {np.quantile(margin, 0.10):8.0f}")
    print(f"  Median:          {np.median(margin):8.0f}")
    print(f"  90th percentile: {np.quantile(margin, 0.90):8.0f}")
    print(f"  Probability that waiting beats selling now: {(margin > 0).mean():.0%}")

    OUTPUT_DIR.mkdir(exist_ok=True)
    plot_fan_chart(prices, last_week, OUTPUT_DIR / "price_fan_chart.png")
    plot_margin_distribution(margin, OUTPUT_DIR / "margin_distribution.png")
    print(f"\nCharts saved in {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()