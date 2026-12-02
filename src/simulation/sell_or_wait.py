"""Simulate a "sell now vs wait" decision for one head of cattle, in two scenarios.

The forecasting models did not beat a naive baseline, so instead of
predicting the price we measure how much it has historically moved over
the decision horizon, and ask whether waiting is likely to pay off.

The animal is valued with the National Heavy Steer Indicator (MLA indicator 4):
grown steers bought by processors, quoted in c/kg of LIVE weight. This fits a
480 kg animal better than the EYCI (young cattle, c/kg of carcass weight), and
it removes the need for a dressing percentage.

Method (empirical bootstrap):
1. Take the latest heavy steer price.
2. Collect the historical percentage changes over the horizon.
3. Draw 10,000 of them at random and apply each to today's price.
4. Compare revenue from selling now against waiting, after feed costs.

Two waiting scenarios are compared:
- Feedlot: the animal is fed a feedlot ration (cost and gain from published
  grain-fed trading budgets, Beef Central).
- Pasture + hay: the animal grazes and is supplemented with hay. The gain
  range comes from northern Australian grazing studies (wet-season gains of
  about 0.25-0.75 kg/day, very uncertain) and the hay cost from the Dairy
  Australia / AFIA hay report. These sources do not cover southern regions.

The live weight of the animal is an ASSUMPTION in both scenarios.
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
HORIZON_DAYS = HORIZON_WEEKS * 7
HISTORY_START = "2010-01-01"   # only changes from this date onwards are used
N_SIMULATIONS = 10_000
RNG_SEED = 42                  # fixed seed makes the results reproducible

LIVE_WEIGHT_KG = 480.0         # ASSUMPTION: live weight per animal today
# Only used by sell_or_wait_compare.py, to value the same animal with the EYCI
# (a carcass-weight price). The main simulation does not need it.
DRESSING_PERCENTAGE = 0.52

# Base case of each scenario: live-weight gain (kg/day) and feed cost (A$/day).
SCENARIOS = {
    "feedlot": {"label": "Feedlot ration", "live_gain": 2.0, "feed_cost": 7.5},
    "pasture": {"label": "Pasture + hay", "live_gain": 0.5, "feed_cost": 2.0},
}

SOURCE_NOTE = "Source: Meat & Livestock Australia (NLRS). Reproduced courtesy of Meat & Livestock Australia Limited - www.mla.com.au"


def load_weekly_prices(con):
    """Return one EYCI price per week on a complete weekly calendar.

    Kept because sell_or_wait_compare.py imports it. Only complete weeks
    (7 days of price) are kept. Missing weeks, such as the year-end break,
    stay empty (NaN) and are never filled with invented prices, so shifting
    N rows always means N real weeks.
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


def historical_changes(prices, weeks):
    """Return the percentage price change over `weeks`, for every start week.

    Each value answers: if I had waited `weeks` weeks from this week, by
    what fraction would the price have changed?
    """
    changes = prices.shift(-weeks) / prices - 1
    return changes[changes.index >= HISTORY_START].dropna()


def waiting_economics(live_gain, feed_cost_per_day):
    """Return the live weights and the feed cost of waiting.

    Args:
        live_gain: Live-weight gain per animal per day, in kg.
        feed_cost_per_day: Feed cost per animal per day, in AUD.

    Returns:
        A tuple (live weight today, live weight after waiting, total feed
        cost over the waiting period). No dressing percentage is needed
        because the price is quoted per kg of live weight.
    """
    future_weight = LIVE_WEIGHT_KG + live_gain * HORIZON_DAYS
    return LIVE_WEIGHT_KG, future_weight, feed_cost_per_day * HORIZON_DAYS


def break_even_change(price_now, live_gain, feed_cost_per_day):
    """Return the price change at which waiting and selling now are equal.

    Solves price_now/100 * weight_now = price_now*(1+x)/100 * weight_future
    - feed cost, for x. A price change below x means waiting loses money.
    """
    weight_now, weight_future, feed_cost = waiting_economics(live_gain, feed_cost_per_day)
    sell_now = price_now / 100 * weight_now
    return (sell_now + feed_cost) / (price_now / 100 * weight_future) - 1


def simulate_margin(price_now, changes, live_gain, feed_cost_per_day):
    """Simulate the extra money per animal from waiting instead of selling.

    Args:
        price_now: Latest price in cents per kg of live weight.
        changes: Historical price changes over the horizon (fractions).
        live_gain: Live-weight gain per animal per day, in kg.
        feed_cost_per_day: Feed cost per animal per day, in AUD.

    Returns:
        An array with one value per simulation: AUD per animal gained
        (positive) or lost (negative) by waiting.
    """
    # A fresh generator with a fixed seed means every call draws the same
    # price changes, so scenarios can be compared fairly.
    rng = np.random.default_rng(RNG_SEED)
    drawn = rng.choice(changes.to_numpy(), size=N_SIMULATIONS, replace=True)

    weight_now, weight_future, feed_cost = waiting_economics(live_gain, feed_cost_per_day)
    # Revenue: price is in cents/kg, so divide by 100 to get dollars.
    sell_now = price_now / 100 * weight_now
    wait = price_now * (1 + drawn) / 100 * weight_future
    return wait - feed_cost - sell_now


def print_grid(title, price_now, changes, gains, costs):
    """Print how the result changes with the gain and the feed cost.

    Args:
        title: Heading of the table.
        price_now: Latest price in cents per kg of live weight.
        changes: Historical price changes over the horizon.
        gains: Live-weight gains to try (kg/day).
        costs: Feed costs to try (A$/day).
    """
    print(f"\n{title}")
    print("  gain kg/day | feed A$/day | break-even price change | median extra A$ | P(waiting wins)")
    for gain in gains:
        for cost in costs:
            margin = simulate_margin(price_now, changes, gain, cost)
            print(f"  {gain:11.2f} | {cost:11.1f} | "
                  f"{break_even_change(price_now, gain, cost):+23.1%} | "
                  f"{np.median(margin):15.0f} | {(margin > 0).mean():14.0%}")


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
    ax.set_title(f"Heavy steer price: historical range of outcomes over {HORIZON_WEEKS} weeks")
    ax.set_ylabel("Price (c/kg live weight)")
    ax.legend()
    fig.text(0.01, 0.01, SOURCE_NOTE, fontsize=6)
    fig.autofmt_xdate()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_scenarios(margins, path):
    """Draw the margin distribution of every scenario on the same chart.

    Args:
        margins: A dict mapping a scenario key to its array of margins.
        path: Where to save the image.
    """
    everything = np.concatenate(list(margins.values()))
    bins = np.linspace(everything.min(), everything.max(), 70)

    fig, ax = plt.subplots(figsize=(9, 5))
    for key, margin in margins.items():
        s = SCENARIOS[key]
        label = (f"{s['label']}: {s['live_gain']} kg/day, A${s['feed_cost']}/day "
                 f"(median A${np.median(margin):.0f})")
        ax.hist(margin, bins=bins, alpha=0.55, label=label)
    ax.axvline(0, linewidth=2, linestyle="--", color="black", label="Break-even")
    ax.set_title(f"Waiting {HORIZON_WEEKS} weeks vs selling now, by scenario "
                 f"({LIVE_WEIGHT_KG:.0f} kg live, heavy steer price)")
    ax.set_xlabel("AUD per animal gained (+) or lost (-) by waiting")
    ax.set_ylabel("Number of simulations")
    ax.legend()
    fig.text(0.01, 0.01, SOURCE_NOTE, fontsize=6)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    """Run both scenarios, print the results and save the two charts."""
    con = duckdb.connect(str(DB_PATH), read_only=True)
    prices = load_heavy_steer_weekly(con)
    last_week = prices.dropna().index.max()
    price_now = prices.loc[last_week]
    changes = historical_changes(prices, HORIZON_WEEKS)
    # The last five years, to see how much the history window matters.
    recent = changes[changes.index >= changes.index.max() - pd.DateOffset(years=5)]

    print(f"Heavy steer indicator: latest price {price_now:.1f} c/kg live weight "
          f"(week of {last_week.date()})")
    print(f"Animal: {LIVE_WEIGHT_KG:.0f} kg live, worth A${price_now / 100 * LIVE_WEIGHT_KG:,.0f} today")
    print(f"Historical {HORIZON_WEEKS}-week changes used: {len(changes)} "
          f"(since {HISTORY_START})")
    print(f"Typical change: 10th pct {changes.quantile(0.10):+.1%}, "
          f"median {changes.median():+.1%}, 90th pct {changes.quantile(0.90):+.1%}")

    margins = {}
    for key, s in SCENARIOS.items():
        margin = simulate_margin(price_now, changes, s["live_gain"], s["feed_cost"])
        margins[key] = margin
        print(f"\nScenario: {s['label']} (gain {s['live_gain']} kg/day live weight, "
              f"feed A${s['feed_cost']}/day)")
        print(f"  Break-even price change: "
              f"{break_even_change(price_now, s['live_gain'], s['feed_cost']):+.1%}")
        print(f"  Extra money from waiting {HORIZON_WEEKS} weeks (AUD per animal):")
        print(f"    10th percentile: {np.quantile(margin, 0.10):8.0f}")
        print(f"    Median:          {np.median(margin):8.0f}")
        print(f"    90th percentile: {np.quantile(margin, 0.90):8.0f}")
        print(f"    Probability that waiting beats selling now: {(margin > 0).mean():.0%}")

        # Same scenario, but sampling only the last five years of changes.
        recent_margin = simulate_margin(price_now, recent, s["live_gain"], s["feed_cost"])
        print(f"  Last five years only ({len(recent)} windows): "
              f"10th pct {np.quantile(recent_margin, 0.10):.0f}, "
              f"median {np.median(recent_margin):.0f}, "
              f"P(waiting wins) {(recent_margin > 0).mean():.0%}")

    print_grid("Sensitivity, pasture + hay (the most uncertain scenario):",
               price_now, changes, gains=[0.25, 0.5, 0.75], costs=[0.0, 1.2, 2.0, 3.0])
    print_grid("Sensitivity, feedlot:",
               price_now, changes, gains=[2.0], costs=[6.0, 7.5, 9.0])

    OUTPUT_DIR.mkdir(exist_ok=True)
    plot_fan_chart(prices, last_week, OUTPUT_DIR / "price_fan_chart.png")
    plot_scenarios(margins, OUTPUT_DIR / "margin_distribution.png")
    print(f"\nCharts saved in {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()