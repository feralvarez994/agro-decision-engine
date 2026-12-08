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
4. Compare revenue from selling now against waiting, in two cost cases:
   - feed only: a fixed daily gain, and only the feed is costed;
   - full costs: the gain is drawn from its uncertain range, and interest
     and mortality are subtracted too (INTEREST_RATE, MORTALITY).
   Neither case includes freight or commissions.
5. Report how uncertain the median is: a block bootstrap by calendar year
   gives an interval for it, and the output says when it crosses 0.
6. Report how many historical windows started near the decision's week of
   the year, and mark LOW CONFIDENCE when the year-end break left few.
7. Show a season stress test: the same margins from only the windows that
   started near the decision's week of the year, with the interval of the
   seasonal difference, labelled as not established when it crosses 0.
8. State a decision rule per scenario, with full costs: the price change
   waiting needs to break even, the A$ value of each point of change, and
   the cost of each kg gained against what a kg is worth today.

Two waiting scenarios are compared:
- Feedlot: the animal is fed a feedlot ration (cost and gain from published
  grain-fed trading budgets, Beef Central).
- Pasture + hay: the animal grazes and is supplemented with hay. The gain
  range comes from northern Australian grazing studies (wet-season gains of
  about 0.25-0.75 kg/day, very uncertain) and the hay cost from the Dairy
  Australia / AFIA hay report. These sources do not cover southern regions.

The live weight of the animal is an ASSUMPTION in both scenarios.
"""

import sys
from pathlib import Path

import duckdb
import matplotlib

matplotlib.use("Agg")  # draw to files only, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# The horizon and the heavy steer weekly prices are shared with the live
# forecast band (src/forecast/live_model.py), so both use the same series.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "forecast"))
from live_model import HISTORY_START, HORIZON_WEEKS, load_heavy_steer_weekly  # noqa: E402, F401

DB_PATH = Path("data/agro.duckdb")
OUTPUT_DIR = Path("docs")

HORIZON_DAYS = HORIZON_WEEKS * 7
N_SIMULATIONS = 10_000
RNG_SEED = 42                  # fixed seed makes the results reproducible

LIVE_WEIGHT_KG = 480.0         # ASSUMPTION: live weight per animal today
# Only used by sell_or_wait_compare.py, to value the same animal with the EYCI
# (a carcass-weight price). The main simulation does not need it.
DRESSING_PERCENTAGE = 0.52

# Base case of each scenario: live-weight gain (kg/day) and feed cost (A$/day).
# gain_range is the uncertain range of the gain, used by the full-cost case:
# pasture from the northern grazing studies above; the feedlot range is an
# ASSUMPTION (+/-20% around the budget gain).
SCENARIOS = {
    "feedlot": {"label": "Feedlot ration", "live_gain": 2.0, "feed_cost": 7.5,
                "gain_range": (1.6, 2.4)},
    "pasture": {"label": "Pasture + hay", "live_gain": 0.5, "feed_cost": 2.0,
                "gain_range": (0.25, 0.75)},
}

# Full-cost case. Both are ASSUMPTIONS, not from a published source.
INTEREST_RATE = 0.07   # a year, on the money not received by selling today
MORTALITY = 0.01       # share of animals lost while waiting, valued at today's price
# Still left out of both cases: freight and commissions.

# Uncertainty of the median margin. The 8-week windows overlap and neighbouring
# weeks move together, so the changes are resampled in blocks of one calendar
# year (all the windows that start in a year), not one by one.
BOOTSTRAP_REPS = 1000
BOOTSTRAP_SEED = 0
INTERVAL = 0.90        # central share of the bootstrap medians that is reported

# Risk. A loss larger than this share of the animal's value today is counted
# as a "large loss". ASSUMPTION, a placeholder: each producer should set the
# loss they can tolerate.
LOSS_TOLERANCE_SHARE = 0.05

# Season coverage. The year-end break removes the windows that start in it or
# end in it (start weeks 44-45 and 52-1), so decisions near those weeks have
# less history from their own season. The simulation still samples all the
# windows; this only reports how well the decision's season is represented.
SEASON_WEEKS = 2       # the decision's week of the year +/- this many weeks
# LOW CONFIDENCE when the count is below this share of the typical count (the
# median over the 52 weeks of the year). The neighbourhood has 5 weeks, so 0.8
# means: more than one whole week of the neighbourhood is missing.
LOW_CONFIDENCE_SHARE = 0.8

# The published analysis (README, docs/index.html, charts) is fixed at this
# price week, so its figures do not move when a new week of prices arrives.
# Pass as_of="latest" to use every week in the database. The forecast log
# (make_forecasts.py) always uses the latest week and ignores this.
PUBLISHED_AS_OF = pd.Timestamp("2026-11-23")   # Monday of the week of 23 November 2026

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
    drawn = rng.choice(np.asarray(changes), size=N_SIMULATIONS, replace=True)

    weight_now, weight_future, feed_cost = waiting_economics(live_gain, feed_cost_per_day)
    # Revenue: price is in cents/kg, so divide by 100 to get dollars.
    sell_now = price_now / 100 * weight_now
    wait = price_now * (1 + drawn) / 100 * weight_future
    return wait - feed_cost - sell_now


def holding_costs(price_now):
    """Return (interest, mortality) in AUD per animal for the waiting period.

    Interest: the money from selling today could earn INTEREST_RATE a year.
    Mortality: MORTALITY of the animals die, each worth today's value.
    """
    sell_now = price_now / 100 * LIVE_WEIGHT_KG
    return sell_now * INTEREST_RATE * HORIZON_DAYS / 365, sell_now * MORTALITY


def full_cost_break_even(price_now, scenario):
    """Return the price change at which waiting breaks even with full costs.

    Uses the middle of the scenario's gain range: the margin is linear in
    the gain, so this is where the AVERAGE full-cost margin is zero. A price
    change below it means waiting is expected to lose money.
    """
    gain = sum(scenario["gain_range"]) / 2
    weight_now, weight_future, feed_cost = waiting_economics(gain, scenario["feed_cost"])
    interest, mortality = holding_costs(price_now)
    sell_now = price_now / 100 * weight_now
    return (sell_now + feed_cost + interest + mortality) / (price_now / 100 * weight_future) - 1


def decision_rule(price_now, scenario):
    """Return the figures of the decision rule of one scenario, full costs.

    Returns a dict with:
        break_even: wait only if the price is expected to change by more.
        per_point: A$ per animal of each percentage point of price change.
        gain_cost_feed: feed cost of each kg gained (A$/kg).
        gain_cost_full: same, adding interest and mortality.
        kg_value: what one kg of live weight is worth at today's price.
    """
    gain = sum(scenario["gain_range"]) / 2
    _, weight_future, feed_cost = waiting_economics(gain, scenario["feed_cost"])
    interest, mortality = holding_costs(price_now)
    kg_gained = gain * HORIZON_DAYS
    return {
        "break_even": full_cost_break_even(price_now, scenario),
        "per_point": price_now / 100 * weight_future * 0.01,
        "gain_cost_feed": feed_cost / kg_gained,
        "gain_cost_full": (feed_cost + interest + mortality) / kg_gained,
        "kg_value": price_now / 100,
    }


def print_decision_rule(price_now, scenario):
    """Print the full-cost decision rule of one scenario in the producer's terms."""
    rule = decision_rule(price_now, scenario)
    be = rule["break_even"]
    expectation = (f"to rise by more than {be:.1%}" if be >= 0
                   else f"not to fall by more than {-be:.1%}")
    print(f"  DECISION RULE (full costs): wait only if you expect the heavy steer price "
          f"{expectation} in {HORIZON_WEEKS} weeks (break-even {be:+.1%}); otherwise sell now.")
    print(f"    Each percentage point of price change is worth A${rule['per_point']:.0f} per animal.")
    print(f"    Cost of each kg gained: A${rule['gain_cost_feed']:.2f} feed only, "
          f"A${rule['gain_cost_full']:.2f} with interest and mortality; "
          f"a kg is worth A${rule['kg_value']:.2f} at today's price.")


def simulate_full_cost_margin(price_now, changes, scenario):
    """Simulate the extra money per animal from waiting, with fuller costs.

    Same as simulate_margin, with three differences:
    - the daily gain is not fixed: each simulation draws it uniformly from
      the scenario's gain_range;
    - the interest on today's value is subtracted;
    - the expected loss from mortality is subtracted.
    Freight and commissions are still left out.

    The price changes are drawn with the same seed as simulate_margin, so
    the two cases differ only by the costs, not by the price draws.
    """
    rng = np.random.default_rng(RNG_SEED)
    drawn = rng.choice(np.asarray(changes), size=N_SIMULATIONS, replace=True)
    gain = rng.uniform(*scenario["gain_range"], size=N_SIMULATIONS)

    weight_now, weight_future, feed_cost = waiting_economics(gain, scenario["feed_cost"])
    sell_now = price_now / 100 * weight_now
    wait = price_now * (1 + drawn) / 100 * weight_future
    interest, mortality = holding_costs(price_now)
    return wait - feed_cost - interest - mortality - sell_now


def median_interval(changes, margin_of, reps=BOOTSTRAP_REPS, seed=BOOTSTRAP_SEED):
    """Return the INTERVAL bootstrap interval (low, high) of the median margin.

    Block bootstrap by calendar year: each replicate draws as many years as
    the history has, with replacement, joins all the changes that start in
    those years, and computes the median margin from that history.

    Args:
        changes: Historical price changes indexed by start week.
        margin_of: Function from an array of changes to an array of margins,
            for example lambda c: simulate_margin(price_now, c, gain, cost).
        reps: Number of bootstrap replicates.
        seed: Seed of the year draws, so the interval is reproducible.
    """
    years = changes.index.year
    values = changes.to_numpy()
    blocks = [values[years == year] for year in np.unique(years)]
    rng = np.random.default_rng(seed)
    medians = []
    for _ in range(reps):
        picked = rng.integers(len(blocks), size=len(blocks))
        sample = np.concatenate([blocks[i] for i in picked])
        medians.append(np.median(margin_of(sample)))
    tail = (1 - INTERVAL) / 2 * 100
    low, high = np.percentile(medians, [tail, 100 - tail])
    return float(low), float(high)


def interval_verdict(low, high):
    """Say whether a median interval is above 0, below 0, or crosses 0."""
    if low > 0:
        return "above 0"
    if high < 0:
        return "below 0"
    return "CROSSES 0: the sign of the median is not established"


def risk_summary(margin, loss_limit):
    """Return the risk figures of one margin distribution (A$ per animal).

    worst_10_mean is the average of the worst 10% of outcomes (expected
    shortfall): how much is lost, on average, when waiting goes badly.
    p_large_loss is the probability of losing more than loss_limit.
    """
    p10 = np.quantile(margin, 0.10)
    return {
        "p10": p10,
        "worst_10_mean": margin[margin <= p10].mean(),
        "median": np.median(margin),
        "mean": margin.mean(),
        "p90": np.quantile(margin, 0.90),
        "p_win": (margin > 0).mean(),
        "p_large_loss": (margin < -loss_limit).mean(),
    }


def print_margin(title, margin, interval, loss_limit):
    """Print the risk figures of one margin distribution and the uncertainty
    of its median (which is not the range of outcomes)."""
    low, high = interval
    r = risk_summary(margin, loss_limit)
    print(f"  {title}")
    print(f"    Average of the worst 10%: {r['worst_10_mean']:8.0f}")
    print(f"    10th percentile:          {r['p10']:8.0f}")
    print(f"    Median:                   {r['median']:8.0f}   uncertainty of the median "
          f"({INTERVAL:.0%}, not the range of outcomes): {low:.0f} to {high:.0f}, "
          f"{interval_verdict(low, high)}")
    print(f"    Mean:                     {r['mean']:8.0f}")
    print(f"    90th percentile:          {r['p90']:8.0f}")
    print(f"    Probability that waiting beats selling now: {r['p_win']:.0%}")
    print(f"    Probability of losing more than A${loss_limit:.0f}: {r['p_large_loss']:.0%}")


def week_of_year(dates):
    """Return the ISO week of each date, with week 53 counted as week 52."""
    return np.minimum(pd.DatetimeIndex(dates).isocalendar().week.to_numpy().astype(int), 52)


def in_season(dates, week):
    """Return True for each date whose week of the year is within
    SEASON_WEEKS of `week` (the year wraps: week 1 is next to week 52)."""
    distance = np.abs(week_of_year(dates) - week)
    return np.minimum(distance, 52 - distance) <= SEASON_WEEKS


def season_counts(changes):
    """Return, for each decision week 1-52, how many historical windows
    started within SEASON_WEEKS weeks of it."""
    return pd.Series({week: int(in_season(changes.index, week).sum()) for week in range(1, 53)})


def season_coverage(changes, decision_date):
    """Return (count, typical count, low confidence?) for a decision date.

    count: windows that started within SEASON_WEEKS weeks of the decision's
    week of the year. typical: the median of that count over the 52 weeks.
    Low confidence when count < LOW_CONFIDENCE_SHARE * typical.
    """
    counts = season_counts(changes)
    count = int(counts[week_of_year([decision_date])[0]])
    typical = float(counts.median())
    return count, typical, count < LOW_CONFIDENCE_SHARE * typical


def season_changes(changes, decision_date):
    """Return the historical changes that started within SEASON_WEEKS weeks
    of the decision's week of the year: the sample of the season stress test."""
    return changes[in_season(changes.index, week_of_year([decision_date])[0])]


def season_difference(changes, decision_date, reps=BOOTSTRAP_REPS, seed=BOOTSTRAP_SEED):
    """Return (difference, low, high): the median change of the season sample
    minus the median change of all windows, and its INTERVAL interval.

    Block bootstrap by calendar year, as median_interval: each replicate
    draws years with replacement and recomputes both medians from them.
    """
    week = week_of_year([decision_date])[0]
    values = changes.to_numpy()
    seasonal = in_season(changes.index, week)
    years = changes.index.year
    blocks = [(values[years == y], seasonal[years == y]) for y in np.unique(years)]
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(reps):
        picked = rng.integers(len(blocks), size=len(blocks))
        sample = np.concatenate([blocks[i][0] for i in picked])
        mask = np.concatenate([blocks[i][1] for i in picked])
        if mask.any():
            differences.append(np.median(sample[mask]) - np.median(sample))
    tail = (1 - INTERVAL) / 2 * 100
    low, high = np.percentile(differences, [tail, 100 - tail])
    point = np.median(values[seasonal]) - np.median(values)
    return float(point), float(low), float(high)


def robustness_verdict(pooled_median, pooled_interval, season_median, season_interval):
    """Compare the pooled result with the season stress test, in words."""
    pooled = interval_verdict(*pooled_interval)
    season = interval_verdict(*season_interval)
    if pooled == season == "above 0":
        return "robust: the median is above 0 in both"
    if pooled_median > 0 and season_median > 0:
        return "the median stays positive, but its sign is not established in the stress test"
    if pooled_median > 0 >= season_median:
        return "the median turns negative in the stress test"
    return "the median is not positive in the pooled history or in the stress test"


def print_season_stress_header(changes, decision_date):
    """Print the season stress test of the price changes, and say that the
    seasonal difference is not established when its interval crosses 0.
    Returns "established" or "NOT established"."""
    week = week_of_year([decision_date])[0]
    sample = season_changes(changes, decision_date)
    point, low, high = season_difference(changes, decision_date)
    established = "established" if low > 0 or high < 0 else "NOT established"
    print(f"SEASON STRESS TEST: changes that started within +/-{SEASON_WEEKS} weeks of week {week} "
          f"have median {sample.median():+.1%} (n={len(sample)}, "
          f"{sample.index.year.nunique()} years) against {changes.median():+.1%} for all weeks; "
          f"{INTERVAL:.0%} interval of the difference {100 * low:+.1f} to {100 * high:+.1f} pp: "
          f"the seasonal pattern is {established}. The pooled result is the headline; the "
          f"stress test shows what changes if the pattern is real.")
    return established


def print_season_coverage(changes, decision_date):
    """Print the season coverage of a decision and the LOW CONFIDENCE mark."""
    count, typical, low = season_coverage(changes, decision_date)
    week = week_of_year([decision_date])[0]
    print(f"Season coverage: {count} historical windows started within +/-{SEASON_WEEKS} weeks "
          f"of week {week} (typical {typical:.0f}): "
          + ("LOW CONFIDENCE, the year-end break removed windows from this season, "
             "so it is under-represented in the history" if low else "normal"))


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
    """Draw the full-cost margin distribution of every scenario on one chart.

    Args:
        margins: A dict mapping a scenario key to its array of full-cost margins.
        path: Where to save the image.
    """
    everything = np.concatenate(list(margins.values()))
    bins = np.linspace(everything.min(), everything.max(), 70)

    fig, ax = plt.subplots(figsize=(9, 5))
    for key, margin in margins.items():
        s = SCENARIOS[key]
        low, high = s["gain_range"]
        # "\$" keeps matplotlib from reading a pair of "$" as a math formula.
        label = (f"{s['label']}: {low}-{high} kg/day, A\\${s['feed_cost']}/day "
                 f"(median A\\${np.median(margin):.0f})")
        ax.hist(margin, bins=bins, alpha=0.55, label=label)
    ax.axvline(0, linewidth=2, linestyle="--", color="black", label="Break-even")
    ax.set_title(f"Waiting {HORIZON_WEEKS} weeks vs selling now, by scenario, full costs "
                 f"({LIVE_WEIGHT_KG:.0f} kg live, heavy steer price)")
    ax.set_xlabel("AUD per animal gained (+) or lost (-) by waiting")
    ax.set_ylabel("Number of simulations")
    ax.legend()
    fig.text(0.01, 0.01, SOURCE_NOTE, fontsize=6)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def prices_as_of(prices, as_of=PUBLISHED_AS_OF):
    """Return the weekly prices known in the week `as_of` (a date, or
    "latest" for every week). Weeks are indexed by their Monday, so the
    week of `as_of` itself is kept."""
    if isinstance(as_of, str) and as_of == "latest":
        return prices
    return prices[prices.index <= pd.Timestamp(as_of)]


def decision_week(prices):
    """Return the week of the decision: the newest complete week of a weekly
    series (load_heavy_steer_weekly keeps only weeks with 7 days of price).
    Cut the series with prices_as_of first to get the published week. The
    script, the comparison, the dashboard export and the tests all use this."""
    return prices.dropna().index.max()


def decision_inputs(con, as_of=PUBLISHED_AS_OF):
    """Return what every result of the simulation starts from, as a dict:
    prices (weekly heavy steer up to the week `as_of`), last_week (newest
    complete week), price_now, changes (historical HORIZON_WEEKS changes since
    HISTORY_START that end by then) and loss_limit (A$ per animal that counts
    as a large loss). By default the published week; "latest" for all data."""
    prices = prices_as_of(load_heavy_steer_weekly(con), as_of)
    last_week = decision_week(prices)
    price_now = prices.loc[last_week]
    return {
        "prices": prices, "last_week": last_week, "price_now": price_now,
        "changes": historical_changes(prices, HORIZON_WEEKS),
        "loss_limit": LOSS_TOLERANCE_SHARE * price_now / 100 * LIVE_WEIGHT_KG,
    }


def cost_cases(price_now, scenario):
    """Return the two cost cases of a scenario as functions from an array of
    price changes to an array of margins: {"full_costs": ..., "feed_only": ...}.
    median_interval takes them as its margin_of."""
    def full_costs(c):
        return simulate_full_cost_margin(price_now, c, scenario)

    def feed_only(c):
        return simulate_margin(price_now, c, scenario["live_gain"], scenario["feed_cost"])

    return {"full_costs": full_costs, "feed_only": feed_only}


def main():
    """Run both scenarios, print the results and save the two charts."""
    con = duckdb.connect(str(DB_PATH), read_only=True)
    inputs = decision_inputs(con)
    prices, last_week, price_now = inputs["prices"], inputs["last_week"], inputs["price_now"]
    changes, loss_limit = inputs["changes"], inputs["loss_limit"]
    # The last five years, to see how much the history window matters.
    recent = changes[changes.index >= changes.index.max() - pd.DateOffset(years=5)]

    print(f"Heavy steer indicator: latest price {price_now:.1f} c/kg live weight "
          f"(week of {last_week.date()})")
    print(f"Animal: {LIVE_WEIGHT_KG:.0f} kg live, worth A${price_now / 100 * LIVE_WEIGHT_KG:,.0f} today")
    print(f"Historical {HORIZON_WEEKS}-week changes used: {len(changes)} "
          f"(since {HISTORY_START})")
    print(f"Typical change: 10th pct {changes.quantile(0.10):+.1%}, "
          f"median {changes.median():+.1%}, 90th pct {changes.quantile(0.90):+.1%}")
    print_season_coverage(changes, last_week)
    season_status = print_season_stress_header(changes, last_week)
    season = season_changes(changes, last_week)

    interest, mortality = holding_costs(price_now)
    print(f"\nTwo cost cases per scenario (AUD per animal, waiting {HORIZON_WEEKS} weeks):")
    print(f"  FULL COSTS: gain drawn from its uncertain range, plus interest at "
          f"{INTEREST_RATE:.0%} a year (A${interest:.0f}) and {MORTALITY:.0%} mortality "
          f"(A${mortality:.0f}). This is the main case.")
    print("  FEED ONLY:  fixed daily gain; only the feed is costed.")
    print("  Neither case includes freight or commissions.")
    print(f"  Uncertainty of the median: {INTERVAL:.0%} interval, block bootstrap by calendar "
          f"year ({BOOTSTRAP_REPS} replicates). It says how well the median is known, not "
          f"how much one animal can gain or lose: for that, see the percentiles.")
    print(f"  Large loss: more than A${loss_limit:.0f}, {LOSS_TOLERANCE_SHARE:.0%} of the animal's "
          f"value (an assumption: set your own).")

    margins = {}
    for key, s in SCENARIOS.items():
        cases = cost_cases(price_now, s)
        feed_only, full_costs = cases["feed_only"], cases["full_costs"]
        margin = feed_only(changes)
        full = full_costs(changes)
        margins[key] = full
        low, high = s["gain_range"]
        print(f"\nScenario: {s['label']} (feed A${s['feed_cost']}/day)")
        print_decision_rule(price_now, s)
        print(f"  Break-even price change (feed only, gain {s['live_gain']} kg/day): "
              f"{break_even_change(price_now, s['live_gain'], s['feed_cost']):+.1%}")
        print_margin(f"FULL COSTS (gain {low}-{high} kg/day):", full,
                     median_interval(changes, full_costs), loss_limit)
        print_margin(f"FEED ONLY (gain {s['live_gain']} kg/day):", margin,
                     median_interval(changes, feed_only), loss_limit)

        # Same scenario, but sampling only the last five years of changes.
        print(f"  Last five years only ({len(recent)} windows):")
        for name, margin_of in (("FULL COSTS", full_costs), ("FEED ONLY", feed_only)):
            recent_margin = margin_of(recent)
            low_ci, high_ci = median_interval(recent, margin_of)
            print(f"    {name:10s} median {np.median(recent_margin):4.0f}, "
                  f"uncertainty of the median {low_ci:.0f} to {high_ci:.0f} "
                  f"({interval_verdict(low_ci, high_ci)}), "
                  f"P(waiting wins) {(recent_margin > 0).mean():.0%}")

        # Season stress test: only the windows of the decision's season.
        print(f"  SEASON STRESS TEST, only the {len(season)} windows of this season "
              f"(pattern {season_status}, see above):")
        for name, margin_of in (("FULL COSTS", full_costs), ("FEED ONLY", feed_only)):
            season_margin = margin_of(season)
            low_ci, high_ci = median_interval(season, margin_of)
            print(f"    {name:10s} median {np.median(season_margin):4.0f}, "
                  f"uncertainty of the median {low_ci:.0f} to {high_ci:.0f} "
                  f"({interval_verdict(low_ci, high_ci)}), "
                  f"P(waiting wins) {(season_margin > 0).mean():.0%}")
        verdict = robustness_verdict(np.median(full), median_interval(changes, full_costs),
                                     np.median(full_costs(season)),
                                     median_interval(season, full_costs))
        print(f"  Robustness, full costs: {verdict}.")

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