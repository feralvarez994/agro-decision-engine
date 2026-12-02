"""Sell-or-wait simulation: calibration, robustness and README figures.

Because the margin is linear and increasing in the price change, the median
margin equals the margin at the median change, and P(waiting wins) equals
P(change > break-even). The tests use these closed forms instead of Monte
Carlo draws, so they are exact and fast.
"""

import re

import numpy as np
import pandas as pd
import pytest
from scipy.stats import mannwhitneyu

import sell_or_wait as s
import sell_or_wait_compare as c
from conftest import ROOT

H = s.HORIZON_WEEKS


def margin_at(price_now, change, live_gain, feed_cost_per_day, weight_factor=1.0):
    """Extra A$ per animal from waiting, for a given price change."""
    w_now = s.LIVE_WEIGHT_KG * weight_factor
    w_future = w_now + live_gain * s.HORIZON_DAYS * weight_factor
    feed = feed_cost_per_day * s.HORIZON_DAYS
    return price_now / 100 * w_future * (1 + change) - feed - price_now / 100 * w_now


# --------------------------------------------------------------------------
# ALTA 5 - offline: the "no drift" variants are fixed by the assumptions
# --------------------------------------------------------------------------

@pytest.mark.parametrize("key", list(s.SCENARIOS))
def test_alta5_no_drift_median_is_set_by_assumptions(key):
    """ALTA 5 - sell_or_wait_compare.py:67-69 (README "positive in all 12").

    PASSING CONFIRMS THE FINDING: in the no-drift window the median change is
    0 by construction, so the median margin is exactly the value of the weight
    gained minus the feed, whatever the market does. Shown here with two
    opposite synthetic markets that give the same median.
    """
    sc = s.SCENARIOS[key]
    price_now = 487.7
    expected = margin_at(price_now, 0.0, sc["live_gain"], sc["feed_cost"])
    idx = pd.date_range("2010-01-04", periods=800, freq="W-MON")
    # Spreads similar to the real 8-week changes; the tolerance (A$10) covers
    # the Monte Carlo noise of the median of 10,000 draws.
    for market in (np.random.default_rng(1).normal(+0.10, 0.05, 800),
                   np.random.default_rng(2).normal(-0.10, 0.08, 800)):
        changes = c.select_window(pd.Series(market, index=idx), "since 2010, no drift")
        w_now = s.LIVE_WEIGHT_KG
        w_future = w_now + sc["live_gain"] * s.HORIZON_DAYS
        _, margins = c.simulate(price_now, changes, w_now, w_future, sc["feed_cost"] * s.HORIZON_DAYS)
        assert np.median(margins) == pytest.approx(expected, abs=10)


# --------------------------------------------------------------------------
# Tests on the real price series
# --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def prices(heavy_steer_weekly):
    return heavy_steer_weekly


@pytest.fixture(scope="module")
def all_changes(prices):
    """8-week change indexed by START week (NaN where a week is missing)."""
    return prices.shift(-H) / prices - 1


@pytest.mark.db
@pytest.mark.slow
def test_alta4_band_10_90_has_80pct_coverage_walk_forward(prices, all_changes):
    """ALTA 4 - sell_or_wait.py:103-110, 261-271. Walk-forward from 2015: at
    each date d, quantiles come only from windows already finished at d."""
    hits = total = 0
    known = all_changes[all_changes.index >= s.HISTORY_START].dropna()
    for d in prices.loc["2015":].dropna().index:
        real = all_changes.get(d)
        if pd.isna(real):
            continue
        past = known[known.index + pd.Timedelta(weeks=H) <= d]
        if len(past) < 100:
            continue
        lo, hi = past.quantile([0.10, 0.90])
        hits += lo <= real <= hi
        total += 1
    coverage = hits / total
    assert abs(coverage - 0.80) < 0.05, f"10-90% band covered {coverage:.0%} of {total} outcomes"


@pytest.mark.db
@pytest.mark.slow
@pytest.mark.parametrize("key", list(s.SCENARIOS))
def test_alta4_decision_rule_beats_naive_policies(prices, all_changes, key):
    """ALTA 4 - nobody checked that "wait if P(win) > 0.5" earns more than
    "always sell" (0) and "always wait" on past decisions."""
    sc = s.SCENARIOS[key]
    known = all_changes[all_changes.index >= s.HISTORY_START].dropna()
    rule, always_wait = [], []
    for d in prices.loc["2015":].dropna().index:
        real = all_changes.get(d)
        if pd.isna(real):
            continue
        past = known[known.index + pd.Timedelta(weeks=H) <= d]
        if len(past) < 100:
            continue
        p_now = prices.loc[d]
        be = s.break_even_change(p_now, sc["live_gain"], sc["feed_cost"])
        realized = margin_at(p_now, real, sc["live_gain"], sc["feed_cost"])
        always_wait.append(realized)
        rule.append(realized if (past > be).mean() > 0.5 else 0.0)
    rule_mean, wait_mean = np.mean(rule), np.mean(always_wait)
    assert rule_mean > 0 and rule_mean >= wait_mean, (
        f"{key}: rule A${rule_mean:.0f}/head, always wait A${wait_mean:.0f}, always sell A$0")


def readme_figures():
    """Read the simulation figures quoted in README key finding 2."""
    text = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
    match = re.search(
        r"median gain of A\$(\d+) per animal in a feedlot scenario and A\$(\d+) in a "
        r"pasture scenario, but the 10th percentile was a loss of A\$(\d+) and A\$(\d+)", text)
    assert match, "README key finding 2 no longer has the expected sentence"
    feed_med, past_med, feed_p10, past_p10 = map(int, match.groups())
    full = re.search(
        r"the feedlot median falls to A\$(-?\d+) \(waiting wins (\d+)%\) and the "
        r"pasture median to about A\$0 \(A\$(-?\d+), waiting wins (\d+)%\)", text)
    assert full, "README key finding 2 no longer has the expected full-cost sentence"
    feed_full, feed_win, past_full, past_win = map(int, full.groups())
    return {"feedlot": {"median": feed_med, "p10": -feed_p10,
                        "full_median": feed_full, "full_win": feed_win},
            "pasture": {"median": past_med, "p10": -past_p10,
                        "full_median": past_full, "full_win": past_win}}


@pytest.mark.db
@pytest.mark.parametrize("key", ["feedlot", "pasture"])
def test_media1_readme_figures_are_reproduced(prices, key):
    """MEDIA 1 - the figures in README key finding 2 must match the code (heavy steer)."""
    expected = readme_figures()[key]
    sc = s.SCENARIOS[key]
    last = prices.dropna().index.max()
    changes = s.historical_changes(prices, H)
    margins = s.simulate_margin(prices.loc[last], changes, sc["live_gain"], sc["feed_cost"])
    full = s.simulate_full_cost_margin(prices.loc[last], changes, sc)
    got = {"median": np.median(margins), "p10": np.percentile(margins, 10),
           "full_median": np.median(full), "full_win": 100 * (full > 0).mean()}
    for stat, value in expected.items():
        assert round(got[stat]) == pytest.approx(value, abs=2), (
            f"{key} {stat}: README {value}, code {got[stat]:.0f}")


def twelve_variants(con):
    """Yield (label, price_now, changes, scenario, weight_factor) as in sell_or_wait_compare."""
    series = {"EYCI": (s.load_weekly_prices(con), s.DRESSING_PERCENTAGE),
              "heavy": (s.load_heavy_steer_weekly(con), 1.0)}
    for name, (p, factor) in series.items():
        changes = c.horizon_changes(p)
        for key, sc in s.SCENARIOS.items():
            for window in c.WINDOWS:
                yield f"{name}/{key}/{window}", p.dropna().iloc[-1], changes, window, sc, factor


@pytest.mark.db
@pytest.mark.slow
def test_media2_median_positive_survives_block_bootstrap(con):
    """MEDIA 2 - sell_or_wait.py:109, 155: overlapping 8-week windows resampled
    i.i.d.; no uncertainty is reported. Block bootstrap by
    calendar year (1000 replicates): the 5th percentile of the median margin
    must stay above 0 in every variant for README "positive in all 12"."""
    rng = np.random.default_rng(0)
    failures = []
    for label, p_now, changes, window, sc, factor in twelve_variants(con):
        by_year = {y: g for y, g in changes.groupby(changes.index.year)}
        years = np.array(list(by_year))
        medians = []
        for _ in range(1000):
            sample = pd.concat([by_year[y] for y in rng.choice(years, len(years))]).sort_index()
            medians.append(margin_at(p_now, c.select_window(sample, window).median(),
                                     sc["live_gain"], sc["feed_cost"], factor))
        lo = np.percentile(medians, 5)
        if lo <= 0:
            failures.append(f"{label}: 90% CI lower bound A${lo:.0f}")
    assert not failures, "; ".join(failures)


@pytest.mark.db
def test_media2_results_do_not_depend_on_the_seed(prices, monkeypatch):
    """MEDIA 2 - RNG_SEED = 42 (sell_or_wait.py:46). With 10,000 draws the
    Monte Carlo s.d. of P(win) is ~0.5 points, so across 50 seeds the range
    should stay under 3 points. Larger means the reported figure is seed noise."""
    last = prices.dropna().index.max()
    changes = s.historical_changes(prices, H)
    sc = s.SCENARIOS["pasture"]
    p_win = []
    for seed in range(50):
        monkeypatch.setattr(s, "RNG_SEED", seed)
        p_win.append((s.simulate_margin(prices.loc[last], changes, sc["live_gain"], sc["feed_cost"]) > 0).mean())
    assert max(p_win) - min(p_win) < 0.03, f"P(win) from {min(p_win):.1%} to {max(p_win):.1%}"


@pytest.mark.db
def test_media3_season_of_decision_has_same_distribution(prices):
    """MEDIA 3 - sell_or_wait.py:109-110: changes from any week of the year are
    used for a decision taken in late November (ISO weeks 45-50)."""
    ch = s.historical_changes(prices, H)
    season = ch[ch.index.isocalendar().week.isin(range(45, 51))]
    p = mannwhitneyu(season, ch).pvalue
    assert p > 0.05, f"season median {season.median():+.1%} vs all {ch.median():+.1%} (p={p:.3f})"


@pytest.mark.db
def test_media3_price_level_does_not_change_distribution(prices):
    """MEDIA 3 - the price is at a record high; changes that start when the
    price is far above its 52-week average must look like the rest."""
    ch = s.historical_changes(prices, H)
    level = (prices / prices.rolling(52, min_periods=40).mean() - 1).reindex(ch.index)
    high = ch[level > level.quantile(0.90)]
    p = mannwhitneyu(high, ch).pvalue
    assert p > 0.05, f"high-price median {high.median():+.1%} vs all {ch.median():+.1%} (p={p:.3f})"


FULL_COST_ASSUMPTIONS = {"feedlot": (1.6, 2.4), "pasture": (0.25, 0.75)}


@pytest.mark.db
@pytest.mark.parametrize("key", list(s.SCENARIOS))
def test_media4_program_computes_full_costs(prices, key):
    """MEDIA 4 - the full-cost case is computed by sell_or_wait.py.

    Why this test changed: it used to compute the full costs itself and
    assert that the median stayed above 0. The audit showed that is false for
    pasture (the median is about A$0), so the old test could only pass by
    bending the code. The full costs now live in
    sell_or_wait.simulate_full_cost_margin, and this test checks that the
    program computes them as documented (uncertain gain, 7% a year interest,
    1% mortality, same price draws as the feed-only case). Whatever the
    median turns out to be, the program reports it, and test_media1 checks
    that the README quotes it."""
    sc = s.SCENARIOS[key]
    assert sc["gain_range"] == FULL_COST_ASSUMPTIONS[key]
    assert (s.INTEREST_RATE, s.MORTALITY) == (0.07, 0.01)

    p_now = prices.loc[prices.dropna().index.max()]
    changes = s.historical_changes(prices, H)
    rng = np.random.default_rng(s.RNG_SEED)
    drawn = rng.choice(changes.to_numpy(), s.N_SIMULATIONS)
    gain = rng.uniform(*FULL_COST_ASSUMPTIONS[key], s.N_SIMULATIONS)
    sell_now = p_now / 100 * s.LIVE_WEIGHT_KG
    expected = margin_at(p_now, drawn, gain, sc["feed_cost"])
    expected -= sell_now * 0.07 * s.HORIZON_DAYS / 365   # interest
    expected -= 0.01 * sell_now                           # mortality

    got = s.simulate_full_cost_margin(p_now, changes, sc)
    np.testing.assert_allclose(got, expected)
    # Same price draws as the feed-only case: with full costs, waiting never
    # pays more than with feed only plus the best possible gain.
    feed_only_best = s.simulate_margin(p_now, changes, sc["gain_range"][1], sc["feed_cost"])
    assert (got <= feed_only_best + 1e-9).all()


@pytest.mark.db
def test_media4_output_labels_both_cost_cases(prices, monkeypatch, capsys, tmp_path):
    """MEDIA 4 - the printed report shows both cases, labelled, per scenario."""
    monkeypatch.setattr(s, "OUTPUT_DIR", tmp_path)  # charts go to a temp folder
    s.main()
    out = capsys.readouterr().out
    assert "Neither case includes freight or commissions" in out
    for sc in s.SCENARIOS.values():
        block = out.split(f"Scenario: {sc['label']}")[1].split("Scenario:")[0]
        assert "FEED ONLY (gain" in block and "FULL COSTS (gain" in block


@pytest.mark.db
def test_media9_year_end_windows_are_not_lost(prices):
    """MEDIA 9 - sell_or_wait.py:98, 110: incomplete weeks are dropped, so
    windows that start or end at year end vanish."""
    ch = s.historical_changes(prices, H)
    per_week = (ch.groupby(ch.index.isocalendar().week.astype(int)).size()
                .reindex(range(1, 53), fill_value=0))
    assert per_week.min() >= 0.8 * per_week.median(), (
        f"fewest windows: {per_week.sort_values().head(5).to_dict()} (median {per_week.median():.0f})")


def test_baja7_compare_reuses_the_main_loader():
    """BAJA 7 - sell_or_wait_compare.py:27, 31-47 copy the constant and loader."""
    assert c.load_heavy_steer_weekly is s.load_heavy_steer_weekly
    assert c.LIVE_WEIGHT_KG == s.LIVE_WEIGHT_KG
