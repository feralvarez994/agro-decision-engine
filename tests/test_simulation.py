"""Sell-or-wait simulation: calibration, robustness and README figures.

Because the margin is linear and increasing in the price change, the median
margin equals the margin at the median change, and P(waiting wins) equals
P(change > break-even). The tests use these closed forms instead of Monte
Carlo draws, so they are exact and fast.
"""

import contextlib
import io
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
def report(tmp_path_factory):
    """Everything sell_or_wait.py prints, with its charts saved to a temp folder."""
    original = s.OUTPUT_DIR
    s.OUTPUT_DIR = tmp_path_factory.mktemp("charts")
    try:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            s.main()
    finally:
        s.OUTPUT_DIR = original
    return out.getvalue()


@pytest.fixture(scope="module")
def compare_table(con):
    """The table printed by sell_or_wait_compare.py."""
    return c.comparison_table(c.load_series(con))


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
        r"pasture median to about A\$0 \(A\$(-?\d+), 90% interval A\$(-?\d+) to (-?\d+), "
        r"waiting wins (\d+)%\)", text)
    assert full, "README key finding 2 no longer has the expected full-cost sentence"
    feed_full, feed_win, past_full, past_low, past_high, past_win = map(int, full.groups())
    return {"feedlot": {"median": feed_med, "p10": -feed_p10,
                        "full_median": feed_full, "full_win": feed_win},
            "pasture": {"median": past_med, "p10": -past_p10,
                        "full_median": past_full, "full_win": past_win,
                        "full_interval": (past_low, past_high)}}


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
    if "full_interval" in expected:
        low, high = s.median_interval(
            changes, lambda ch: s.simulate_full_cost_margin(prices.loc[last], ch, sc))
        assert (round(low), round(high)) == expected.pop("full_interval")
    for stat, value in expected.items():
        assert round(got[stat]) == pytest.approx(value, abs=2), (
            f"{key} {stat}: README {value}, code {got[stat]:.0f}")


# Why the MEDIA 2 tests changed: the old test asserted that the 90% interval
# of the median stayed above 0 in all 12 variants, so the README could say
# "positive in all 12". The audit showed it does not: with the last five years
# the pasture interval crosses 0. Making that test green would mean bending
# the simulation. Instead sell_or_wait.py and sell_or_wait_compare.py now
# compute the interval themselves (sell_or_wait.median_interval) and say when
# it crosses 0; these tests check that they do, and that the README quotes it.

def test_media2_block_bootstrap_sees_years_that_move_together():
    """When whole years move together, resampling years must give a much
    wider interval than resampling weeks one by one."""
    rng = np.random.default_rng(1)
    weeks = pd.date_range("2010-01-04", "2025-12-29", freq="W-MON")
    year_level = {y: rng.normal(0, 0.05) for y in range(2010, 2026)}
    changes = pd.Series([year_level[d.year] + rng.normal(0, 0.005) for d in weeks], index=weeks)

    low, high = s.median_interval(changes, np.asarray)
    iid = [np.median(rng.choice(changes.to_numpy(), len(changes))) for _ in range(1000)]
    iid_low, iid_high = np.percentile(iid, [5, 95])
    assert high - low > 3 * (iid_high - iid_low)


@pytest.mark.db
def test_media2_interval_is_reproducible_and_contains_the_median(prices):
    p_now = prices.loc[prices.dropna().index.max()]
    changes = s.historical_changes(prices, H)
    for sc in s.SCENARIOS.values():
        def margin_of(ch, sc=sc):
            return s.simulate_margin(p_now, ch, sc["live_gain"], sc["feed_cost"])
        first = s.median_interval(changes, margin_of)
        assert first == s.median_interval(changes, margin_of)
        assert first[0] <= np.median(margin_of(changes)) <= first[1]


@pytest.mark.parametrize("low, high, verdict", [
    (5, 10, "above 0"), (-10, -5, "below 0"), (-5, 10, "CROSSES 0"), (0, 10, "CROSSES 0")])
def test_media2_interval_verdict(low, high, verdict):
    assert s.interval_verdict(low, high).startswith(verdict)


@pytest.mark.db
def test_media2_report_flags_every_interval_that_crosses_0(report):
    """Every median printed by sell_or_wait.py has an interval, and its
    verdict agrees with the numbers."""
    pattern = r"90% interval (-?\d+) to (-?\d+),? \(?(above 0|below 0|CROSSES 0)"
    found = re.findall(pattern, report)
    # two scenarios x two cost cases x (all history, last five years)
    assert len(found) == 8, report
    for low, high, verdict in found:
        assert s.interval_verdict(int(low), int(high)).startswith(verdict)


@pytest.mark.db
def test_media2_compare_reports_interval_for_every_variant(compare_table):
    t = compare_table
    assert len(t) == 12
    assert (t["median_low"] <= t["median_high"]).all()
    assert (t["crosses_0"] == ((t["median_low"] <= 0) & (t["median_high"] >= 0))).all()


@pytest.mark.db
def test_media2_readme_quotes_the_compare_table(compare_table):
    """README key finding 2 must match sell_or_wait_compare.py: the range of
    the 12 medians, and exactly the variants whose interval crosses 0."""
    text = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
    t = compare_table
    medians = re.search(r"positive in all 12 variants \(A\$(\d+)-(\d+)\)", text)
    assert medians, "README no longer has the 12-variant sentence"
    assert (t["median"] > 0).all()
    assert (t["median"].min(), t["median"].max()) == tuple(map(int, medians.groups()))

    caveat = re.search(r"with the last five years of history the 90% interval of the pasture "
                       r"median crosses 0 \(A\$(-?\d+) to (-?\d+) with the heavy steer, "
                       r"A\$(-?\d+) to (-?\d+) with the EYCI", text)
    assert caveat, "README no longer has the crossing-0 caveat"
    heavy_low, heavy_high, eyci_low, eyci_high = map(int, caveat.groups())
    crossing = t[t["crosses_0"]].set_index(["price", "history"])
    assert list(crossing["scenario"]) == ["Pasture + hay"] * 2, (
        f"README names only the last-5-years pasture variants, but these cross 0:\n{crossing}")
    assert crossing.loc[("Heavy steer (c/kg lwt)", "last 5 years"), ["median_low", "median_high"]].tolist() \
        == [heavy_low, heavy_high]
    assert crossing.loc[("EYCI (c/kg cwt)", "last 5 years"), ["median_low", "median_high"]].tolist() \
        == [eyci_low, eyci_high]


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
def test_media4_output_labels_both_cost_cases(report):
    """MEDIA 4 - the printed report shows both cases, labelled, per scenario."""
    out = report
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
