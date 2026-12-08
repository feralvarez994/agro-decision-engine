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
    """The heavy steer prices of the published analysis (up to the week of
    sell_or_wait.PUBLISHED_AS_OF), so the README figures do not move when a
    new week of prices arrives."""
    return s.prices_as_of(heavy_steer_weekly)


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

    def find(pattern, what):
        match = re.search(pattern, text)
        assert match, f"README key finding 2 no longer has the {what} sentence"
        # Amounts may be written -A$22 or +A$23: drop "A$" and keep the sign.
        return [float(g.replace("A$", "")) for g in match.groups()]

    f_med, f_low, f_high, f_win, p_med, p_low, p_high, p_win = find(
        r"a median of A\$(-?\d+) per animal in the feedlot \(90% interval of the median "
        r"A\$(-?\d+) to (-?\d+), waiting wins (\d+)%\) and about A\$0 on pasture "
        r"\(A\$(-?\d+), interval ([-+]?A\$\d+) to ([-+]?A\$\d+), waiting wins (\d+)%\)", "full-cost")
    f_p10, p_p10, f_tail, p_tail = find(
        r"The 10th percentile was -A\$(\d+) \(feedlot\) and -A\$(\d+) \(pasture\), and the "
        r"average of the worst 10% -A\$(\d+) and -A\$(\d+)", "full-cost tail")
    f_rule, p_rule = find(r"fall by less than (\d+\.\d)% \(feedlot\) or to rise by more than "
                          r"(\d+\.\d)% \(pasture\)", "decision rule")
    f_season, f_s_low, f_s_high, p_season = find(
        r"gives A\$(-?\d+) in the feedlot \(interval A\$(-?\d+) to (-?\d+)\) and (-?A\$\d+) "
        r"on pasture", "season stress test")
    fo_f, fo_p, fo_f_p10, fo_p_p10 = find(
        r"With feed costs only \(.*?\) the medians are A\$(\d+) and A\$(\d+), and the 10th "
        r"percentile was a loss of A\$(\d+) and A\$(\d+)", "feed-only")
    return {
        "feedlot": {"full_median": f_med, "full_interval": (f_low, f_high), "full_win": f_win,
                    "full_p10": -f_p10, "full_tail": -f_tail, "rule": -f_rule,
                    "season_median": f_season, "season_interval": (f_s_low, f_s_high),
                    "median": fo_f, "p10": -fo_f_p10},
        "pasture": {"full_median": p_med, "full_interval": (p_low, p_high), "full_win": p_win,
                    "full_p10": -p_p10, "full_tail": -p_tail, "rule": p_rule,
                    "season_median": p_season, "median": fo_p, "p10": -fo_p_p10},
    }


@pytest.mark.db
@pytest.mark.parametrize("key", ["feedlot", "pasture"])
def test_media1_readme_figures_are_reproduced(prices, key):
    """MEDIA 1 - the figures in README key finding 2 must match the code
    (heavy steer): full costs first, the decision rule, the season stress
    test, then feed only."""
    expected = readme_figures()[key]
    sc = s.SCENARIOS[key]
    last = s.decision_week(prices)
    p_now = prices.loc[last]
    changes = s.historical_changes(prices, H)
    season = s.season_changes(changes, last)

    def full_costs(ch):
        return s.simulate_full_cost_margin(p_now, ch, sc)

    feed = s.simulate_margin(p_now, changes, sc["live_gain"], sc["feed_cost"])
    full = full_costs(changes)
    risk = s.risk_summary(full, 0)
    got = {
        "full_median": np.median(full), "full_win": 100 * (full > 0).mean(),
        "full_interval": tuple(round(v) for v in s.median_interval(changes, full_costs)),
        "full_p10": risk["p10"], "full_tail": risk["worst_10_mean"],
        "rule": round(100 * s.full_cost_break_even(p_now, sc), 1),
        "season_median": np.median(full_costs(season)),
        "season_interval": tuple(round(v) for v in s.median_interval(season, full_costs)),
        "median": np.median(feed), "p10": np.percentile(feed, 10),
    }
    for stat, value in expected.items():
        if isinstance(value, tuple) or stat == "rule":
            assert got[stat] == value, f"{key} {stat}: README {value}, code {got[stat]}"
        else:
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
    p_now = prices.loc[s.decision_week(prices)]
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
    pattern = (r"uncertainty of the median(?: \(90%, not the range of outcomes\):)? "
               r"(-?\d+) to (-?\d+),? \(?(above 0|below 0|CROSSES 0)")
    found = re.findall(pattern, report)
    # two scenarios x two cost cases x (all history, last five years, season stress test)
    assert len(found) == 12, report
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
    last = s.decision_week(prices)
    changes = s.historical_changes(prices, H)
    sc = s.SCENARIOS["pasture"]
    p_win = []
    for seed in range(50):
        monkeypatch.setattr(s, "RNG_SEED", seed)
        p_win.append((s.simulate_margin(prices.loc[last], changes, sc["live_gain"], sc["feed_cost"]) > 0).mean())
    assert max(p_win) - min(p_win) < 0.03, f"P(win) from {min(p_win):.1%} to {max(p_win):.1%}"


@pytest.mark.db
@pytest.mark.xfail(strict=True, reason=(
    "Known limitation: the simulation pools every week of the year; the "
    "seasonality is shown as a stress test. Evidence: placebo p ~0.03 for "
    "start weeks 46-50, coming only from 2010-2019 (median -3.4%); it does "
    "not repeat since 2020 (median +1.0%, 6 years)"))
def test_media3_season_of_decision_has_same_distribution(prices):
    """MEDIA 3 - sell_or_wait.py:109-110: changes from any week of the year are
    used for a decision taken in the season of the last complete week.

    Method of src/analysis/season_analysis.py: per year, the mean change of
    the windows that start within SEASON_WEEKS of the decision's week; the
    median over years is compared with a placebo that rotates each year's
    week labels (gaps fixed, two-sided p with +1, five seeds). The years are
    the units, not the overlapping windows: the former Mann-Whitney on the
    windows rejected in 58% of placebo seasons (docs/critic_review.md)."""
    import season_analysis as sa
    table = sa.year_week_table(prices)
    week = int(s.week_of_year(pd.DatetimeIndex([s.decision_week(prices)]))[0])
    weeks = [(week - 1 + d) % 52 + 1 for d in range(-s.SEASON_WEEKS, s.SEASON_WEEKS + 1)]
    res = [sa.arc_test(table.to_numpy(), weeks, n_perm=2000, seed=seed) for seed in sa.SEEDS]
    p = max(r["p_two"] for r in res)
    assert p > 0.05, (f"start weeks {weeks[0]}-{weeks[-1]}: median over {res[0]['n_years']} years "
                      f"{res[0]['median']:+.1%}, placebo p {min(r['p_two'] for r in res):.3f}-{p:.3f}")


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

    p_now = prices.loc[s.decision_week(prices)]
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


# Why the MEDIA 9 tests changed: the old test demanded that every start week
# of the year keep at least 80% of the typical number of windows. That is
# false (the year-end break leaves start weeks 44-45 and 52-1 with 0-3
# windows), and making it pass meant changing the data. We chose instead
# (option B) to keep the data and have sell_or_wait.py report the season
# coverage of the decision and mark LOW CONFIDENCE when it is thin. These
# tests check that the program reports the count and the mark, and that the
# mark fires where windows are lost.

def test_media9_season_counts_wrap_around_the_year():
    """Week 1 is next to week 52: windows that started in late December
    count for a decision in early January."""
    starts = pd.DatetimeIndex(["2020-12-21", "2021-12-20", "2022-06-06"])  # weeks 52, 51, 23
    counts = s.season_counts(pd.Series(0.0, index=starts))
    assert counts[1] == 2 and counts[52] == 2 and counts[23] == 1 and counts[10] == 0


@pytest.mark.db
def test_media9_report_shows_count_and_mark(report, prices):
    """The printed report states the count, the typical count and the mark
    for the decision week, and they agree with season_coverage."""
    match = re.search(r"Season coverage: (\d+) historical windows started within \+/-2 weeks "
                      r"of week (\d+) \(typical (\d+)\): (normal|LOW CONFIDENCE)", report)
    assert match, "sell_or_wait.py no longer reports the season coverage"
    count, week, typical, mark = match.groups()
    last = s.decision_week(prices)
    expected = s.season_coverage(s.historical_changes(prices, H), last)
    assert int(week) == s.week_of_year([last])[0]
    assert (int(count), int(typical)) == (expected[0], round(expected[1]))
    assert (mark == "LOW CONFIDENCE") == expected[2]


@pytest.mark.db
def test_media9_low_confidence_fires_where_windows_are_lost(prices, capsys):
    """Every decision week whose own start week lost windows to the
    year-end break (fewer than 80% of the typical count) is marked, and the
    mark follows the documented threshold for all 52 weeks."""
    ch = s.historical_changes(prices, H)
    own = pd.Series(s.week_of_year(ch.index)).value_counts().reindex(range(1, 53), fill_value=0)
    counts = s.season_counts(ch)
    for week in range(1, 53):
        date = pd.Timestamp.fromisocalendar(2025, week, 1)
        count, typical, low = s.season_coverage(ch, date)
        assert count == counts[week]
        assert low == (count < s.LOW_CONFIDENCE_SHARE * typical)
        if own[week] < 0.8 * own.median():
            assert low, f"week {week} lost windows ({own[week]}) but is not marked"
    s.print_season_coverage(ch, pd.Timestamp.fromisocalendar(2025, 45, 1))
    assert "LOW CONFIDENCE" in capsys.readouterr().out


# --------------------------------------------------------------------------
# Decision rule (critic review, option 2)
# --------------------------------------------------------------------------

@pytest.mark.db
@pytest.mark.parametrize("key", list(s.SCENARIOS))
def test_full_cost_break_even_gives_zero_average_margin(prices, key):
    """At the break-even change, the average full-cost margin is zero, and
    each point of price change is worth per_point dollars."""
    sc = s.SCENARIOS[key]
    p_now = prices.loc[s.decision_week(prices)]
    rule = s.decision_rule(p_now, sc)
    at_break_even = pd.Series([rule["break_even"]] * 10)
    margins = s.simulate_full_cost_margin(p_now, at_break_even, sc)
    assert margins.mean() == pytest.approx(0, abs=2)
    one_point_up = s.simulate_full_cost_margin(p_now, at_break_even + 0.01, sc)
    assert (one_point_up - margins).mean() == pytest.approx(rule["per_point"], abs=1)
    # Cost of gain: below the value of a kg means the weight gain pays for itself.
    gain = np.mean(sc["gain_range"])
    assert rule["gain_cost_feed"] == pytest.approx(sc["feed_cost"] / gain)


@pytest.mark.db
def test_report_prints_the_decision_rule_of_each_scenario(report, prices):
    p_now = prices.loc[s.decision_week(prices)]
    for sc in s.SCENARIOS.values():
        block = report.split(f"Scenario: {sc['label']}")[1].split("Scenario:")[0]
        match = re.search(r"DECISION RULE \(full costs\): wait only if .* \(break-even ([+-]\d+\.\d)%\)", block)
        assert match, block
        assert float(match.group(1)) == round(100 * s.full_cost_break_even(p_now, sc), 1)
        assert "Each percentage point of price change is worth A$" in block
        assert "Cost of each kg gained" in block


# --------------------------------------------------------------------------
# Season stress test (critic review, option 1)
# --------------------------------------------------------------------------

def synthetic_changes(shift, seed=3):
    """16 years of weekly changes with year-level noise; weeks 46-50 shifted."""
    rng = np.random.default_rng(seed)
    weeks = pd.date_range("2010-01-04", "2025-12-29", freq="W-MON")
    year_level = {y: rng.normal(0, 0.01) for y in range(2010, 2026)}
    values = [year_level[d.year] + rng.normal(0, 0.03) for d in weeks]
    changes = pd.Series(values, index=weeks)
    in_season = np.isin(s.week_of_year(weeks), range(46, 51))
    changes[in_season] += shift
    return changes


@pytest.mark.parametrize("shift, established", [(-0.06, True), (0.0, False)])
def test_season_difference_detects_a_real_shift_only(shift, established):
    decision = pd.Timestamp("2025-11-24")           # ISO week 48
    point, low, high = s.season_difference(synthetic_changes(shift), decision)
    assert low <= point <= high
    assert (low > 0 or high < 0) == established


@pytest.mark.parametrize("pooled, season, verdict", [
    ((100, (50, 150)), (80, (10, 150)), "robust"),
    ((100, (50, 150)), (40, (-10, 90)), "stays positive"),
    ((100, (50, 150)), (-20, (-80, 40)), "turns negative"),
    ((-5, (-30, 20)), (-20, (-80, 40)), "not positive"),
])
def test_robustness_verdict(pooled, season, verdict):
    assert verdict in s.robustness_verdict(pooled[0], pooled[1], season[0], season[1])


@pytest.mark.db
def test_report_shows_the_season_stress_test(report, prices):
    """The header states the seasonal difference and whether it is
    established, consistently with its interval; every scenario has a stress
    block and a robustness line."""
    match = re.search(r"SEASON STRESS TEST: .*interval of the difference ([+-]\d+\.\d) to "
                      r"([+-]\d+\.\d) pp: the seasonal pattern is (NOT established|established)",
                      report)
    assert match, report
    low, high, status = float(match.group(1)), float(match.group(2)), match.group(3)
    assert (status == "established") == (low > 0 or high < 0)
    last = s.decision_week(prices)
    point, lo, hi = s.season_difference(s.historical_changes(prices, H), last)
    assert (round(100 * lo, 1), round(100 * hi, 1)) == (low, high)
    assert report.count(f"SEASON STRESS TEST, only the") == 2
    assert report.count(f"(pattern {status}, see above)") == 2
    assert report.count("Robustness, full costs:") == 2


# --------------------------------------------------------------------------
# Risk figures (critic review, option 3)
# --------------------------------------------------------------------------

def test_risk_summary_on_known_margins():
    margin = np.arange(-50, 50, dtype=float)       # -50 .. 49, 100 values
    r = s.risk_summary(margin, loss_limit=40)
    assert r["worst_10_mean"] == pytest.approx(np.mean(np.arange(-50, -40)), abs=0.6)
    assert r["mean"] == pytest.approx(-0.5)
    assert r["p_win"] == pytest.approx(0.49)
    assert r["p_large_loss"] == pytest.approx(0.10)   # -50 .. -41


@pytest.mark.db
def test_report_prints_risk_figures_and_labels_the_interval(report):
    """Every cost case prints the tail, the mean and P(large loss), and the
    interval is labelled as the uncertainty of the median."""
    for label in ("Average of the worst 10%:", "Mean:", "Probability of losing more than A$"):
        assert report.count(label) == 4, label        # 2 scenarios x 2 cost cases
    assert report.count("not the range of outcomes") >= 4
    # The only "90% interval" left are the header's definition and the
    # interval of the seasonal difference, which are labelled as such.
    rest = (report.replace("Uncertainty of the median: 90% interval", "")
            .replace("90% interval of the difference", ""))
    assert "90% interval " not in rest


# --------------------------------------------------------------------------
# Year-end windows diagnostic (critic review, V8)
# --------------------------------------------------------------------------

@pytest.mark.db
def test_readme_quotes_the_year_end_diagnostic(con):
    """The README Limitations figures come from src/simulation/year_end_windows.py."""
    import year_end_windows as y
    r = y.summary(con)
    text = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
    match = re.search(r"removes (\d+) of the (\d+) heavy steer 8-week windows", text)
    assert match, "README no longer quotes the lost windows"
    assert (int(match.group(1)), int(match.group(2))) == (r["windows_lost"], r["windows_possible"])
    match = re.search(r"8-week change (\d+\.\d)% against (\d+\.\d)%, leaving out the windows "
                      r"that use three holiday values", text)
    assert match, "README no longer quotes the volatility comparison"
    assert (float(match.group(1)), float(match.group(2))) == (
        round(100 * r["sd_recoverable_clean"], 1), round(100 * r["sd_complete"], 1))
    assert len(r["outlier_days"]) == 3
    for day in r["outlier_days"]:
        assert f"{day.day} December {day.year}" in text, day


def test_baja7_compare_reuses_the_main_loader():
    """BAJA 7 - sell_or_wait_compare.py:27, 31-47 copy the constant and loader."""
    assert c.load_heavy_steer_weekly is s.load_heavy_steer_weekly
    assert c.LIVE_WEIGHT_KG == s.LIVE_WEIGHT_KG


@pytest.mark.db
def test_script_tests_compare_and_dashboard_use_the_same_decision_week(con, prices, report):
    """One function, sell_or_wait.decision_week, defines the decision week.
    The printed report, decision_inputs, the tests' prices, the comparison and
    the dashboard band all give the published week and its price."""
    import dashboard_tables as d

    week, price = s.PUBLISHED_AS_OF, 487.66
    m = re.search(r"latest price (\d+\.\d) c/kg live weight \(week of (\d{4}-\d{2}-\d{2})\)", report)
    assert m, "the report no longer prints the decision week"
    assert pd.Timestamp(m.group(2)) == week
    assert float(m.group(1)) == pytest.approx(price, abs=0.05)

    inputs = s.decision_inputs(con)
    assert inputs["last_week"] == week == s.decision_week(prices)
    assert inputs["price_now"] == pytest.approx(price, abs=0.005)
    assert prices.loc[s.decision_week(prices)] == pytest.approx(price, abs=0.005)

    heavy, _ = c.load_series(con)["Heavy steer (c/kg lwt)"]
    assert s.decision_week(heavy) == week
    assert heavy.loc[s.decision_week(heavy)] == pytest.approx(price, abs=0.005)

    band = d.band_table(con, d.band_run_date(s.PUBLISHED_AS_OF)).iloc[0]
    assert band.forecast_week == week.date().isoformat()
    assert band.price_now == pytest.approx(price, abs=0.005)
