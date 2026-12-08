"""Week-of-year seasonality analysis (src/analysis/season_analysis.py).

The method tests use small synthetic tables, so they need no database.
"""

import numpy as np
import pytest

import season_analysis as sa


def table(years=3, fill=np.nan):
    return np.full((years, 52), fill, dtype=float)


def test_grouped_window_crosses_into_the_next_year():
    """Week 52 of year y is next to weeks 1-2 of year y+1, not of year y."""
    a = table(2)
    a[0, 49], a[0, 50] = 1.0, 1.0           # weeks 50-51 of year 0
    a[0, 1] = 100.0                         # week 2 of year 0: 11 months earlier
    a[1, 0], a[1, 1] = 4.0, 4.0             # weeks 1-2 of year 1
    g = sa.grouped(a, 2)
    assert g[0, 51] == pytest.approx(2.5)   # mean of 1, 1, 4, 4; no 100


def test_rotation_keeps_the_gaps_in_place_and_the_values_of_each_year():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(5, 52))
    a[:, [0, 43, 44, 51]] = np.nan
    a[4, 40:] = np.nan
    for _ in range(20):
        r = sa.rotate_years(a, rng)
        assert (np.isnan(r) == np.isnan(a)).all()
        for i in range(a.shape[0]):
            assert sorted(r[i][~np.isnan(r[i])]) == sorted(a[i][~np.isnan(a[i])])


def test_placebo_p_value_is_never_zero():
    assert sa.perm_p([0, 0, 0], 5) == pytest.approx(1 / 4)
    assert sa.perm_p([0, 1, 2, 3], 2, "less") == pytest.approx(4 / 5)
    assert sa.perm_p([0, 1, 2, 3], 2, "two") == 1.0


def test_variants_count_every_choice():
    assert len(sa.VARIANTS) == (len(sa.WIDTHS) * len(sa.LEVELS)
                                * len(sa.DIRECTIONS) * len(sa.REFERENCES))
    assert set(sa.SHOWN) <= set(sa.VARIANTS)


def test_adjusted_p_is_not_below_raw_p():
    rng = np.random.default_rng(1)
    a = rng.normal(0.01, 0.05, size=(12, 52))
    r = sa.global_test(a, n_perm=100, seed=1)
    for v in sa.VARIANTS:
        assert r["adjusted"][v] >= r["raw"][v] - 1e-12, v


@pytest.mark.db
@pytest.mark.slow
def test_report_shows_variants_seeds_and_adjusted_p(con, capsys, monkeypatch):
    monkeypatch.setattr(sa, "N_PERM", 50)
    monkeypatch.setattr(sa, "SEEDS", (1, 2))
    monkeypatch.setattr(sa, "summary", lambda c, n_perm=50, seeds=(1, 2),
                        _f=sa.summary: _f(c, n_perm, seeds))
    sa.main()
    out = capsys.readouterr().out
    assert f"Variants tried: {len(sa.VARIANTS)}" in out
    assert "seeds (1, 2)" in out
    assert out.count(f"adjusted for {len(sa.VARIANTS)} variants") == len(sa.SHOWN)


@pytest.mark.db
def test_readme_quotes_the_season_analysis(heavy_steer_weekly):
    """README Limitations quotes the decision-season medians and the number of
    variants from src/analysis/season_analysis.py (seed-free figures only)."""
    import re
    from conftest import ROOT
    text = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
    t = sa.year_week_table(sa.s.prices_as_of(heavy_steer_weekly))
    a, years = t.to_numpy(), t.index.to_numpy()

    def median(sel):
        m = sa.arc_means(a[sel], sa.DECISION_ARC)
        return f"{100 * np.median(m[~np.isnan(m)]):+.1f}%"

    match = re.search(r"the median change is (-?\+?\d\.\d%) in 2010-2026 .*?: "
                      r"(-?\+?\d\.\d%) in 2010-2019 and (\+?-?\d\.\d%) in 2020-2026 \((\d) years\)", text)
    assert match, "README no longer quotes the decision-season medians"
    quoted = [q if q.startswith(("-", "+")) else "+" + q for q in match.groups()[:3]]
    assert quoted == [median(years > 0), median(years <= sa.TRAIN_END), median(years > sa.TRAIN_END)]
    recent = sa.arc_means(a[years > sa.TRAIN_END], sa.DECISION_ARC)
    assert int(match.group(4)) == (~np.isnan(recent)).sum()
    assert f"adjusted for the {len(sa.VARIANTS)} variants tried" in text


# --------------------------------------------------------------------------
# Calibration: without seasonality, how often are weeks marked?
# --------------------------------------------------------------------------

NOMINAL = 0.10      # a 90% interval: at most 10% of weeks marked by chance


def synthetic_no_season(rng, years=17, drift=0.002):
    """8-week changes with no week-of-year effect: weekly log returns with a
    random drift per year and AR(1) noise, summed along the chronological
    series (so windows overlap and cross the year end like the real ones).
    The gaps mimic the year-end break and an unfinished last year."""
    n = years * 52 + 8
    mu = np.repeat(rng.normal(drift, 0.003, years + 1), 52)[:n]
    e = np.empty(n)
    e[0] = rng.normal(0, 0.025)
    for t in range(1, n):
        e[t] = 0.3 * e[t - 1] + rng.normal(0, 0.025)
    c = np.convolve(mu + e, np.ones(8), "valid")[:years * 52]
    a = (np.exp(c) - 1).reshape(years, 52)
    a[:, [0, 43, 44, 51]] = np.nan
    a[-1, 40:] = np.nan
    return a


def attainable_rate(n_years, p):
    """Exact share of weeks the CP interval marks when the years are
    independent and P(positive) = p. CP is discrete and conservative, so
    with 16-17 years this is about 6%, not 10%."""
    from scipy.stats import binom
    lo, hi = sa.cp_bounds(0.90)
    rates = []
    for n in n_years:
        k = np.arange(n + 1)
        rates.append((binom.pmf(k, n, p) * ((lo[n, k] > p) | (hi[n, k] < p))).sum())
    return float(np.mean(rates))


def marked_rate(h, ref, drift, sims=200, seed=0):
    rng = np.random.default_rng(seed)
    rates, expected = [], []
    for _ in range(sims):
        a = synthetic_no_season(rng, drift=drift)
        n, _, up, down = sa.week_marks(sa.grouped(a, h), 0.90, sa.reference_share(a, ref))
        ok = n >= sa.MIN_YEARS
        rates.append((up | down)[ok].mean())
        expected.append(attainable_rate(n[ok], sa.pooled_share(a)))
    return float(np.mean(rates)), float(np.mean(expected))


@pytest.mark.slow
@pytest.mark.parametrize("drift", [0.0, 0.002])
@pytest.mark.parametrize("h", [0, 2])
def test_calibration_marks_against_the_pooled_share(h, drift):
    """Without seasonality, the share of weeks marked against the pooled
    share stays at or below the nominal 10%, and not far below what the
    interval attains with independent years: overlapping windows, year
    effects and autocorrelation do not inflate it."""
    rate, attainable = marked_rate(h, "pooled", drift)
    assert attainable / 2 <= rate <= NOMINAL, f"rate {rate:.3f}, attainable {attainable:.3f}"


@pytest.mark.slow
@pytest.mark.parametrize("h", [0, 2])
def test_calibration_marks_against_50pct_without_drift(h):
    rate, attainable = marked_rate(h, "50%", 0.0)
    assert attainable / 2 <= rate <= NOMINAL, f"rate {rate:.3f}, attainable {attainable:.3f}"


@pytest.mark.slow
@pytest.mark.xfail(strict=True, reason=(
    "With an upward drift (the real series: 56% of changes positive) marks "
    "against 50% flag about 9-10% of weeks without any seasonality, against "
    "about 6% attainable; this is why the report also marks against the "
    "pooled share"))
@pytest.mark.parametrize("h", [0, 2])
def test_calibration_marks_against_50pct_with_drift(h):
    rate, attainable = marked_rate(h, "50%", 0.002)
    assert rate <= attainable + 0.015, f"rate {rate:.3f}, attainable {attainable:.3f}"


@pytest.mark.slow
def test_calibration_global_placebo_test_rejects_at_its_level():
    """Without seasonality the rotation test on the count of marked weeks
    (+/-2, pooled share) gives p <= 0.05 in about 5% of the series."""
    rng = np.random.default_rng(1)
    pvalues = []
    for i in range(100):
        a = synthetic_no_season(rng)

        def count(b):
            _, _, up, down = sa.week_marks(sa.grouped(b, 2), 0.90, sa.pooled_share(b))
            return int((up | down).sum())

        prng = np.random.default_rng(100 + i)
        null = [count(sa.rotate_years(a, prng)) for _ in range(200)]
        pvalues.append(sa.perm_p(null, count(a)))
    reject = float(np.mean(np.array(pvalues) <= 0.05))
    assert 0.01 <= reject <= 0.10, f"rejects {reject:.0%} at the 5% level"
