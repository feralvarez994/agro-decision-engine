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
    t = sa.year_week_table(heavy_steer_weekly)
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
