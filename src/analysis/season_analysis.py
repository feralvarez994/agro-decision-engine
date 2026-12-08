"""Week-of-year seasonality of the heavy steer 8-week change (exploratory).

Unit of evidence: one value per (year, start week). Weeks within a year
overlap (an 8-week window shares 7 weeks with the next one), so the years
are the independent units, not the 52 weeks.

What it prints:
  1-2. per start week (single and +/-2), the share of years with a positive
     change and a 90% Clopper-Pearson interval. A week is marked UP/DOWN
     when its interval excludes the reference share: 50%, or the pooled
     share of all weeks (the series drifts up, so "no season" is not 50%).
     The marks are NOT corrected for the 52 comparisons: descriptive only;
  3. a global test: how many weeks are marked, against a placebo that
     rotates the week labels of each year. It reports the raw p of the
     variants shown and the p adjusted for ALL the variants tried
     (VARIANTS: window width x interval level x direction x reference);
  4. arcs of start weeks: 46-50 is the season of the decision (week 48
     +/- 2, fixed by the decision before looking at the data); 36-49 and
     40-43 were found by looking at 2010-2026. Each one for 2010-2026,
     2010-2019 and 2020-2026 (out of sample for the arcs found up to 2019).

Placebo (rotate_years): each year's observed values are rotated among the
weeks that have data, so the gaps of the year-end break stay where they are.
It keeps each year's level, drift and autocorrelation and breaks only the
calendar. p-values are (1 + #placebo >= observed) / (N + 1), and every
placebo is repeated with SEEDS so the seed noise is visible.

The +/-h window is built on the chronological series: week 52 of year y is
next to weeks 1-2 of year y+1, not of year y.

Read-only: it opens the database read-only and prints a report. Exploratory:
the "downside only" reading was chosen after looking at the data (see
docs/critic_review.md), which is why the adjusted p is printed next to it.
Run: python src/analysis/season_analysis.py (about a minute).
"""

import sys
from functools import lru_cache
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import beta

SRC = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SRC / "forecast"), str(SRC / "simulation")]
import sell_or_wait as s  # noqa: E402

DB_PATH = SRC.parent / "data" / "agro.duckdb"
TRAIN_END = 2019
MIN_YEARS = 8                      # a week needs this many years to be marked
N_PERM = 2000
SEEDS = (1, 2, 3, 4, 5)
WIDTHS = (0, 1, 2, 3)              # +/- weeks averaged per year
LEVELS = (0.80, 0.90, 0.95)        # interval levels
DIRECTIONS = ("any", "UP", "DOWN")
REFERENCES = ("50%", "pooled")     # share a week is compared with
VARIANTS = [(h, lv, d, ref) for h in WIDTHS for lv in LEVELS
            for d in DIRECTIONS for ref in REFERENCES]
SHOWN = [(h, 0.90, d, ref) for ref in REFERENCES for h in (2, 0) for d in DIRECTIONS]
DECISION_ARC = range(46, 51)       # start week 48 +/- 2 (SEASON_WEEKS)
ARCS = {"46-50": DECISION_ARC, "36-49": range(36, 50), "40-43": range(40, 44)}


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

def year_week_table(prices):
    """Year x week (1-52) table of 8-week changes. Week 53 is folded into 52
    by week_of_year; if a year then has two values for week 52, the first is
    kept. Missing (year, week) pairs are NaN."""
    ch = s.historical_changes(prices, s.HORIZON_WEEKS)
    df = pd.DataFrame({"change": ch.values, "year": ch.index.year,
                       "week": s.week_of_year(ch.index)})
    df = df.groupby(["year", "week"], as_index=False)["change"].first()
    return df.pivot(index="year", columns="week", values="change").reindex(columns=range(1, 53))


# --------------------------------------------------------------------------
# Method (numpy on a years x 52 array, so the tests can use synthetic data)
# --------------------------------------------------------------------------

def grouped(a, h):
    """Per year, the mean of the changes that start within +/-h weeks of each
    week, along the chronological series (the window crosses into the
    previous or next year's row). NaNs are skipped; all-NaN gives NaN."""
    if h == 0:
        return a.copy()
    flat = pd.Series(a.ravel())
    return flat.rolling(2 * h + 1, center=True, min_periods=1).mean().to_numpy().reshape(a.shape)


@lru_cache(maxsize=None)
def cp_bounds(level, n_max=60):
    """Clopper-Pearson bounds as lookup arrays lo[n, k], hi[n, k]."""
    lo = np.full((n_max + 1, n_max + 1), np.nan)
    hi = np.full((n_max + 1, n_max + 1), np.nan)
    a = (1 - level) / 2
    for n in range(1, n_max + 1):
        for k in range(n + 1):
            lo[n, k] = 0.0 if k == 0 else beta.ppf(a, k, n - k + 1)
            hi[n, k] = 1.0 if k == n else beta.ppf(1 - a, k + 1, n - k)
    return lo, hi


def pooled_share(a):
    """Share of all (year, week) values that are positive."""
    v = a[~np.isnan(a)]
    return float((v > 0).mean())


def reference_share(a, ref):
    return 0.5 if ref == "50%" else pooled_share(a)


def week_marks(a, level, reference, min_years=MIN_YEARS):
    """Per week: n years, k positive, and UP/DOWN marks (the CP interval of
    k/n excludes `reference`). Weeks with fewer than min_years are never marked."""
    n = (~np.isnan(a)).sum(0)
    k = (a > 0).sum(0)
    lo, hi = cp_bounds(level)
    ok = n >= min_years
    return n, k, ok & (lo[n, k] > reference), ok & (hi[n, k] < reference)


def rotate_years(a, rng):
    """Placebo: rotate each year's observed values by a random offset among
    the weeks that have data. The NaN pattern does not move."""
    out = a.copy()
    for i in range(a.shape[0]):
        m = ~np.isnan(a[i])
        if m.sum() > 1:
            out[i, m] = np.roll(a[i, m], rng.integers(m.sum()))
    return out


def count_stats(a):
    """Number of marked weeks for every variant in VARIANTS. The reference
    share is computed on `a`; it does not change under rotation."""
    refs = {ref: reference_share(a, ref) for ref in REFERENCES}
    out = {}
    for h in WIDTHS:
        g = grouped(a, h)
        for lv in LEVELS:
            for ref, p0 in refs.items():
                _, _, up, down = week_marks(g, lv, p0)
                out[(h, lv, "UP", ref)] = int(up.sum())
                out[(h, lv, "DOWN", ref)] = int(down.sum())
                out[(h, lv, "any", ref)] = int(up.sum() + down.sum())
    return out


def perm_p(null, obs, side="greater"):
    """Placebo p-value with the +1 correction. side: greater, less or two
    (twice the smaller tail, capped at 1)."""
    null = np.asarray(null)
    n = len(null)
    ge = (1 + (null >= obs).sum()) / (n + 1)
    le = (1 + (null <= obs).sum()) / (n + 1)
    return {"greater": ge, "less": le, "two": min(1.0, 2 * min(ge, le))}[side]


def global_test(a, n_perm=N_PERM, seed=1):
    """Observed counts, raw p per variant and p adjusted for all VARIANTS
    (min-p over the variants, on the same placebo draws)."""
    obs = count_stats(a)
    rng = np.random.default_rng(seed)
    null = np.array([[st[v] for v in VARIANTS]
                     for st in (count_stats(rotate_years(a, rng)) for _ in range(n_perm))])
    o = np.array([obs[v] for v in VARIANTS])
    raw = (1 + (null >= o).sum(0)) / (n_perm + 1)
    # p of each placebo draw within its variant: share of draws >= it
    srt = np.sort(null, axis=0)
    null_p = np.column_stack([(n_perm - np.searchsorted(srt[:, j], null[:, j], "left")) / n_perm
                              for j in range(len(VARIANTS))])
    min_null = null_p.min(1)
    adjusted = (1 + (min_null[:, None] <= raw[None, :]).sum(0)) / (n_perm + 1)
    p_any_down = {h: {ref: float((null[:, VARIANTS.index((h, 0.90, "DOWN", ref))] >= 1).mean())
                      for ref in REFERENCES} for h in WIDTHS}
    return {"observed": obs, "raw": dict(zip(VARIANTS, raw)),
            "adjusted": dict(zip(VARIANTS, adjusted)), "p_any_down": p_any_down}


def arc_means(a, weeks):
    """Per year, the mean change of the windows that start in `weeks`."""
    sub = a[:, [w - 1 for w in weeks]]
    n = (~np.isnan(sub)).sum(1)
    total = np.where(np.isnan(sub), 0.0, sub).sum(1)
    return np.where(n > 0, total / np.maximum(n, 1), np.nan)


def arc_test(a, weeks, n_perm=N_PERM, seed=1):
    """Median over years of the arc mean, against the rotation placebo.
    Returns the median, the share of years below 0, n years and the
    two-sided p."""
    m = arc_means(a, weeks)
    m = m[~np.isnan(m)]
    obs = float(np.median(m))
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        pm = arc_means(rotate_years(a, rng), weeks)
        null.append(np.median(pm[~np.isnan(pm)]))
    return {"median": obs, "neg_share": float((m < 0).mean()), "n_years": len(m),
            "p_two": perm_p(null, obs, "two")}


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------

def summary(con, n_perm=N_PERM, seeds=SEEDS, as_of=s.PUBLISHED_AS_OF):
    """Everything the report prints, as a dict (the tests read it), with the
    prices up to `as_of` (the published week by default; "latest" for all)."""
    table = year_week_table(s.prices_as_of(s.load_heavy_steer_weekly(con), as_of))
    a = table.to_numpy()
    years = table.index.to_numpy()
    out = {"table": table, "pooled_share": pooled_share(a),
           "n_windows": int((~np.isnan(a)).sum()), "years": (int(years.min()), int(years.max()))}
    out["global"] = {seed: global_test(a, n_perm, seed) for seed in seeds}
    periods = {f"{years.min()}-{years.max()}": years > 0,
               f"{years.min()}-{TRAIN_END}": years <= TRAIN_END,
               f"{TRAIN_END + 1}-{years.max()}": years > TRAIN_END}
    out["arcs"] = {(name, per): [arc_test(a[sel], weeks, n_perm, seed) for seed in seeds]
                   for name, weeks in ARCS.items() for per, sel in periods.items()}
    return out


def _range(values, fmt="{:.3f}"):
    lo, hi = min(values), max(values)
    return fmt.format(lo) if lo == hi else f"{fmt.format(lo)}-{fmt.format(hi)}"


def week_table(a, h, ref_pooled):
    g = grouped(a, h)
    lo, hi = cp_bounds(0.90)
    n, k, up50, down50 = week_marks(g, 0.90, 0.5)
    _, _, upp, downp = week_marks(g, 0.90, ref_pooled)
    med = [np.median(c[~np.isnan(c)]) if (~np.isnan(c)).any() else np.nan for c in g.T]
    return pd.DataFrame({
        "n_years": n, "pos": k, "share": np.round(100 * k / np.maximum(n, 1)),
        "lo": np.round(100 * lo[n, k]), "hi": np.round(100 * hi[n, k]),
        "median": np.round(100 * np.array(med), 1),
        "vs_50%": np.where(up50, "UP", np.where(down50, "DOWN", "")),
        "vs_pooled": np.where(upp, "UP", np.where(downp, "DOWN", ""))},
        index=pd.Index(range(1, 53), name="week"))


def main():
    con = duckdb.connect(str(DB_PATH), read_only=True)
    r = summary(con)
    a, ref = r["table"].to_numpy(), r["pooled_share"]
    print(f"Windows: {r['n_windows']}, years {r['years'][0]}-{r['years'][1]}; "
          f"pooled share positive {ref:.0%}")
    print(f"Variants tried: {len(VARIANTS)} = {len(WIDTHS)} window widths {WIDTHS} x "
          f"{len(LEVELS)} interval levels {LEVELS} x {len(DIRECTIONS)} directions "
          f"{DIRECTIONS} x {len(REFERENCES)} reference shares {REFERENCES}.")
    print(f"Placebo: rotation of each year's values among its weeks with data, "
          f"{N_PERM} draws x seeds {SEEDS}; p = (1 + #>=) / (N + 1); "
          f"ranges are over the seeds.\n")

    for i, (h, title) in enumerate(((0, "SINGLE START WEEK"), (2, "START WEEK +/-2 (chronological)")), 1):
        print(f"{i}) {title}: share of years positive, 90% CP interval. "
              f"Marks are uncorrected and descriptive only")
        print(week_table(a, h, ref).to_string(), "\n")

    print("3) GLOBAL TEST: number of marked weeks (90% level) against the placebo")
    for v in SHOWN:
        obs = r["global"][SEEDS[0]]["observed"][v]
        raw = [r["global"][sd]["raw"][v] for sd in SEEDS]
        adj = [r["global"][sd]["adjusted"][v] for sd in SEEDS]
        print(f"  vs {v[3]:>6} +/-{v[0]} {v[2]:>4}: observed {obs:2d}; p {_range(raw)}; "
              f"adjusted for {len(VARIANTS)} variants {_range(adj)}")
    for rf in REFERENCES:
        for h in (2, 0):
            p1 = [r["global"][sd]["p_any_down"][h][rf] for sd in SEEDS]
            print(f"  placebo P(at least one DOWN week) vs {rf}, +/-{h}: {_range(p1)}")

    print("\n4) ARCS OF START WEEKS: median over years of the arc's mean change; "
          "two-sided placebo p")
    print("   46-50 is the decision season (fixed in advance); 36-49 and 40-43 were "
          "found by looking at 2010-2026, so only 2020-2026 tests them")
    for (name, per), res in r["arcs"].items():
        x = res[0]
        print(f"  {name:>5} {per}: median {x['median']:+.2%}, years below 0 "
              f"{x['neg_share']:.0%} (n={x['n_years']}), p {_range([z['p_two'] for z in res])}")


if __name__ == "__main__":
    main()
