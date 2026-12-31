from itertools import combinations, pairwise

import numpy as np
import pandas as pd
import pytest

from brent import bayes, breaks


def brute_force(x, max_breaks, min_size, cost):
    best = []
    for count in range(max_breaks + 1):
        options = []
        for cut in combinations(range(1, len(x)), count):
            edges = [0, *cut, len(x)]
            sizes = np.diff(edges)
            if sizes.min() >= min_size:
                total = sum(cost(x[a:b]) for a, b in pairwise(edges))
                options.append((total, list(cut)))
        best.append(min(options))
    return best


@pytest.mark.parametrize(
    ("kind", "cost"),
    [
        ("variance", lambda s: len(s) * np.log(np.mean(s**2))),
        ("mean", lambda s: np.sum((s - s.mean()) ** 2)),
    ],
)
def test_search_matches_trying_every_split(kind, cost):
    x = np.random.default_rng(0).normal(size=18) * np.repeat([1, 4, 1], 6)
    result = breaks.segment(x, kind, 3, 3)
    expected = brute_force(x, 3, 3, cost)
    np.testing.assert_allclose(result.costs, [e[0] for e in expected])
    assert result.breaks == [e[1] for e in expected]


def test_series_too_short_for_the_breaks_is_rejected():
    with pytest.raises(ValueError, match="cannot hold"):
        breaks.segment(np.ones(10), "mean", 3, 5)


def weekly(values):
    return pd.Series(values, index=pd.date_range("2000-01-07", periods=len(values), freq="W-FRI"))


def test_volatility_change_is_found_near_the_true_week():
    rng = np.random.default_rng(3)
    x = weekly(rng.standard_t(5, 400) * np.repeat([0.02, 0.06], 200))
    found = breaks.volatility_regimes(x, 26, 100, 0.05, 5, seed=0)
    assert len(found.positions) == 1
    assert abs(found.positions[0] - 200) <= 10
    low, high = found.regimes["annual_volatility"]
    assert 2 < high / low < 4.5


def test_fat_tails_alone_rarely_look_like_a_break():
    alarms = 0
    for seed in range(20):
        x = np.random.default_rng(seed).standard_t(3, 300) * 0.03
        penalty = breaks.calibrate_penalty(x, 26, 100, 0.05, seed=seed)
        alarms += bool(breaks.segment(x, "variance", 4, 26).select(penalty))
    assert alarms <= 4  # 1 expected; more than 4 has a probability of about 0.3%


def test_random_walk_levels_are_not_reported_as_meaningful(random_prices):
    result = breaks.level_breaks(random_prices, 12, 5, 200, seed=0)
    assert len(result.segments) > 1  # the usual method does report breaks here
    assert result.p_value > 0.05


def test_real_level_shift_is_reported_as_meaningful():
    rng = np.random.default_rng(0)
    index = pd.bdate_range("2000-01-03", periods=3900)
    level = np.where(np.arange(3900) < 1950, 20, 80)
    prices = pd.Series(level * np.exp(rng.normal(0, 0.05, 3900)), index=index)
    assert breaks.level_breaks(prices, 24, 5, 200, seed=0).p_value < 0.05


@pytest.mark.slow
def test_bayesian_model_dates_a_known_break():
    rng = np.random.default_rng(5)
    x = weekly(rng.standard_t(6, 160) * np.repeat([0.02, 0.06], 80))
    result = bayes.date_break(x, draws=500, tune=500, chains=2, seed=1)
    low, high = result.date_range()
    assert low - pd.Timedelta(weeks=2) <= x.index[80] <= high + pd.Timedelta(weeks=2)
    middle, bottom, top = result.ratio_interval()
    assert bottom < middle < top and bottom > 1
    assert result.week_probability.sum() == pytest.approx(1)
    assert result.max_rhat < 1.05


@pytest.mark.slow
def test_bayesian_model_does_not_confirm_a_change_that_is_not_there():
    x = weekly(np.random.default_rng(9).standard_t(5, 160) * 0.03)
    _, low, high = bayes.date_break(x, draws=500, tune=500, chains=2, seed=1).ratio_interval()
    assert low < 1 < high
