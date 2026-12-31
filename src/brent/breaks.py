"""Change-point detection, with checks on what chance alone would produce.

Both searches use exact dynamic programming, so the result is the best possible split for a
given number of breaks and does not depend on a search path.

Volatility: weekly returns are close to uncorrelated, so a change in their variance can be
tested. Price level: prices behave like a random walk, which drifts into apparent "levels" even
when nothing changes. Level breaks are therefore compared with simulated random walks.
"""

from dataclasses import dataclass
from itertools import pairwise
from typing import Literal

import numpy as np
import pandas as pd
from arch import arch_model
from numba import njit


@njit(cache=True)
def _search(
    x: np.ndarray, use_variance: bool, max_breaks: int, min_size: int
) -> tuple[np.ndarray, np.ndarray]:
    """Best total cost, and the start of the last segment, for each break count and end point.

    The cost of a segment is minus twice its zero-mean normal log-likelihood, or its squared
    distance from the segment mean.
    """
    n = len(x)
    total, squares = np.zeros(n + 1), np.zeros(n + 1)
    for i in range(n):
        total[i + 1] = total[i] + x[i]
        squares[i + 1] = squares[i] + x[i] ** 2

    best = np.full((max_breaks + 1, n + 1), np.inf)
    previous = np.zeros((max_breaks + 1, n + 1), dtype=np.int64)
    for end in range(min_size, n + 1):
        for start in range(0, end - min_size + 1):
            length = end - start
            square = squares[end] - squares[start]
            if use_variance:
                cost = length * np.log(max(square / length, 1e-12))
            else:
                cost = square - (total[end] - total[start]) ** 2 / length
            if start == 0:
                best[0, end] = cost
                continue
            for count in range(1, max_breaks + 1):
                candidate = best[count - 1, start] + cost
                if candidate < best[count, end]:
                    best[count, end] = candidate
                    previous[count, end] = start
    return best, previous


@dataclass(frozen=True)
class Segmentation:
    """Best cost and break positions for each number of breaks, starting from none."""

    costs: np.ndarray
    breaks: list[list[int]]

    def select(self, penalty: float) -> list[int]:
        penalised = self.costs + penalty * np.arange(len(self.costs))
        return self.breaks[int(np.argmin(penalised))]


def segment(
    x: np.ndarray, kind: Literal["variance", "mean"], max_breaks: int, min_size: int
) -> Segmentation:
    """Find the lowest-cost segmentation for every number of breaks up to `max_breaks`."""
    n = len(x)
    if n < min_size * (max_breaks + 1):
        raise ValueError(f"{n} points cannot hold {max_breaks} breaks of at least {min_size}")
    best, previous = _search(np.asarray(x, dtype=float), kind == "variance", max_breaks, min_size)
    breaks: list[list[int]] = [[]]
    for count in range(1, max_breaks + 1):
        position, found = n, []
        for level in range(count, 0, -1):
            position = int(previous[level, position])
            found.append(position)
        breaks.append(found[::-1])
    return Segmentation(best[:, n], breaks)


def calibrate_penalty(
    x: np.ndarray, min_size: int, simulations: int, false_alarm_rate: float, seed: int
) -> float:
    """Penalty at which shuffled returns show any break with probability `false_alarm_rate`.

    Shuffling keeps the fat tails of oil returns but removes every regime. Textbook penalties
    assume normal returns and report breaks for single large moves.
    """
    rng = np.random.default_rng(seed)
    needed = np.empty(simulations)
    for i in range(simulations):
        costs = segment(rng.permutation(x), "variance", 4, min_size).costs
        needed[i] = np.max((costs[0] - costs[1:]) / np.arange(1, len(costs)))
    return float(np.quantile(needed, 1 - false_alarm_rate))


@dataclass(frozen=True)
class VolatilityBreaks:
    regimes: pd.DataFrame
    positions: list[int]
    penalty: float
    clustering_counts: np.ndarray


def volatility_regimes(
    returns: pd.Series,
    min_size: int,
    simulations: int,
    false_alarm_rate: float,
    garch_simulations: int,
    seed: int,
) -> VolatilityBreaks:
    """Split weekly returns into periods of roughly constant volatility.

    `clustering_counts` holds the number of breaks found in series simulated from one GARCH
    model with fixed parameters. It shows how many "regimes" ordinary volatility clustering
    would produce.
    """
    x = (returns - returns.mean()).to_numpy()
    limit = min(20, len(x) // min_size - 1)
    penalty = calibrate_penalty(x, min_size, simulations, false_alarm_rate, seed)
    positions = segment(x, "variance", limit, min_size).select(penalty)

    edges = [0, *positions, len(x)]
    rows = [
        {
            "start": returns.index[a],
            "end": returns.index[b - 1],
            "weeks": b - a,
            "annual_volatility": float(np.sqrt(np.mean(x[a:b] ** 2) * 52)),
        }
        for a, b in pairwise(edges)
    ]

    model = arch_model(x * 100, mean="zero", vol="garch", p=1, q=1, dist="t")
    params = model.fit(disp="off").params.to_numpy()
    counts = np.empty(garch_simulations, dtype=int)
    model.distribution = type(model.distribution)(seed=np.random.default_rng(seed))
    for i in range(garch_simulations):
        simulated = model.simulate(params, len(x))["data"].to_numpy()
        counts[i] = len(segment(simulated, "variance", limit, min_size).select(penalty))
    return VolatilityBreaks(pd.DataFrame(rows), positions, penalty, counts)


@dataclass(frozen=True)
class LevelBreaks:
    segments: pd.DataFrame
    explained: float
    random_walk_counts: np.ndarray
    random_walk_explained: np.ndarray

    @property
    def p_value(self) -> float:
        """Share of random walks whose levels explain at least as much of the series."""
        exceed = np.sum(self.random_walk_explained >= self.explained)
        return float((exceed + 1) / (len(self.random_walk_explained) + 1))


def _fit_levels(x: np.ndarray, max_breaks: int, min_size: int) -> tuple[list[int], float]:
    """Choose the number of level breaks with BIC, as change-point tutorials usually do."""
    result = segment(x, "mean", max_breaks, min_size)
    n = len(x)
    parameters = 2 * np.arange(max_breaks + 1) + 1
    bic = n * np.log(result.costs / n) + parameters * np.log(n)
    best = int(np.argmin(bic))
    return result.breaks[best], float(1 - result.costs[best] / result.costs[0])


def level_breaks(
    prices: pd.Series, min_size: int, max_breaks: int, simulations: int, seed: int
) -> LevelBreaks:
    """Find shifts in the average monthly price, and repeat the search on random walks."""
    monthly = np.log(prices.resample("ME").mean())
    x = monthly.to_numpy()
    positions, explained = _fit_levels(x, max_breaks, min_size)
    edges = [0, *positions, len(x)]
    rows = [
        {
            "start": monthly.index[a],
            "end": monthly.index[b - 1],
            "months": b - a,
            "typical_price": float(np.exp(x[a:b].mean())),
        }
        for a, b in pairwise(edges)
    ]

    rng = np.random.default_rng(seed)
    steps = np.diff(x) - np.diff(x).mean()
    counts, shares = np.empty(simulations, dtype=int), np.empty(simulations)
    for i in range(simulations):
        walk = np.concatenate([[0.0], np.cumsum(rng.choice(steps, len(steps)))])
        found, shares[i] = _fit_levels(walk, max_breaks, min_size)
        counts[i] = len(found)
    return LevelBreaks(pd.DataFrame(rows), explained, counts, shares)
