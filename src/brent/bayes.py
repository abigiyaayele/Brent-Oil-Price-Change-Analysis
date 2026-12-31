"""Bayesian dating of a single volatility break with PyMC.

The detector in `breaks` returns one date per break. This model returns a probability for every
week, so a report can say how precisely the break is dated.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
from scipy import stats


@dataclass(frozen=True)
class BreakPosterior:
    week_probability: pd.Series
    ratio: np.ndarray
    max_rhat: float
    divergences: int

    @property
    def most_likely(self) -> pd.Timestamp:
        return pd.Timestamp(self.week_probability.idxmax())

    def date_range(self, mass: float = 0.9) -> tuple[pd.Timestamp, pd.Timestamp]:
        """Central range that contains `mass` of the probability."""
        cumulative = self.week_probability.cumsum()
        tail = (1 - mass) / 2
        low = cumulative.index[int(np.searchsorted(cumulative, tail))]
        high = cumulative.index[
            min(int(np.searchsorted(cumulative, 1 - tail)), len(cumulative) - 1)
        ]
        return pd.Timestamp(low), pd.Timestamp(high)

    def ratio_interval(self, mass: float = 0.9) -> tuple[float, float, float]:
        """Median and central interval of volatility after the break divided by before."""
        low, middle, high = np.quantile(self.ratio, [(1 - mass) / 2, 0.5, (1 + mass) / 2])
        return float(middle), float(low), float(high)


def _split_rhat(samples: np.ndarray) -> float:
    """Gelman-Rubin statistic of (chains, draws), with each chain cut in half."""
    half = samples.shape[1] // 2
    parts = np.concatenate([samples[:, :half], samples[:, half : 2 * half]])
    within = parts.var(axis=1, ddof=1).mean()
    between = parts.mean(axis=1).var(ddof=1)
    return float(np.sqrt((half - 1) / half + between / within))


def date_break(
    returns: pd.Series, draws: int, tune: int, chains: int, seed: int, margin: int = 4
) -> BreakPosterior:
    """Estimate when volatility changed inside `returns`, assuming that it changed once.

    Returns follow a Student-t distribution, so a single extreme week does not look like a new
    regime. The break week is summed out of the likelihood, which leaves only continuous
    parameters and lets PyMC's gradient-based sampler work well.
    """
    x = returns.to_numpy(float)
    n = len(x)
    if n < 4 * margin:
        raise ValueError("Too few weeks to date a break")
    scale = float(np.std(x))
    candidates = np.arange(margin, n - margin + 1)

    with pm.Model():
        before = pm.HalfNormal("before", 2 * scale)
        after = pm.HalfNormal("after", 2 * scale)
        nu = pm.Gamma("nu", alpha=2, beta=0.1)
        mu = pm.Normal("mu", 0, scale)
        log_before = pm.logp(pm.StudentT.dist(nu=nu + 2, mu=mu, sigma=before), x)
        log_after = pm.logp(pm.StudentT.dist(nu=nu + 2, mu=mu, sigma=after), x)
        first = pt.concatenate([[0.0], pt.cumsum(log_before)])
        second = pt.concatenate([[0.0], pt.cumsum(log_after)])
        by_week = first[candidates] + second[n] - second[candidates]
        pm.Potential("likelihood", pt.logsumexp(by_week) - np.log(len(candidates)))
        trace = pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            cores=min(chains, 4),
            random_seed=seed,
            target_accept=0.9,
            progressbar=False,
            compute_convergence_checks=False,
        )

    names = ("before", "after", "nu", "mu")
    posterior = {name: np.asarray(trace["posterior"][name]) for name in names}
    flat = {name: values.reshape(-1, 1) for name, values in posterior.items()}

    # Average the exact week probabilities over the posterior draws
    def densities(sigma: np.ndarray) -> np.ndarray:
        logs = stats.t.logpdf(x[None, :], df=flat["nu"] + 2, loc=flat["mu"], scale=sigma)
        return np.concatenate([np.zeros((len(logs), 1)), np.cumsum(logs, axis=1)], axis=1)

    first_np, second_np = densities(flat["before"]), densities(flat["after"])
    log_weight = first_np[:, candidates] + second_np[:, [n]] - second_np[:, candidates]
    weight = np.exp(log_weight - log_weight.max(axis=1, keepdims=True))
    probability = (weight / weight.sum(axis=1, keepdims=True)).mean(axis=0)

    # Candidate k means that week k is the first week of the new regime
    weeks = returns.index.append(pd.DatetimeIndex([returns.index[-1] + pd.Timedelta(weeks=1)]))
    return BreakPosterior(
        week_probability=pd.Series(probability, index=weeks[candidates]),
        ratio=(flat["after"] / flat["before"]).ravel(),
        max_rhat=max(_split_rhat(posterior[name]) for name in names),
        divergences=int(np.asarray(trace["sample_stats"]["diverging"]).sum()),
    )
