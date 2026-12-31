"""Estimate how far Brent could move in a day, and check those limits against what happened.

A producer loses when the price falls and a buyer loses when it rises, so both tails are used.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from arch import arch_model
from scipy import stats

LEVELS = (0.01, 0.05, 0.95, 0.99)
MODELS = ("historical", "ewma", "garch", "gjr_garch")
HISTORY = 500
EWMA_DECAY = 0.94
MAX_DAYS = 20  # the longest range that `range_backtest` checks


@dataclass(frozen=True)
class GarchParams:
    """A fitted GARCH(1,1) or GJR-GARCH(1,1,1) model of percentage returns."""

    mu: float
    omega: float
    alpha: float
    gamma: float
    beta: float
    nu: float

    def variances(self, returns: np.ndarray, start: float) -> np.ndarray:
        """Variance forecast for every day, plus one for the day after the last return."""
        out = np.empty(len(returns) + 1)
        out[0] = start
        for i, value in enumerate(returns):
            shock = value - self.mu
            effect = self.alpha + (self.gamma if shock < 0 else 0.0)
            out[i + 1] = self.omega + effect * shock**2 + self.beta * out[i]
        return out

    def quantiles(self, variance: float | np.ndarray, level: float) -> np.ndarray:
        unit = stats.t.ppf(level, self.nu) * np.sqrt((self.nu - 2) / self.nu)
        return self.mu + np.sqrt(variance) * unit


def fit_garch(returns: np.ndarray, asymmetric: bool) -> GarchParams:
    model = arch_model(returns, mean="constant", vol="garch", p=1, o=int(asymmetric), q=1, dist="t")
    fit = model.fit(disp="off", show_warning=False)
    if fit.convergence_flag != 0:
        raise RuntimeError("The volatility model did not converge")
    p = fit.params
    return GarchParams(
        mu=float(p["mu"]),
        omega=float(p["omega"]),
        alpha=float(p["alpha[1]"]),
        gamma=float(p.get("gamma[1]", 0.0)),
        beta=float(p["beta[1]"]),
        nu=float(p["nu"]),
    )


def backtest(returns: pd.Series, start: str, window: int, refit: int) -> pd.DataFrame:
    """One-day limits for every day since `start`. Each uses only earlier returns."""
    x = 100 * returns.to_numpy(float)
    first = int(returns.index.searchsorted(pd.Timestamp(start)))
    if first < window:
        raise ValueError("The backtest starts before the first estimation window is full")
    index = returns.index[first:]
    limits = {(model, level): np.empty(len(x) - first) for model in MODELS for level in LEVELS}

    variance = float(x[: first - HISTORY].var())
    for i in range(first - HISTORY, len(x)):
        if i >= first:
            recent = x[i - HISTORY : i]
            for level in LEVELS:
                limits["historical", level][i - first] = np.quantile(recent, level)
                limits["ewma", level][i - first] = np.sqrt(variance) * stats.norm.ppf(level)
        variance = EWMA_DECAY * variance + (1 - EWMA_DECAY) * x[i] ** 2

    for name, asymmetric in (("garch", False), ("gjr_garch", True)):
        for block in range(first, len(x), refit):
            past = x[block - window : block]
            params = fit_garch(past, asymmetric)
            stop = min(block + refit, len(x))
            variances = params.variances(x[block - window : stop], past.var())[window:-1]
            for level in LEVELS:
                limits[name, level][block - first : stop - first] = params.quantiles(
                    variances, level
                )

    frame = pd.DataFrame(limits, index=index)
    frame.columns = pd.MultiIndex.from_tuples(frame.columns, names=["model", "level"])
    frame["actual", ""] = x[first:]
    return frame


def kupiec(breaches: int, days: int, rate: float) -> float:
    """p-value that the true breach rate equals `rate`."""
    observed = min(max(breaches / days, 1e-12), 1 - 1e-12)
    ratio = breaches * np.log(rate / observed) + (days - breaches) * np.log(
        (1 - rate) / (1 - observed)
    )
    return float(stats.chi2.sf(-2 * ratio, 1))


def independence(breach: np.ndarray) -> float:
    """Christoffersen p-value that a breach does not make one tomorrow more likely."""
    before, after = breach[:-1], breach[1:]
    n = np.array([[np.sum((before == a) & (after == b)) for b in (0, 1)] for a in (0, 1)], float)
    if n[1].sum() == 0 or n[:, 1].sum() == 0:
        return float("nan")

    def likelihood(zeros: float, ones: float) -> float:
        share = ones / (zeros + ones)
        parts = [zeros * np.log(1 - share) if zeros else 0.0, ones * np.log(share) if ones else 0.0]
        return float(sum(parts))

    pooled = likelihood(n[:, 0].sum(), n[:, 1].sum())
    separate = likelihood(*n[0]) + likelihood(*n[1])
    return float(stats.chi2.sf(max(0.0, 2 * (separate - pooled)), 1))


def score(limits: pd.DataFrame) -> pd.DataFrame:
    """Breach rates and tick loss, the standard loss for quantile forecasts (lower is better)."""
    actual = limits["actual", ""].to_numpy()
    rows = []
    for model in MODELS:
        for level in LEVELS:
            limit = limits[model, level].to_numpy()
            breach = actual < limit if level < 0.5 else actual > limit
            rate = min(level, 1 - level)
            rows.append(
                {
                    "model": model,
                    "level": level,
                    "days": len(actual),
                    "expected_rate": round(rate, 4),
                    "breach_rate": float(breach.mean()),
                    "rate_p_value": kupiec(int(breach.sum()), len(breach), rate),
                    "independence_p_value": independence(breach.astype(int)),
                    "tick_loss": float(np.mean((level - (actual < limit)) * (actual - limit))),
                }
            )
    return pd.DataFrame(rows)


def choose_model(scores: pd.DataFrame) -> str:
    """Model with the lowest tick loss, averaged relative to `historical` at each level."""
    table = scores.pivot(index="level", columns="model", values="tick_loss")
    return str(table.div(table["historical"], axis=0).mean().idxmin())


@dataclass(frozen=True)
class RiskModel:
    """A saved volatility model that can produce price ranges without refitting."""

    name: str
    as_of: str
    last_price: float
    next_variance: float
    params: GarchParams

    @classmethod
    def fit(cls, prices: pd.Series, name: str, window: int) -> "RiskModel":
        if name not in ("garch", "gjr_garch"):
            raise ValueError(f"{name} has no parameters to save")
        returns = 100 * np.log(prices).diff().dropna().to_numpy()[-window:]
        params = fit_garch(returns, name == "gjr_garch")
        variance = float(params.variances(returns, returns.var())[-1])
        date = pd.DatetimeIndex(prices.index)[-1]
        return cls(name, f"{date:%Y-%m-%d}", float(prices.iloc[-1]), variance, params)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def load(cls, path: Path) -> "RiskModel":
        values = json.loads(path.read_text())
        return cls(**{**values, "params": GarchParams(**values["params"])})

    def price_range(
        self,
        days: int = 1,
        coverage: float = 0.9,
        price: float | None = None,
        paths: int = 50_000,
        seed: int = 0,
    ) -> tuple[float, float]:
        """Central price range after `days` trading days, from simulated price paths."""
        if not 1 <= days <= MAX_DAYS:
            raise ValueError(f"days must be between 1 and {MAX_DAYS}")
        if not 0.5 <= coverage <= 0.99:
            raise ValueError("coverage must be between 0.5 and 0.99")
        start = self.last_price if price is None else price
        if not start > 0:
            raise ValueError("price must be above zero")
        p, rng = self.params, np.random.default_rng(seed)
        variance = np.full(paths, self.next_variance)
        total = np.zeros(paths)
        unit = np.sqrt((p.nu - 2) / p.nu)
        for _ in range(days):
            shock = np.sqrt(variance) * unit * rng.standard_t(p.nu, paths)
            total += p.mu + shock
            effect = p.alpha + p.gamma * (shock < 0)
            variance = p.omega + effect * shock**2 + p.beta * variance
        low, high = np.quantile(total, [(1 - coverage) / 2, (1 + coverage) / 2])
        return float(start * np.exp(low / 100)), float(start * np.exp(high / 100))


def range_backtest(
    prices: pd.Series, name: str, start: str, window: int, horizons: tuple[int, ...]
) -> pd.DataFrame:
    """Check how often the price ended inside the 90% range, using separate periods.

    The model is refitted every 20 trading days on earlier prices, so no two periods overlap.
    """
    first = int(prices.index.searchsorted(pd.Timestamp(start)))
    rows = []
    for today in range(first, len(prices) - max(horizons), max(horizons)):
        model = RiskModel.fit(prices.iloc[: today + 1], name, window)
        for days in horizons:
            low, high = model.price_range(days, 0.9, paths=5_000, seed=today)
            rows.append((days, prices.iloc[today + days] < low, prices.iloc[today + days] > high))
    frame = pd.DataFrame(rows, columns=["days", "below", "above"])
    table = frame.groupby("days").agg(
        periods=("below", "size"), below=("below", "mean"), above=("above", "mean")
    )
    table["inside"] = 1 - table["below"] - table["above"]
    table["p_value"] = [
        kupiec(round((1 - inside) * n), n, 0.1)
        for inside, n in zip(table["inside"], table["periods"], strict=True)
    ]
    return table.reset_index()
