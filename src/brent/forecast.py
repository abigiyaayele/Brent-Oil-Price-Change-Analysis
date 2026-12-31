"""Test price forecasts against the simplest one: tomorrow's price equals today's."""

import numpy as np
import pandas as pd
from scipy import stats

MODELS = ("no_change", "drift", "autoregressive", "mean_reversion")
WINDOW = 1250  # about five years of trading days
AR_LAGS = 5  # the first version of the project used ARIMA(5, 1, 0)


def _autoregressive(window: np.ndarray, horizon: int) -> float:
    """ARIMA(5, 1, 0) by least squares: the sum of forecast returns."""
    changes = np.diff(window)
    lagged = np.lib.stride_tricks.sliding_window_view(changes, AR_LAGS)[:-1]
    weights = np.linalg.lstsq(lagged, changes[AR_LAGS:], rcond=None)[0]
    history = list(changes[-AR_LAGS:])
    for _ in range(horizon):
        history.append(float(np.dot(weights, history[-AR_LAGS:])))
    return float(sum(history[AR_LAGS:]))


def _mean_reversion(window: np.ndarray, horizon: int) -> float:
    """AR(1) on the log price, which pulls the price back to its recent average."""
    centred = window - window.mean()
    slope = float(np.dot(centred[1:], centred[:-1]) / np.dot(centred[:-1], centred[:-1]))
    return float((min(slope, 1.0) ** horizon - 1) * centred[-1])


def predicted_changes(window: np.ndarray, horizon: int) -> dict[str, float]:
    """Predicted log price change over `horizon` days, from prices known today."""
    return {
        "no_change": 0.0,
        "drift": float(np.diff(window).mean() * horizon),
        "autoregressive": _autoregressive(window, horizon),
        "mean_reversion": _mean_reversion(window, horizon),
    }


def backtest(prices: pd.Series, start: str, horizons: tuple[int, ...]) -> pd.DataFrame:
    """Forecast from every trading day since `start`, using only the previous five years."""
    log_price = np.log(prices.to_numpy(float))
    first = int(prices.index.searchsorted(pd.Timestamp(start)))
    if first < WINDOW:
        raise ValueError("The backtest starts before five years of prices are available")
    rows = []
    for today in range(first, len(prices) - 1):
        window = log_price[today - WINDOW + 1 : today + 1]
        for horizon in horizons:
            if today + horizon >= len(prices):
                continue
            actual = log_price[today + horizon] - log_price[today]
            for name, value in predicted_changes(window, horizon).items():
                rows.append((prices.index[today], horizon, name, value, actual))
    return pd.DataFrame(rows, columns=["date", "horizon", "model", "predicted", "actual"])


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, horizon: int) -> float:
    """Two-sided p-value for equal accuracy, corrected for overlapping forecast periods."""
    gap = loss_a - loss_b
    n = len(gap)
    centred = gap - gap.mean()
    variance = float(np.mean(centred**2))
    for lag in range(1, horizon):
        weight = 1 - lag / horizon
        variance += 2 * weight * float(np.mean(centred[lag:] * centred[:-lag]))
    correction = (n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n
    statistic = gap.mean() / np.sqrt(variance / n) * np.sqrt(correction)
    return float(2 * stats.t.sf(abs(statistic), df=n - 1))


def score(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Error of each model, and whether it differs from the no-change forecast."""
    rows = []
    for horizon, group in forecasts.groupby("horizon"):
        errors = group.assign(e=group["predicted"] - group["actual"]).pivot(
            index="date", columns="model", values="e"
        )
        base = errors["no_change"].to_numpy() ** 2
        for name in MODELS:
            loss = errors[name].to_numpy() ** 2
            rows.append(
                {
                    "horizon": int(str(horizon)),
                    "model": name,
                    "forecasts": len(loss),
                    "rmse_percent": float(100 * np.sqrt(loss.mean())),
                    "versus_no_change": float(np.sqrt(loss.mean() / base.mean()) - 1),
                    "p_value": np.nan
                    if name == "no_change"
                    else diebold_mariano(loss, base, int(str(horizon))),
                }
            )
    return pd.DataFrame(rows)
