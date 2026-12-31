"""Measure price moves around dated events, and compare them with ordinary days."""

from pathlib import Path

import numpy as np
import pandas as pd

from brent.data import DataError

CATEGORIES = {"conflict", "opec", "sanctions", "demand", "easing"}


def load_events(path: Path) -> pd.DataFrame:
    events = pd.read_csv(path)
    required = ["date", "event", "category", "expected", "source"]
    if list(events.columns) != required:
        raise DataError(f"{path.name}: expected columns {required}")
    events["date"] = pd.to_datetime(events["date"], format="%Y-%m-%d")
    if events.isna().any().any():
        raise DataError(f"{path.name}: every field is required")
    if not set(events["category"]) <= CATEGORIES or not set(events["expected"]) <= {"up", "down"}:
        raise DataError(f"{path.name}: unknown category or expected direction")
    if not events["source"].str.startswith("https://").all():
        raise DataError(f"{path.name}: every event needs a source link")
    if events["date"].duplicated().any() or not events["date"].is_monotonic_increasing:
        raise DataError(f"{path.name}: dates must be unique and in order")
    return events


def standardised_moves(returns: pd.Series, horizon: int, volatility_days: int) -> pd.DataFrame:
    """Move from the last price before each day to `horizon` trading days after it.

    `score` divides the move by what volatility over the preceding `volatility_days` implies,
    so that events in calm and turbulent markets can be compared. It uses no later data.
    """
    days = horizon + 1
    move = returns.rolling(days).sum().shift(-horizon)
    volatility = returns.rolling(volatility_days).std().shift(1)
    return pd.DataFrame({"move": move, "score": move / (volatility * np.sqrt(days))})


def holm(p_values: np.ndarray) -> np.ndarray:
    """Holm's correction for testing several events at once."""
    order = np.argsort(p_values)
    factors = len(p_values) - np.arange(len(p_values))
    adjusted = np.empty(len(p_values))
    adjusted[order] = np.minimum(np.maximum.accumulate(p_values[order] * factors), 1.0)
    return adjusted


def ordinary_days(index: pd.Index, positions: np.ndarray, distance: int) -> np.ndarray:
    """Mark days that are more than `distance` trading days from every event."""
    away = np.ones(len(index), dtype=bool)
    for position in positions:
        away[max(0, position - distance) : position + distance + 1] = False
    return away


def run_event_study(
    returns: pd.Series, events: pd.DataFrame, horizons: tuple[int, ...], volatility_days: int
) -> pd.DataFrame:
    """Score each event against every ordinary day in the sample.

    The p-value is the share of ordinary days with an equal or larger scaled move, in either
    direction. It needs no assumption that returns are normal.
    """
    result = events.copy()
    positions = np.asarray(returns.index.searchsorted(events["date"]))
    if positions.max() + max(horizons) >= len(returns) or positions.min() <= volatility_days:
        raise DataError("An event is too close to the start or end of the price series")
    result["trading_day"] = returns.index[positions]
    away = ordinary_days(returns.index, positions, max(horizons))
    for horizon in horizons:
        moves = standardised_moves(returns, horizon, volatility_days)
        reference = moves.loc[away, "score"].dropna().abs().to_numpy()
        score = moves["score"].to_numpy()[positions]
        result[f"move_{horizon}"] = np.expm1(moves["move"].to_numpy()[positions])
        result[f"score_{horizon}"] = score
        exceed = (reference[None, :] >= np.abs(score)[:, None]).sum(axis=1)
        result[f"p_{horizon}"] = (exceed + 1) / (len(reference) + 1)
        result[f"p_holm_{horizon}"] = holm(result[f"p_{horizon}"].to_numpy())
    return result


def group_tests(
    study: pd.DataFrame,
    returns: pd.Series,
    horizon: int,
    volatility_days: int,
    distance: int,
    simulations: int,
    seed: int,
) -> pd.DataFrame:
    """Test whether each category moved prices in the expected direction on average."""
    positions = np.asarray(returns.index.get_indexer(pd.DatetimeIndex(study["trading_day"])))
    away = ordinary_days(returns.index, positions, distance)
    scores = standardised_moves(returns, horizon, volatility_days)["score"]
    reference = scores[away].dropna().to_numpy()
    rng = np.random.default_rng(seed)

    rows = []
    groups = [("all", study), *study.groupby("category")]
    for name, group in groups:
        sign = np.where(group["expected"] == "up", 1.0, -1.0)
        observed = float((sign * group[f"score_{horizon}"]).mean())
        random = rng.choice(reference, (simulations, len(group))) @ sign / len(group)
        rows.append(
            {
                "category": name,
                "events": len(group),
                "as_expected": int((sign * group[f"move_{horizon}"] > 0).sum()),
                "mean_signed_score": observed,
                "p_value": float((np.sum(random >= observed) + 1) / (simulations + 1)),
            }
        )
    return pd.DataFrame(rows)


def false_positive_rate(
    returns: pd.Series, study: pd.DataFrame, horizon: int, volatility_days: int, distance: int
) -> pd.Series:
    """Share of ordinary days that the test calls unusual at 5%, by five-year period.

    The overall rate is 5% by construction. An even spread over time shows that scaling by
    recent volatility works, and that events in one era are not judged more easily.
    """
    positions = np.asarray(returns.index.get_indexer(pd.DatetimeIndex(study["trading_day"])))
    away = ordinary_days(returns.index, positions, distance)
    score = standardised_moves(returns, horizon, volatility_days).loc[away, "score"].dropna().abs()
    flagged = score > score.quantile(0.95)
    period = pd.DatetimeIndex(score.index).year // 5 * 5
    return flagged.groupby(period).mean()
