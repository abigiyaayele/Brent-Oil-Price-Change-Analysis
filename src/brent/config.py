"""Paths and analysis settings. Every choice that affects a result is set here."""

from dataclasses import dataclass
from pathlib import Path

SEED = 20240703


@dataclass(frozen=True)
class Paths:
    root: Path = Path(__file__).resolve().parents[2]

    @property
    def raw(self) -> Path:
        return self.root / "data" / "raw"

    @property
    def processed(self) -> Path:
        return self.root / "data" / "processed"

    @property
    def events(self) -> Path:
        return self.root / "configs" / "events.csv"

    @property
    def reports(self) -> Path:
        return self.root / "reports"

    @property
    def results(self) -> Path:
        return self.reports / "results"

    @property
    def figures(self) -> Path:
        return self.reports / "figures"


@dataclass(frozen=True)
class Settings:
    # Volatility regimes, on weekly returns
    min_regime_weeks: int = 26
    penalty_simulations: int = 300
    false_alarm_rate: float = 0.05
    garch_simulations: int = 200

    # Price-level breaks, on monthly average log prices
    min_level_months: int = 24
    max_level_breaks: int = 10
    walk_simulations: int = 500

    # Bayesian dating of each volatility break
    bayes_window_weeks: int = 104
    bayes_draws: int = 1000
    bayes_tune: int = 1000
    bayes_chains: int = 4

    # Event study
    volatility_days: int = 120
    primary_horizon: int = 1
    horizons: tuple[int, ...] = (1, 5, 20)
    group_simulations: int = 10_000

    # Forecast and risk backtests
    backtest_start: str = "2007-01-01"
    risk_holdout_start: str = "2020-01-01"
    risk_window_days: int = 1500
    risk_refit_days: int = 20
