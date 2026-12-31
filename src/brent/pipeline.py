"""Run every step in order and write the results, charts and report."""

import json
import logging
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from brent import bayes, breaks, data, drivers, event_study, figures, forecast, report, risk
from brent.config import SEED, Paths, Settings

log = logging.getLogger(__name__)


def load_prices(paths: Paths) -> tuple[pd.DataFrame, dict[str, Any]]:
    original = data.load_original(paths.raw / "brent_eia_original.csv")
    fred = data.load_fred(paths.raw / "fred_DCOILBRENTEU.csv")
    return data.combine_prices(original, fred), data.quality_summary(original, fred)


def date_breaks(
    weekly: pd.Series, positions: list[int], settings: Settings
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Date each detected break, using the weeks between its neighbours."""
    edges = [0, *positions, len(weekly)]
    rows, probabilities = [], []
    for i, position in enumerate(positions, start=1):
        start = max(edges[i - 1], position - settings.bayes_window_weeks)
        end = min(edges[i + 1], position + settings.bayes_window_weeks)
        posterior = bayes.date_break(
            weekly.iloc[start:end],
            settings.bayes_draws,
            settings.bayes_tune,
            settings.bayes_chains,
            SEED + i,
        )
        if posterior.max_rhat > 1.02 or posterior.divergences:
            log.warning("Break %s: the sampler did not converge cleanly", weekly.index[position])
        low, high = posterior.date_range()
        ratio, ratio_low, ratio_high = posterior.ratio_interval()
        detected = weekly.index[position]
        rows.append(
            {
                "detected": detected,
                "most_likely": posterior.most_likely,
                "range_low": low,
                "range_high": high,
                "ratio": ratio,
                "ratio_low": ratio_low,
                "ratio_high": ratio_high,
                "confirmed": ratio_low > 1 or ratio_high < 1,
                "max_rhat": posterior.max_rhat,
                "divergences": posterior.divergences,
            }
        )
        kept = posterior.week_probability[posterior.week_probability > 1e-4]
        probabilities.append(
            pd.DataFrame({"detected": detected, "week": kept.index, "probability": kept.values})
        )
    if not rows:
        raise data.DataError("No volatility break was detected, so there is nothing to date")
    return pd.DataFrame(rows), pd.concat(probabilities, ignore_index=True)


def run(paths: Paths | None = None, settings: Settings | None = None) -> dict[str, Any]:
    paths, settings = paths or Paths(), settings or Settings()
    for folder in (paths.processed, paths.results, paths.figures):
        folder.mkdir(parents=True, exist_ok=True)
    tables: dict[str, pd.DataFrame] = {}

    log.info("Prices: load, validate and combine")
    prices_table, quality = load_prices(paths)
    prices = prices_table["price"]
    prices_table.to_csv(paths.processed / "prices.csv")
    returns, weekly = data.log_returns(prices), data.weekly_returns(prices)

    log.info("Volatility periods")
    find: Callable[..., breaks.VolatilityBreaks] = breaks.volatility_regimes
    options = (
        settings.min_regime_weeks,
        settings.penalty_simulations,
        settings.false_alarm_rate,
    )
    found = find(weekly, *options, settings.garch_simulations, SEED)
    fred_only = prices[prices_table["source"] == "fred"]
    check = find(data.weekly_returns(fred_only), *options, 1, SEED)
    tables["regimes"] = found.regimes
    tables["breaks"], tables["break_probabilities"] = date_breaks(weekly, found.positions, settings)

    log.info("Price levels against random walks")
    levels = breaks.level_breaks(
        prices,
        settings.min_level_months,
        settings.max_level_breaks,
        settings.walk_simulations,
        SEED,
    )
    tables["levels"] = levels.segments

    log.info("Event study")
    events = event_study.load_events(paths.events)
    study = event_study.run_event_study(
        returns, events, settings.horizons, settings.volatility_days
    )
    tables["events"] = study
    distance = max(settings.horizons)
    tables["event_groups"] = pd.concat(
        [
            event_study.group_tests(
                study,
                returns,
                horizon,
                settings.volatility_days,
                distance,
                settings.group_simulations,
                SEED,
            ).assign(horizon=horizon)
            for horizon in settings.horizons
        ],
        ignore_index=True,
    )
    false_positives = event_study.false_positive_rate(
        returns, study, settings.primary_horizon, settings.volatility_days, distance
    )

    log.info("Drivers")
    changes = drivers.monthly_changes(
        prices,
        *(
            data.load_fred(paths.raw / f"fred_{name}.csv")
            for name in ("DTWEXBGS", "INDPRO", "IGREA")
        ),
    )
    all_months, r_squared = drivers.association_table(changes)
    calm_months, calm_r_squared = drivers.association_table(drivers.without_2020(changes))
    tables["drivers"] = pd.concat(
        [all_months.assign(sample="all months"), calm_months.assign(sample="without 2020")],
        ignore_index=True,
    )
    before_2020 = changes[changes.index < "2020-01-01"]
    prediction, lags = drivers.prediction_table(changes)
    earlier, _ = drivers.prediction_table(before_2020)
    tables["driver_prediction"] = pd.concat(
        [prediction.assign(sample="all months"), earlier.assign(sample="before 2020")],
        ignore_index=True,
    )
    tables["levels_versus_changes"] = drivers.levels_versus_changes(
        prices,
        pd.read_csv(paths.raw / "africa_gdp.csv"),
        pd.read_csv(paths.raw / "population_by_country.csv"),
    )

    log.info("Price forecasts")
    tables["forecast_scores"] = forecast.score(
        forecast.backtest(prices, settings.backtest_start, settings.horizons)
    )

    log.info("Risk limits")
    limits = risk.backtest(
        returns, settings.backtest_start, settings.risk_window_days, settings.risk_refit_days
    )
    holdout = limits.index >= settings.risk_holdout_start
    selection, final = risk.score(limits[~holdout]), risk.score(limits[holdout])
    chosen = risk.choose_model(selection)
    tables["risk_scores"] = pd.concat(
        [selection.assign(period="selection"), final.assign(period="holdout")], ignore_index=True
    )
    saved = chosen if chosen in ("garch", "gjr_garch") else "garch"
    tables["range_scores"] = risk.range_backtest(
        prices, saved, settings.backtest_start, settings.risk_window_days, settings.horizons
    )
    model = risk.RiskModel.fit(prices, saved, settings.risk_window_days)
    model.save(paths.results / "risk_model.json")

    summary: dict[str, Any] = {
        "data": {
            **quality,
            "days": len(prices),
            "start": f"{prices.index[0]:%Y-%m-%d}",
            "end": f"{prices.index[-1]:%Y-%m-%d}",
        },
        "volatility": {
            "breaks": len(found.positions),
            "confirmed": int(tables["breaks"]["confirmed"].sum()),
            "penalty": found.penalty,
            "clustering_median": float(np.median(found.clustering_counts)),
            "clustering_share_as_many": float(
                np.mean(found.clustering_counts >= len(found.positions))
            ),
            "breaks_fred_only": [f"{d:%Y-%m-%d}" for d in check.regimes["start"].iloc[1:]],
        },
        "levels": {
            "breaks": len(levels.segments) - 1,
            "explained": levels.explained,
            "random_walk_median": float(np.median(levels.random_walk_explained)),
            "p_value": levels.p_value,
        },
        "events": {
            "count": len(study),
            "individually_clear": int((study["p_holm_1"] < 0.05).sum()),
            "false_positives": {str(k): float(v) for k, v in false_positives.items()},
        },
        "drivers": {
            "months": len(changes),
            "start": f"{changes.index[0]:%Y-%m}",
            "end": f"{changes.index[-1]:%Y-%m}",
            "r_squared": r_squared,
            "r_squared_without_2020": calm_r_squared,
            "prediction_lags": lags,
        },
        "risk": {"chosen": chosen, "saved": saved},
    }
    for name, table in tables.items():
        table.to_csv(
            paths.results / f"{name}.csv", index=False, float_format="%.6g", date_format="%Y-%m-%d"
        )
    (paths.results / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    log.info("Charts and report")
    out = paths.figures
    figures.price_and_regimes(prices, tables["regimes"], out / "price_and_regimes.png")
    figures.level_check(levels.explained, levels.random_walk_explained, out / "level_check.png")
    figures.break_dates(tables["break_probabilities"], tables["breaks"], out / "break_dates.png")
    figures.event_moves(study, out / "event_moves.png")
    figures.risk_limits(limits, chosen, settings.risk_holdout_start, out / "risk_limits.png")
    (paths.reports / "findings.md").write_text(report.build(summary, tables, model))
    return summary
