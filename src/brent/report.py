"""Write the findings report. Every number comes from the results of the same run."""

from typing import Any

import pandas as pd

from brent.risk import RiskModel

NAMES = {
    "dollar": "US dollar index",
    "us_industry": "US industrial production",
    "global_activity": "Global activity index",
    "no_change": "No change",
    "drift": "Drift",
    "autoregressive": "ARIMA(5,1,0)",
    "mean_reversion": "Mean reversion",
    "historical": "Historical simulation",
    "ewma": "Moving average (EWMA)",
    "garch": "GARCH",
    "gjr_garch": "GJR-GARCH",
    "all": "All events",
    "conflict": "Conflict",
    "opec": "OPEC decisions",
    "sanctions": "Sanctions",
    "demand": "Demand shocks",
    "easing": "Easing of the 2026 conflict",
}


def _p(value: float) -> str:
    return "under 0.001" if value < 0.001 else f"{value:.3f}"


def _table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [headers, ["---"] * len(headers), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def _day(value: Any) -> str:
    date = pd.Timestamp(value)
    return f"{date.day} {date:%b %Y}"


def build(summary: dict[str, Any], tables: dict[str, pd.DataFrame], model: RiskModel) -> str:
    info, vol, lev = summary["data"], summary["volatility"], summary["levels"]
    ev, drv = summary["events"], summary["drivers"]

    breaks = _table(
        ["Most likely week", "90% range", "Volatility after ÷ before (90% range)", "Confirmed"],
        [
            [
                _day(r.most_likely),
                f"{_day(r.range_low)} to {_day(r.range_high)}",
                f"{r.ratio:.2f} ({r.ratio_low:.2f} to {r.ratio_high:.2f})",
                "yes" if r.confirmed else "no",
            ]
            for r in tables["breaks"].itertuples()
        ],
    )
    regimes = _table(
        ["Period", "Weeks", "Yearly volatility"],
        [
            [f"{_day(r.start)} to {_day(r.end)}", str(r.weeks), f"{r.annual_volatility:.0%}"]
            for r in tables["regimes"].itertuples()
        ],
    )
    events = _table(
        ["Date", "Event", "Expected", "2-day move", "p", "p, corrected", "21-day move"],
        [
            [
                _day(r.date),
                f"[{r.event}]({r.source})",
                r.expected,
                f"{r.move_1:+.1%}",
                _p(r.p_1),
                _p(r.p_holm_1),
                f"{r.move_20:+.1%}",
            ]
            for r in tables["events"].itertuples()
        ],
    )
    groups = tables["event_groups"]
    group_rows = _table(
        ["Type", "Events", "Moved as expected", "Average scaled move", "p"],
        [
            [
                NAMES[r.category],
                str(r.events),
                f"{r.as_expected} of {r.events}",
                f"{r.mean_signed_score:+.2f}",
                _p(r.p_value),
            ]
            for r in groups[groups["horizon"] == 1].itertuples()
        ],
    )
    driver_rows = _table(
        ["Driver", "Months used", "Brent change per 1 SD (95% range)", "p"],
        [
            [
                NAMES[r.driver],
                r.sample,
                f"{r.effect:+.1f}% ({r.low:+.1f} to {r.high:+.1f})",
                _p(r.p_value),
            ]
            for r in tables["drivers"].itertuples()
        ],
    )
    prediction = _table(
        [
            "Driver",
            "Months used",
            "Past driver helps predict Brent (p)",
            "Past Brent helps predict driver (p)",
        ],
        [
            [
                NAMES[r.driver],
                r.sample,
                _p(r.driver_predicts_brent_p),
                _p(r.brent_predicts_driver_p),
            ]
            for r in tables["driver_prediction"].itertuples()
        ],
    )
    levels = _table(
        ["Yearly series", "Years", "Correlation of levels", "Correlation of growth"],
        [
            [r.series, str(r.years), f"{r.level_correlation:+.2f}", f"{r.growth_correlation:+.2f}"]
            for r in tables["levels_versus_changes"].itertuples()
        ],
    )
    forecasts = _table(
        ["Days ahead", "Model", "Typical error (RMSE)", "Against no change", "p"],
        [
            [
                str(r.horizon),
                NAMES[r.model],
                f"{r.rmse_percent:.2f}%",
                "" if r.model == "no_change" else f"{r.versus_no_change:+.1%}",
                "" if r.model == "no_change" else _p(r.p_value),
            ]
            for r in tables["forecast_scores"].itertuples()
        ],
    )
    scores = tables["risk_scores"]
    holdout = scores[scores["period"] == "holdout"]
    side = {0.01: "1% fall", 0.05: "5% fall", 0.95: "5% rise", 0.99: "1% rise"}
    risk = _table(
        ["Model", "Limit", "Target breach rate", "Actual", "p (rate is right)", "Tick loss"],
        [
            [
                NAMES[r.model],
                side[r.level],
                f"{r.expected_rate:.0%}",
                f"{r.breach_rate:.1%}",
                _p(r.rate_p_value),
                f"{r.tick_loss:.3f}",
            ]
            for r in holdout.itertuples()
        ],
    )
    ranges = _table(
        [
            "Trading days ahead",
            "Periods tested",
            "Ended inside",
            "Below",
            "Above",
            "p (90% is right)",
        ],
        [
            [
                str(r.days),
                str(r.periods),
                f"{r.inside:.1%}",
                f"{r.below:.1%}",
                f"{r.above:.1%}",
                _p(r.p_value),
            ]
            for r in tables["range_scores"].itertuples()
        ],
    )
    day, month = model.price_range(1), model.price_range(20)
    level_result = (
        "no better than chance. The price has clearly been higher and lower, but this method "
        "cannot show that it moved between fixed levels"
        if lev["p_value"] >= 0.05
        else "better than chance alone would explain"
    )
    rates = [100 * v for v in ev["false_positives"].values()]

    return f"""# Findings

Generated by `make pipeline` from {info["days"]:,} daily prices, {_day(info["start"])} to
{_day(info["end"])}. Do not edit this file by hand.

## 1. Data

- The original file and FRED share {info["shared_days"]:,} days. They differ on
  {info["different_days"]}, all between {_day(info["different_from"])} and
  {_day(info["different_to"])}, by up to ${info["largest_difference"]:.2f}. The FRED price is used.
- FRED has no price on {info["days_only_in_original"]} days that the original file covers. Those
  prices are kept and marked `original`. They could not be checked against a second source.

## 2. When did the market change?

### Volatility

![Price and volatility periods](figures/price_and_regimes.png)

The search found {vol["breaks"]} changes in weekly volatility. A second model, which allows for
extreme single weeks, confirmed {vol["confirmed"]} of them: the 90% range for the volatility ratio
excludes 1.

{breaks}

![Dating of each break](figures/break_dates.png)

{regimes}

**Check:** if volatility only rose and faded in the usual way, with no lasting change (one GARCH
model), the search would still find a median of {vol["clustering_median"]:.0f} breaks, and
{vol["breaks"]} or more in {vol["clustering_share_as_many"]:.0%} of simulations. The changes in
volatility are real, but they may be temporary bursts and not permanent new regimes.

**Check:** using FRED prices alone gives breaks at
{", ".join(_day(d) for d in vol["breaks_fred_only"])}.

### Price level

![Random walk comparison](figures/level_check.png)

Splitting the monthly price into levels finds {lev["breaks"]} breaks that explain
{lev["explained"]:.0%} of its movement. Random walks with no breaks give a median of
{lev["random_walk_median"]:.0%} (p = {lev["p_value"]:.2f}). The result is {level_result}.

## 3. Did events move the price?

![Event moves](figures/event_moves.png)

Each two-day move is divided by recent volatility and compared with every day that is not near an
event. {ev["individually_clear"]} of {ev["count"]} events stand out after correcting for testing
{ev["count"]} at once.

{events}

{group_rows}

The events were chosen because they are well known, partly for moving prices. The group results
therefore describe these events, and overstate the effect of a typical one. On ordinary days the
test flags {min(rates):.0f}% to {max(rates):.0f}% of days in each five-year period, against a target
of 5%.

## 4. What moves with Brent?

Monthly changes, {drv["start"]} to {drv["end"]} ({drv["months"]} months). Together the three drivers
account for {drv["r_squared"]:.0%} of the variation. Leaving out 2020 lowers that to
{drv["r_squared_without_2020"]:.0%}. These are associations, not causes.

{driver_rows}

{prediction}

Prices are monthly averages, which can create some apparent predictability by themselves.

{levels}

## 5. Can the price be forecast?

Forecasts made every trading day since 2007, using only earlier prices. A negative number in
"against no change" means a smaller error.

{forecasts}

## 6. How far could the price move?

{NAMES[summary["risk"]["chosen"]]} had the lowest loss on 2007 to 2019. The choice used only those
years. The results below are for 2020 to {pd.Timestamp(info["end"]).year}.

![Risk limits](figures/risk_limits.png)

{risk}

90% price ranges, tested on separate periods since 2007:

{ranges}

From {model.last_price:.2f} dollars on {_day(model.as_of)}, the 90% range is {day[0]:.2f} to
{day[1]:.2f} after one trading day, and {month[0]:.2f} to {month[1]:.2f} after 20.
"""
