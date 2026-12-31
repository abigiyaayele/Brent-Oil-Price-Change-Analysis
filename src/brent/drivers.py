"""Compare Brent with the dollar and economic activity, and show why levels mislead.

These are associations. The data contain no experiment, and oil prices also affect the dollar
and economic activity.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.api import VAR

DRIVERS = ("dollar", "us_industry", "global_activity")


def monthly_changes(
    prices: pd.Series, dollar: pd.Series, industry: pd.Series, activity: pd.Series
) -> pd.DataFrame:
    """Monthly changes in percent, or in index points for the global activity index.

    The activity index is already a deviation from trend and can be negative, so it has no
    percentage change. Unfinished months are left out.
    """
    last_full = min(s.index[-1] for s in (prices, dollar)) + pd.offsets.MonthEnd(-1)
    frame = pd.DataFrame(
        {
            "brent": 100 * np.log(prices.resample("ME").mean()).diff(),
            "dollar": 100 * np.log(dollar.resample("ME").mean()).diff(),
            "us_industry": 100 * np.log(industry.resample("ME").last()).diff(),
            "global_activity": activity.resample("ME").last().diff(),
        }
    )
    return frame.loc[:last_full].dropna()


def association_table(changes: pd.DataFrame, lags: int = 6) -> tuple[pd.DataFrame, float]:
    """Regress Brent changes on all drivers together, with autocorrelation-robust errors.

    Effects are for a one standard deviation change in each driver, so they can be compared.
    """
    drivers = changes[list(DRIVERS)]
    scaled = (drivers - drivers.mean()) / drivers.std()
    fit = sm.OLS(changes["brent"], sm.add_constant(scaled)).fit(
        cov_type="HAC", cov_kwds={"maxlags": lags}
    )
    interval = fit.conf_int()
    table = pd.DataFrame(
        {
            "driver": list(DRIVERS),
            "effect": [fit.params[d] for d in DRIVERS],
            "low": [interval.loc[d, 0] for d in DRIVERS],
            "high": [interval.loc[d, 1] for d in DRIVERS],
            "p_value": [fit.pvalues[d] for d in DRIVERS],
        }
    )
    return table, float(fit.rsquared)


def without_2020(changes: pd.DataFrame) -> pd.DataFrame:
    """Leave out the pandemic year, when every series moved at once by record amounts."""
    return changes[pd.DatetimeIndex(changes.index).year != 2020]


def prediction_table(changes: pd.DataFrame, max_lags: int = 6) -> tuple[pd.DataFrame, int]:
    """Test whether past values of each driver help to predict Brent, and the reverse."""
    model = VAR(changes[["brent", *DRIVERS]])
    lags = max(1, model.select_order(max_lags).bic)
    fit = model.fit(lags)
    rows = [
        {
            "driver": driver,
            "driver_predicts_brent_p": float(fit.test_causality("brent", driver).pvalue),
            "brent_predicts_driver_p": float(fit.test_causality(driver, "brent").pvalue),
        }
        for driver in DRIVERS
    ]
    return pd.DataFrame(rows), int(lags)


def levels_versus_changes(
    prices: pd.Series, africa: pd.DataFrame, population: pd.DataFrame
) -> pd.DataFrame:
    """Correlate yearly series twice: as levels, and as year-on-year growth.

    Only complete price years are used.
    """
    counts = prices.groupby(pd.DatetimeIndex(prices.index).year).agg(["mean", "size"])
    yearly = counts.loc[counts["size"] >= 240, "mean"]
    series = {
        "African GDP": africa.groupby("Year")["GDP (USD)"].sum(),
        "World population": population.groupby("Year")["Count"].sum(),
    }
    rows = []
    for name, values in series.items():
        both = pd.DataFrame({"brent": yearly, "other": values}).dropna()
        growth = np.log(both).diff().dropna()
        rows.append(
            {
                "series": name,
                "years": len(both),
                "level_correlation": float(both.corr().iloc[0, 1]),
                "growth_correlation": float(growth.corr().iloc[0, 1]),
            }
        )
    return pd.DataFrame(rows)
