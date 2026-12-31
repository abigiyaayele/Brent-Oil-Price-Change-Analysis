import json

import numpy as np
import pandas as pd
import pytest
from arch import arch_model
from statsmodels.tsa.arima.model import ARIMA

from brent import data, drivers, forecast, risk


def test_forecasts_cannot_see_the_future(random_prices):
    """The first version scored a forecast against days the model was trained on."""
    changed = random_prices.copy()
    cut = changed.index[2000]
    changed[changed.index > cut] *= 3
    start = f"{random_prices.index[1990]:%Y-%m-%d}"
    a = forecast.backtest(random_prices, start, (1, 5))
    b = forecast.backtest(changed, start, (1, 5))
    known = a["date"] <= cut
    pd.testing.assert_series_equal(a.loc[known, "predicted"], b.loc[known, "predicted"])


def test_autoregressive_forecast_agrees_with_statsmodels(random_prices):
    window = np.log(random_prices.to_numpy()[:1250])
    ours = forecast.predicted_changes(window, 5)["autoregressive"]
    theirs = ARIMA(window, order=(5, 1, 0)).fit().forecast(5)[-1] - window[-1]
    assert ours == pytest.approx(theirs, abs=2e-4)


def test_diebold_mariano_separates_equal_from_worse():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(2, 2000)) ** 2
    assert forecast.diebold_mariano(a, b, 1) > 0.05
    assert forecast.diebold_mariano(a + 0.5, b, 1) < 0.001


def test_no_model_is_reported_better_on_a_random_walk(random_prices):
    start = f"{random_prices.index[1300]:%Y-%m-%d}"
    scores = forecast.score(forecast.backtest(random_prices, start, (1,)))
    better = (scores["versus_no_change"] < 0) & (scores["p_value"] < 0.05)
    assert not better.any()


def test_variance_filter_matches_the_arch_package():
    rng = np.random.default_rng(2)
    x = rng.standard_t(6, 1500)
    fit = arch_model(x, mean="constant", vol="garch", p=1, o=1, q=1, dist="t").fit(disp="off")
    params = risk.fit_garch(x, asymmetric=True)
    expected = fit.forecast(horizon=1).variance.iloc[-1, 0]
    assert params.variances(x, x.var())[-1] == pytest.approx(expected, rel=1e-3)


def test_risk_limits_use_only_earlier_returns(random_prices):
    returns = data.log_returns(random_prices)
    changed = returns.copy()
    changed.iloc[2300:] *= 5
    start = f"{returns.index[2280]:%Y-%m-%d}"
    a, b = (risk.backtest(r, start, 1500, 20) for r in (returns, changed))
    pd.testing.assert_frame_equal(a.iloc[:20], b.iloc[:20])
    # The limit for the first changed day was set the evening before
    pd.testing.assert_series_equal(a[list(risk.MODELS)].iloc[20], b[list(risk.MODELS)].iloc[20])


def test_breach_tests():
    assert risk.kupiec(50, 1000, 0.05) == pytest.approx(1)
    assert risk.kupiec(90, 1000, 0.05) < 0.001
    clustered = np.zeros(1000, dtype=int)
    clustered[100:150] = 1
    assert risk.independence(clustered) < 0.001
    assert np.isnan(risk.independence(np.zeros(100, dtype=int)))


@pytest.fixture(scope="module")
def model(prices):
    return risk.RiskModel.fit(prices, "gjr_garch", 1500)


def test_saved_model_gives_the_same_range(model, tmp_path):
    model.save(tmp_path / "m.json")
    loaded = risk.RiskModel.load(tmp_path / "m.json")
    assert loaded == model
    assert loaded.price_range(5) == model.price_range(5)


def test_price_ranges_behave(model):
    low, high = model.price_range(1)
    assert low < model.last_price < high
    wide_low, wide_high = model.price_range(20)
    assert wide_low < low and wide_high > high
    doubled = model.price_range(1, price=2 * model.last_price)
    assert doubled == pytest.approx((2 * low, 2 * high))


@pytest.mark.parametrize("bad", [{"days": 0}, {"days": 21}, {"coverage": 1.0}, {"price": -5.0}])
def test_bad_range_requests_are_rejected(model, bad):
    with pytest.raises(ValueError):
        model.price_range(**bad)


def test_driver_months_are_complete_and_aligned(prices, paths):
    series = [data.load_fred(paths.raw / f"fred_{n}.csv") for n in ("DTWEXBGS", "INDPRO", "IGREA")]
    changes = drivers.monthly_changes(prices, *series)
    assert not changes.isna().any().any()
    last = min(prices.index[-1], series[0].index[-1])
    assert changes.index[-1] < last.to_period("M").to_timestamp()
    january = prices["2015-01"].mean() / prices["2014-12"].mean()
    assert changes.loc["2015-01-31", "brent"] == pytest.approx(100 * np.log(january))


def test_partial_price_years_are_left_out(prices):
    years = pd.DataFrame({"Year": [1987, 1988, 1989, 1990], "GDP (USD)": [1.0, 2, 3, 4]})
    people = years.rename(columns={"GDP (USD)": "Count"})
    table = drivers.levels_versus_changes(prices, years, people)
    assert table["years"].tolist() == [3, 3]  # 1987 starts in May


def test_saved_results_match_the_saved_model(paths):
    saved = json.loads((paths.results / "risk_model.json").read_text())
    summary = json.loads((paths.results / "summary.json").read_text())
    assert saved["as_of"] == summary["data"]["end"]
    assert saved["name"] == summary["risk"]["saved"]
