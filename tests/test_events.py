import numpy as np
import pandas as pd
import pytest

from brent import data, event_study


def test_event_list_is_valid_and_wti_is_not_called_brent(paths):
    events = event_study.load_events(paths.events)
    assert len(events) == 28
    # The first version listed "Brent Crude Futures Turn Negative" for a WTI event
    assert not events["event"].str.contains("negative", case=False).any()


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ("2020-01-01,A,war,up,https://x.org", "category"),
        ("2020-01-01,A,conflict,sideways,https://x.org", "direction"),
        ("2020-01-01,A,conflict,up,somewhere", "source link"),
        ("2020-01-01,A,conflict,up,", "required"),
    ],
)
def test_bad_event_rows_are_rejected(csv_file, row, message):
    with pytest.raises(data.DataError, match=message):
        event_study.load_events(csv_file(f"date,event,category,expected,source\n{row}\n"))


def make_events(dates, expected="up"):
    return pd.DataFrame(
        {
            "date": pd.to_datetime(dates),
            "event": "e",
            "category": "conflict",
            "expected": expected,
            "source": "https://x.org",
        }
    )


def test_weekend_event_uses_monday_and_the_friday_price(random_prices):
    """The first version looked up row numbers, and the calendar day before, and found nothing."""
    monday = pd.Timestamp("2005-06-06")
    prices = random_prices.copy()
    prices[monday:] *= 1.5
    study = event_study.run_event_study(
        data.log_returns(prices), make_events(["2005-06-04"]), (0, 1), 120
    )
    assert study["trading_day"].iloc[0] == monday
    expected = prices[monday] / prices[pd.Timestamp("2005-06-03")] - 1
    assert study["move_0"].iloc[0] == pytest.approx(expected)
    assert study["p_0"].iloc[0] < 0.01


def test_scaling_uses_only_earlier_days(random_prices):
    returns = data.log_returns(random_prices)
    changed = returns.copy()
    changed.iloc[1000:] *= 10
    before = event_study.standardised_moves(returns, 1, 120)["score"].iloc[1000]
    after = event_study.standardised_moves(changed, 1, 120)["score"].iloc[1000]
    assert after == pytest.approx(10 * before)


def test_event_near_the_end_of_the_data_is_rejected(random_prices):
    last = f"{random_prices.index[-3]:%Y-%m-%d}"
    with pytest.raises(data.DataError, match="too close"):
        event_study.run_event_study(data.log_returns(random_prices), make_events([last]), (5,), 120)


def test_holm_matches_a_worked_example():
    np.testing.assert_allclose(
        event_study.holm(np.array([0.01, 0.04, 0.03, 0.005])), [0.03, 0.06, 0.06, 0.02]
    )


def test_group_test_finds_nothing_at_random_dates(random_prices):
    returns = data.log_returns(random_prices)
    dates = [f"{d:%Y-%m-%d}" for d in returns.index[200:2300:150]]
    study = event_study.run_event_study(returns, make_events(dates), (1,), 120)
    groups = event_study.group_tests(study, returns, 1, 120, 5, 2000, seed=0)
    assert groups["p_value"].between(0.01, 0.99).all()
