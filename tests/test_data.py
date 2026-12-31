import io

import pandas as pd
import pytest

from brent import data


def test_original_file_reads_both_date_formats(original):
    assert original.index[0] == pd.Timestamp("1987-05-20")
    assert original[pd.Timestamp("2020-04-21")] == 9.12  # last row written as 21-Apr-20
    assert original[pd.Timestamp("2020-04-22")] == 13.77  # first row written as Apr 22, 2020
    assert original.index.is_monotonic_increasing


def test_unreadable_date_is_named(csv_file):
    with pytest.raises(data.DataError, match="someday"):
        data.load_original(csv_file("Date,Price\n20-May-87,18.63\nsomeday,18.45\n"))


def test_wrong_columns_are_rejected(csv_file):
    with pytest.raises(data.DataError, match="Date and Price"):
        data.load_original(csv_file("Day,Value\n20-May-87,18.63\n"))
    with pytest.raises(data.DataError, match="not a FRED"):
        data.load_fred(csv_file("Date,Price\n20-May-87,18.63\n"))


def test_fred_blank_days_are_dropped(csv_file):
    text = "observation_date,X\n2024-01-01,\n2024-01-02,5.5\n"
    assert data.load_fred(csv_file(text)).to_dict() == {pd.Timestamp("2024-01-02"): 5.5}


def test_fred_price_wins_and_original_fills_gaps():
    days = pd.to_datetime(["2020-03-30", "2020-03-31", "2020-04-01"])
    original = pd.Series([19.07, 19.19, 14.97], index=days)
    fred = pd.Series([19.19, 14.85], index=days[:2])
    combined = data.combine_prices(original, fred)
    assert combined["price"].tolist() == [19.19, 14.85, 14.97]
    assert combined["source"].tolist() == ["fred", "fred", "original"]


@pytest.mark.parametrize(
    ("dates", "values", "message"),
    [
        (["2024-01-02", "2024-01-02"], [1, 2], "repeated date 2024-01-02"),
        (["2024-01-03", "2024-01-02"], [1, 2], "out of order"),
        (["2024-01-05", "2024-01-06"], [1, 2], "weekend"),
        (["2024-01-02", "2024-01-03"], [1, None], "missing"),
        (["2024-01-02", "2024-01-03"], [1, -37.6], "zero"),
        (["2024-01-02", "2024-02-02"], [1, 2], "gap of 31 days"),
    ],
)
def test_validation_catches_bad_series(dates, values, message):
    series = pd.Series(values, index=pd.to_datetime(dates), dtype=float)
    with pytest.raises(data.DataError, match=message):
        data.validate_prices(series)


def test_committed_prices_are_valid_and_differences_are_known(original, fred, prices):
    data.validate_prices(prices)
    summary = data.quality_summary(original, fred)
    assert summary["different_days"] == 15
    assert summary["largest_difference"] == 4.34


def test_weekly_returns_leave_out_an_unfinished_week():
    index = pd.bdate_range("2024-01-01", "2024-01-16")  # ends on a Tuesday
    prices = pd.Series(range(10, 10 + len(index)), index=index, dtype=float)
    assert data.weekly_returns(prices).index.tolist() == [pd.Timestamp("2024-01-12")]


def test_refresh_keeps_the_old_file_when_the_download_is_wrong(tmp_path, monkeypatch):
    target = tmp_path / "fred_DCOILBRENTEU.csv"
    target.write_text("keep me")
    monkeypatch.setattr(
        data.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"<html>,busy</html>\n1,2\n")
    )
    with pytest.raises(data.DataError, match="unexpected file"):
        data.refresh(tmp_path)
    assert target.read_text() == "keep me"
