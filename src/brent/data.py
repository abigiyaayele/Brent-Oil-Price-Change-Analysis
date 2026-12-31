"""Load, combine and validate the price series."""

import io
import logging
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
FRED_SERIES = ("DCOILBRENTEU", "DTWEXBGS", "INDPRO", "IGREA")


class DataError(ValueError):
    """The input data breaks a rule that the analysis relies on."""


def load_original(path: Path) -> pd.Series:
    """Load the project's first price file, which switches date format in April 2020."""
    frame = pd.read_csv(path)
    if list(frame.columns) != ["Date", "Price"]:
        raise DataError(f"{path.name}: expected columns Date and Price, got {list(frame.columns)}")
    short = pd.to_datetime(frame["Date"], format="%d-%b-%y", errors="coerce")
    long = pd.to_datetime(frame["Date"], format="%b %d, %Y", errors="coerce")
    dates = short.fillna(long)
    if dates.isna().any():
        raise DataError(f"{path.name}: unreadable date {frame.loc[dates.isna(), 'Date'].iloc[0]!r}")
    return pd.Series(frame["Price"].to_numpy(float), index=pd.DatetimeIndex(dates), name="price")


def load_fred(path: Path) -> pd.Series:
    """Load a FRED download. Days that FRED lists without a value are dropped."""
    frame = pd.read_csv(path)
    if len(frame.columns) != 2 or frame.columns[0] != "observation_date":
        raise DataError(f"{path.name}: not a FRED series file")
    dates = pd.DatetimeIndex(pd.to_datetime(frame["observation_date"], format="%Y-%m-%d"))
    values = pd.to_numeric(frame.iloc[:, 1], errors="raise").to_numpy(float)
    return pd.Series(values, index=dates, name=str(frame.columns[1])).dropna()


def validate_prices(prices: pd.Series) -> None:
    """Raise if the daily series is not usable as a price history."""
    index = pd.DatetimeIndex(prices.index)
    problems = []
    if index.has_duplicates:
        problems.append(f"repeated date {index[index.duplicated()][0]:%Y-%m-%d}")
    if not index.is_monotonic_increasing:
        problems.append("dates out of order")
    if (index.day_of_week >= 5).any():
        problems.append(f"weekend date {index[index.day_of_week >= 5][0]:%Y-%m-%d}")
    if prices.isna().any():
        problems.append("missing prices")
    if (prices <= 0).any():
        problems.append("prices at or below zero")
    longest = index.to_series().diff().max()
    if pd.notna(longest) and longest > pd.Timedelta(days=10):
        problems.append(f"a gap of {longest.days} days")
    if problems:
        raise DataError("; ".join(problems))


def combine_prices(original: pd.Series, fred: pd.Series) -> pd.DataFrame:
    """Use the official FRED price, and the original file only on days FRED leaves blank."""
    combined = pd.DataFrame({"fred": fred, "original": original}).sort_index()
    combined["price"] = combined["fred"].fillna(combined["original"])
    combined["source"] = np.where(combined["fred"].notna(), "fred", "original")
    validate_prices(combined["price"])
    combined.index.name = "date"
    return combined[["price", "source"]]


def quality_summary(original: pd.Series, fred: pd.Series) -> dict:
    """Compare the two sources on the days they share."""
    shared = original.index.intersection(fred.index)
    gap = (original[shared] - fred[shared]).abs()
    differ = gap[gap > 0.005]
    return {
        "original_rows": len(original),
        "original_end": f"{original.index[-1]:%Y-%m-%d}",
        "fred_end": f"{fred.index[-1]:%Y-%m-%d}",
        "shared_days": len(shared),
        "different_days": len(differ),
        "different_from": f"{differ.index[0]:%Y-%m-%d}" if len(differ) else None,
        "different_to": f"{differ.index[-1]:%Y-%m-%d}" if len(differ) else None,
        "largest_difference": round(float(gap.max()), 2),
        "days_only_in_original": len(original.index.difference(fred.index)),
    }


def log_returns(prices: pd.Series) -> pd.Series:
    return np.log(prices).diff().dropna().rename("return")


def weekly_returns(prices: pd.Series) -> pd.Series:
    """Returns between the last prices of consecutive weeks, dated by the Friday.

    An unfinished last week is left out.
    """
    weekly = prices.resample("W-FRI").last().dropna()
    return log_returns(weekly[weekly.index <= prices.index[-1]])


def refresh(raw: Path) -> None:
    """Download current FRED files. A download is checked before it replaces a file."""
    for series in FRED_SERIES:
        with urllib.request.urlopen(FRED_URL.format(series=series), timeout=60) as response:
            body = response.read()
        frame = pd.read_csv(io.BytesIO(body))
        if list(frame.columns) != ["observation_date", series] or len(frame) < 100:
            raise DataError(f"FRED returned an unexpected file for {series}")
        (raw / f"fred_{series}.csv").write_bytes(body)
        log.info("Updated %s to %s", series, frame["observation_date"].iloc[-1])
