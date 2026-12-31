from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from brent import data
from brent.config import Paths


@pytest.fixture(scope="session")
def paths() -> Paths:
    return Paths()


@pytest.fixture(scope="session")
def original(paths: Paths) -> pd.Series:
    return data.load_original(paths.raw / "brent_eia_original.csv")


@pytest.fixture(scope="session")
def fred(paths: Paths) -> pd.Series:
    return data.load_fred(paths.raw / "fred_DCOILBRENTEU.csv")


@pytest.fixture(scope="session")
def prices(original: pd.Series, fred: pd.Series) -> pd.Series:
    return data.combine_prices(original, fred)["price"]


@pytest.fixture
def random_prices() -> pd.Series:
    """A random walk: no trend, no breaks, constant volatility."""
    rng = np.random.default_rng(1)
    index = pd.bdate_range("2000-01-03", periods=2500)
    return pd.Series(50 * np.exp(np.cumsum(rng.normal(0, 0.02, 2500))), index=index)


@pytest.fixture
def csv_file(tmp_path: Path):
    def write(text: str) -> Path:
        path = tmp_path / "file.csv"
        path.write_text(text)
        return path

    return write
