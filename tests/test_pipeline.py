import json
import shutil

import pandas as pd
import pytest

from brent import cli
from brent.config import Paths, Settings
from brent.pipeline import run

FAST = Settings(
    penalty_simulations=40, garch_simulations=5, walk_simulations=40, bayes_draws=200,
    bayes_tune=300, bayes_chains=2, group_simulations=500, backtest_start="2018-01-01",
    risk_refit_days=250,
)  # fmt: skip


@pytest.mark.slow
def test_pipeline_runs_from_raw_files_to_report(tmp_path, paths):
    shutil.copytree(paths.raw, tmp_path / "data" / "raw")
    shutil.copytree(paths.root / "configs", tmp_path / "configs")
    summary = run(Paths(tmp_path), FAST)

    report = (tmp_path / "reports" / "findings.md").read_text()
    assert "nan" not in report.lower().replace("financ", "")
    for figure in ("price_and_regimes", "level_check", "break_dates", "event_moves", "risk_limits"):
        assert f"figures/{figure}.png" in report
        assert (tmp_path / "reports" / "figures" / f"{figure}.png").stat().st_size > 10_000

    events = pd.read_csv(tmp_path / "reports" / "results" / "events.csv")
    assert len(events) == summary["events"]["count"]
    assert (events["p_holm_1"] >= events["p_1"]).all()
    # The largest shocks must be found even with few simulations
    regimes = pd.read_csv(tmp_path / "reports" / "results" / "regimes.csv")
    assert {"1990", "2008", "2020", "2026"} <= set(regimes["start"].str[:4])


def test_range_command(capsys):
    assert cli.main(["range", "--days", "5", "--price", "80"]) == 0
    assert "From 80.00, 90% range after 5 trading day(s)" in capsys.readouterr().out


def test_range_command_explains_bad_input(capsys):
    assert cli.main(["range", "--days", "90"]) == 1
    assert "between 1 and 20" in capsys.readouterr().err


def test_saved_summary_describes_the_committed_data(paths, prices):
    summary = json.loads((paths.results / "summary.json").read_text())
    assert summary["data"]["days"] == len(prices)
