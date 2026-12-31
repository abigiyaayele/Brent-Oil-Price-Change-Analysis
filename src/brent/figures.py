"""Static charts for the report."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

BLUE, ORANGE = "#257de0", "#f47230"
SHADES = ["#cce3fd", "#9dc8f7", "#6aabf1"]
INK, MUTED, GRID, NEUTRAL = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": NEUTRAL,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "axes.axisbelow": True,
        "axes.titlelocation": "left",
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "legend.frameon": False,
    }
)


def _save(figure: Figure, path: Path) -> None:
    figure.savefig(path, dpi=160, bbox_inches="tight", metadata={"Software": None})
    plt.close(figure)


def volatility_band(value: float) -> int:
    """Shade index: calm (under 30% a year), elevated, or extreme (60% and over)."""
    return 0 if value < 0.30 else 1 if value < 0.60 else 2


def price_and_regimes(prices: pd.Series, regimes: pd.DataFrame, path: Path) -> None:
    figure, (top, bottom) = plt.subplots(
        2, 1, figsize=(10, 6), sharex=True, height_ratios=[2, 1], layout="constrained"
    )
    top.plot(prices.index, prices, color=BLUE, linewidth=1)
    top.set_title("Brent crude price")
    top.set_ylabel("US dollars a barrel")
    top.set_ylim(0)
    for row in regimes.itertuples():
        start, end, level = pd.Timestamp(row.start), pd.Timestamp(row.end), row.annual_volatility
        bottom.fill_between([start, end], 0, 100 * level, color=SHADES[volatility_band(level)])
        if level >= 0.60:
            middle = start + (end - start) / 2
            bottom.annotate(
                f"{100 * level:.0f}%",
                (middle, 100 * level),
                ha="center",
                va="bottom",
                color=INK,
                fontsize=9,
            )
    bottom.set_title("Yearly volatility in each detected period")
    bottom.set_ylabel("Percent")
    bottom.set_ylim(0, 125)
    bottom.set_xlim(prices.index[0], prices.index[-1])
    _save(figure, path)


def level_check(observed: float, simulated: np.ndarray, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(8, 3.6), layout="constrained")
    axis.hist(100 * simulated, bins=30, color=SHADES[1], edgecolor="white")
    axis.axvline(100 * observed, color=ORANGE, linewidth=2)
    axis.annotate(
        "Brent",
        (100 * observed, axis.get_ylim()[1] * 0.95),
        xytext=(-6, 0),
        textcoords="offset points",
        ha="right",
        va="top",
        color=INK,
    )
    axis.set_title("Do price 'levels' describe Brent better than random prices?")
    axis.set_xlabel("Share of price movement explained by detected levels (%)")
    axis.set_ylabel("Simulated price histories")
    _save(figure, path)


def break_dates(probabilities: pd.DataFrame, breaks: pd.DataFrame, path: Path) -> None:
    columns = 2
    rows = int(np.ceil(len(breaks) / columns))
    figure, axes = plt.subplots(
        rows, columns, figsize=(10, 1.9 * rows), layout="constrained", squeeze=False
    )
    flat: list[Axes] = list(axes.ravel())
    for axis, row in zip(flat, breaks.itertuples(), strict=False):
        part = probabilities[probabilities["detected"] == row.detected]
        low, high = pd.Timestamp(row.range_low), pd.Timestamp(row.range_high)
        pad = max(pd.Timedelta(weeks=12), (high - low) / 5)
        axis.bar(part["week"], 100 * part["probability"], width=6, color=BLUE)
        axis.set_xlim(low - pad, high + pad)
        axis.set_title(
            f"{row.most_likely:%d %b %Y}: {low:%d %b %Y} to {high:%d %b %Y}",
            fontsize=9.5,
            fontweight="normal",
        )
        axis.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=6))
        axis.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        axis.set_ylabel("Probability (%)", fontsize=8)
    for axis in flat[len(breaks) :]:
        axis.remove()
    figure.suptitle(
        "How precisely each volatility change can be dated (90% range)",
        x=0.01,
        ha="left",
        fontweight="bold",
        fontsize=12,
    )
    _save(figure, path)


def event_moves(study: pd.DataFrame, path: Path) -> None:
    data = study.sort_values("score_1").reset_index(drop=True)
    figure, axis = plt.subplots(figsize=(10, 8.5), layout="constrained")
    clear = data["p_holm_1"] < 0.05
    axis.axvspan(-2, 2, color="#f4f4f4", zorder=0)
    axis.axvline(0, color=NEUTRAL, linewidth=1)
    axis.scatter(
        data.loc[~clear, "score_1"],
        data.index[~clear],
        s=55,
        color=NEUTRAL,
        label=f"Could be an ordinary day, after correcting for {len(data)} tests",
    )
    axis.scatter(
        data.loc[clear, "score_1"],
        data.index[clear],
        s=65,
        color=ORANGE,
        label="Unusual after correction",
    )
    for row in data[clear].itertuples():
        side = 1 if row.score_1 > 0 else -1
        axis.annotate(
            f"{100 * row.move_1:+.0f}%",
            (row.score_1, row.Index),
            color=INK,
            xytext=(-10 * side, 0),
            textcoords="offset points",
            va="center",
            ha="right" if side > 0 else "left",
            fontsize=9,
        )
    axis.set_yticks(data.index, [f"{r.event} ({r.date:%b %Y})" for r in data.itertuples()])
    axis.grid(axis="y", visible=False)
    axis.set_xlabel("Two-day price move, in multiples of normal recent volatility")
    axis.set_title(f"{clear.sum()} of {len(data)} events moved Brent more than ordinary days do")
    axis.legend(loc="lower right")
    _save(figure, path)


def risk_limits(limits: pd.DataFrame, model: str, start: str, path: Path) -> None:
    part = limits[limits.index >= start]
    low, high = part[model, 0.05], part[model, 0.95]
    actual = part["actual", ""]
    outside = (actual < low) | (actual > high)
    figure, axis = plt.subplots(figsize=(10, 4), layout="constrained")
    axis.fill_between(part.index, low, high, color=SHADES[0], label="90% range set the day before")
    axis.scatter(part.index[~outside], actual[~outside], s=3, color=BLUE, label="Daily move")
    axis.scatter(
        part.index[outside], actual[outside], s=10, color=ORANGE, label="Outside the range"
    )
    axis.set_ylabel("Daily move (%)")
    axis.set_title("Daily limits widen as the market becomes more volatile")
    axis.legend(loc="lower right", ncols=3)
    _save(figure, path)
