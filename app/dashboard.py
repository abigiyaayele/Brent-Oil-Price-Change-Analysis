"""Interactive view of the saved analysis. Run `make pipeline` first to refresh the results."""

import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from brent.config import Paths
from brent.figures import volatility_band
from brent.pipeline import load_prices
from brent.risk import MAX_DAYS, RiskModel

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9c9c9c"
BANDS = [
    ("Calm (under 30%)", "rgba(37,125,224,0.05)"),
    ("Elevated (30% to 60%)", "rgba(37,125,224,0.16)"),
    ("Extreme (60% and over)", "rgba(37,125,224,0.40)"),
]
TYPES = {
    "conflict": "Conflict",
    "opec": "OPEC decision",
    "sanctions": "Sanctions",
    "demand": "Demand shock",
    "easing": "Easing",
}
PATHS = Paths()


@st.cache_data
def read(name: str, dates: tuple[str, ...] = ()) -> pd.DataFrame:
    return pd.read_csv(PATHS.results / f"{name}.csv", parse_dates=list(dates))


@st.cache_data
def read_prices() -> pd.Series:
    return load_prices(PATHS)[0]["price"]


def layout(figure: go.Figure, height: int = 420) -> None:
    figure.update_layout(
        height=height,
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.1},
        yaxis_title="US dollars a barrel",
    )
    st.plotly_chart(figure, width="stretch")


def market(prices: pd.Series) -> None:
    regimes = read("regimes", ("start", "end"))
    first, last = prices.index[0].year, prices.index[-1].year
    years = st.slider("Years", first, last, (first, last))
    shown = prices[str(years[0]) : str(years[1])]

    figure = go.Figure(go.Scatter(x=shown.index, y=shown, name="Brent", line_color=BLUE))
    figure.update_traces(hovertemplate="$%{y:.2f}", showlegend=False)
    for row in regimes.itertuples():
        if row.end >= shown.index[0] and row.start <= shown.index[-1]:
            figure.add_vrect(
                x0=max(row.start, shown.index[0]),
                x1=min(row.end, shown.index[-1]),
                fillcolor=BANDS[volatility_band(row.annual_volatility)][1],
                line_width=0,
                layer="below",
            )
    for label, colour in BANDS:
        marker = {"color": colour, "symbol": "square", "size": 14}
        figure.add_scatter(x=[None], y=[None], mode="markers", marker=marker, name=label)
    layout(figure)
    st.caption(
        "Shading shows yearly volatility in each detected period. The periods may be temporary "
        "bursts: ordinary volatility clustering can also produce breaks like these."
    )
    st.dataframe(
        regimes.assign(annual_volatility=100 * regimes["annual_volatility"]),
        hide_index=True,
        width="stretch",
        column_config={
            "start": st.column_config.DateColumn("Start"),
            "end": st.column_config.DateColumn("End"),
            "weeks": "Weeks",
            "annual_volatility": st.column_config.NumberColumn(
                "Yearly volatility", format="%.0f%%"
            ),
        },
    )


def events(prices: pd.Series) -> None:
    study = read("events", ("date", "trading_day")).sort_values("date", ascending=False)
    kinds = st.multiselect("Type of event", list(TYPES), format_func=TYPES.__getitem__)
    shown = study[study["category"].isin(kinds)] if kinds else study
    labels = {i: f"{row.date:%d %b %Y}: {row.event}" for i, row in shown.iterrows()}
    row = shown.loc[st.selectbox("Event", list(labels), format_func=labels.__getitem__)]

    position = prices.index.get_loc(row["trading_day"])
    window = prices.iloc[position - 30 : position + 31]
    figure = go.Figure(go.Scatter(x=window.index, y=window, name="Brent", line_color=BLUE))
    figure.update_traces(hovertemplate="$%{y:.2f}", showlegend=False)
    figure.add_vline(x=row["trading_day"], line_color=ORANGE, line_dash="dash")
    layout(figure, 340)

    columns = st.columns(3)
    columns[0].metric("Two-day move", f"{row['move_1']:+.1%}")
    columns[1].metric("21-day move", f"{row['move_20']:+.1%}")
    unusual = row["p_holm_1"] < 0.05
    columns[2].metric("Unusual?", "Yes" if unusual else "Not clearly")
    st.markdown(
        f"{row['p_1']:.1%} of ordinary days had a two-day move at least this large for the "
        f"volatility at the time. After correcting for {len(study)} events, p is "
        f"{row['p_holm_1']:.2g}. [Source for the date]({row['source']})"
    )
    st.dataframe(
        shown[["date", "event", "category", "expected", "move_1", "p_1", "p_holm_1"]].assign(
            category=shown["category"].map(TYPES), move_1=100 * shown["move_1"]
        ),
        hide_index=True,
        width="stretch",
        column_config={
            "date": st.column_config.DateColumn("Date"),
            "event": "Event",
            "category": "Type",
            "expected": "Expected",
            "move_1": st.column_config.NumberColumn("Two-day move", format="%+.1f%%"),
            "p_1": st.column_config.NumberColumn("p", format="%.3f"),
            "p_holm_1": st.column_config.NumberColumn("p, corrected", format="%.3f"),
        },
    )


def outlook(prices: pd.Series) -> None:
    model = RiskModel.load(PATHS.results / "risk_model.json")
    left, middle, right = st.columns(3)
    start = left.number_input("Starting price ($)", 1.0, 500.0, model.last_price, 1.0)
    days = middle.slider("Trading days ahead", 1, MAX_DAYS, MAX_DAYS)
    coverage = right.select_slider(
        "Range covers", [0.5, 0.8, 0.9, 0.95], 0.9, format_func="{:.0%}".format
    )
    barrels = left.number_input("Barrels", 0, 100_000_000, 100_000, 10_000)

    ranges = [(start, start)] + [model.price_range(d, coverage, start) for d in range(1, days + 1)]
    low, high = ranges[-1]
    middle.metric(
        "If the price falls to the low end", f"${low:.2f}", f"{(low / start - 1):.1%}", "off"
    )
    right.metric("If it rises to the high end", f"${high:.2f}", f"{(high / start - 1):+.1%}", "off")

    steps = list(range(days + 1))
    figure = go.Figure()
    figure.add_scatter(x=steps, y=[r[1] for r in ranges], name="High", line_color=BLUE)
    figure.add_scatter(
        x=steps,
        y=[r[0] for r in ranges],
        name="Low",
        line_color=BLUE,
        fill="tonexty",
        fillcolor="rgba(37,125,224,0.2)",
    )
    figure.add_hline(y=start, line_color=GREY, line_dash="dot")
    figure.update_traces(hovertemplate="$%{y:.2f}", showlegend=False)
    figure.update_xaxes(title="Trading days ahead")
    layout(figure, 340)
    st.markdown(
        f"On **{barrels:,} barrels**, a seller would lose **\\${barrels * (start - low):,.0f}** at "
        f"the low end, and a buyer would pay **\\${barrels * (high - start):,.0f}** more at the "
        "high end."
    )
    scores = read("range_scores").set_index("days")["inside"]
    st.caption(
        f"The model uses prices to {model.as_of}. In tests since 2007, the 90% range held "
        f"{scores[1]:.0%} of the time after 1 day and {scores[20]:.0%} after 20. Losses beyond "
        "the range can be much larger. This is not a price forecast or trading advice."
    )


def main() -> None:
    st.set_page_config(page_title="Brent oil price analysis", layout="wide")
    st.title("Brent oil price analysis")
    if not (PATHS.results / "summary.json").exists():
        st.error("No results found. Run `make pipeline` first.")
        st.stop()
    info = json.loads((PATHS.results / "summary.json").read_text())["data"]
    prices = read_prices()
    st.caption(f"Daily prices, {info['start']} to {info['end']}. Source: US EIA, through FRED.")
    for tab, show in zip(
        st.tabs(["Market periods", "Events", "Price range"]),
        (market, events, outlook),
        strict=True,
    ):
        with tab:
            show(prices)


main()
