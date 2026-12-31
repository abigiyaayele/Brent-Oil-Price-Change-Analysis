# Brent Oil Price Change Analysis

When did the oil market really change, which events moved it, and how far could the price move next?
This project answers those questions with 39 years of daily Brent prices (May 1987 to December 2026).
It also checks each answer against what chance alone would produce.

![Brent price and volatility periods](reports/figures/price_and_regimes.png)

## Findings

| Question | Answer | Evidence |
| --- | --- | --- |
| When did the market change? | There were four bursts of extreme volatility: 1990–91, 2008, 2020 and 2026. | Volatility rose to 75–104% a year, from 24–37% in the longest calmer periods. |
| Did prices move between fixed levels? | This cannot be shown. | Random prices with no breaks fit "levels" just as well (p = 0.62). |
| Do big events move Brent? | Some do. 7 of 28 stand out from ordinary days. | Tested against every ordinary day, corrected for 28 tests. |
| Can the price be forecast? | No model beat "same as today". | Four models, about 5,000 forecasts each for 1, 5 and 20 days ahead. |
| Can the size of moves be estimated? | Yes, reasonably well. | 90% ranges held 92% of the time after 1 day and 88% after 20 days. |

The full results, including weak and negative ones, are in [reports/findings.md](reports/findings.md).

### What this means in practice

- **Budget with ranges, not a single forecast.** From $88.09 on 29 December 2026, the 90% range was $83.48 to $93.17 after one trading day, and $70.74 to $115.27 after 20.
- **Update risk limits daily.** Limits based only on the last 500 days were broken too often in 2020–2026 (6.3% of days against a 5% target, on each side), and the breaches came in clusters.
- **Do not assume that a conflict raises prices.** Brent rose 21% when Iraq invaded Kuwait, and fell 37% when the US-led air war began five months later.
- **Leave a margin on the downside.** Even the chosen model was slightly too optimistic about falls: its 5% limit was broken on 6.2% of days.

## Who it is for

| User | Question | Where to look |
| --- | --- | --- |
| Oil buyer or seller | How much could I lose on this volume in the next month? | Dashboard, **Price range** |
| Analyst | Was that price move unusual for its time? | Dashboard, **Events** |
| Policy or planning team | Is this a different market from last year's? | Dashboard, **Market periods** |

![Dashboard showing a price range and its cost for a chosen volume](reports/figures/dashboard.png)

## How it works

```mermaid
flowchart LR
    A[Original price file] --> C[Validate and combine]
    B[FRED: Brent, dollar, activity] --> C
    C --> D[Volatility breaks and Bayesian dating]
    C --> E[Event study]
    C --> F[Drivers]
    C --> G[Forecast and risk backtests]
    H[28 sourced events] --> E
    D & E & F & G --> I[Results, charts and report]
    I --> J[Dashboard]
    G --> K[Saved risk model] --> J
```

| Step | Method | Why |
| --- | --- | --- |
| Volatility breaks | Exact search on weekly returns | Finds the best split, with a penalty set so that shuffled returns give a false break 5% of the time |
| Dating | Bayesian model in PyMC with Student-t returns | Gives a probability for each week, and one extreme week does not count as a new period |
| Level breaks | The same search on monthly prices, repeated on 500 random walks | Prices drift, so this method finds "levels" even where none exist |
| Events | Two-day move divided by recent volatility, compared with ordinary days | Needs no assumption that returns are normal; corrected for multiple tests (Holm) |
| Forecasts | Rolling five-year window, Diebold–Mariano test | Every forecast uses only earlier prices |
| Risk | Four volatility models, including GARCH | Chosen on 2007–2019, then tested on 2020–2026 |

## Events

![Two-day price move at each event](reports/figures/event_moves.png)

Dates and expected directions are in [configs/events.csv](configs/events.csv), with a source for each date.
On average, OPEC decisions and demand shocks moved prices in the expected direction. Sanctions did not.

## Data

| File in `data/raw/` | Content | Source |
| --- | --- | --- |
| `brent_eia_original.csv` | Daily Brent price to November 2022 | The project's first file |
| `fred_DCOILBRENTEU.csv` | Daily Brent price to 29 December 2026 | US Energy Information Administration, through [FRED](https://fred.stlouisfed.org/series/DCOILBRENTEU) |
| `fred_DTWEXBGS.csv`, `fred_INDPRO.csv`, `fred_IGREA.csv` | US dollar index, US industrial production, global activity index | Federal Reserve Board and Dallas Fed, through FRED |
| `africa_gdp.csv`, `population_by_country.csv` | Yearly GDP and population | The project's first version; original source not recorded |

The two price files share 8,119 days and differ on 15 of them, all in February and March 2020, by up to $4.34.
The official FRED price is used. FRED is blank on 892 days that the first file covers. Those prices are kept and marked, but could not be checked.

## Run it

You need Python 3.12 or newer and `make`.

```bash
git clone https://github.com/abigiyaayele/Brent-Oil-Price-Change-Analysis.git
cd Brent-Oil-Price-Change-Analysis
make setup       # create .venv and install pinned packages
make pipeline    # rebuild every result, chart and the report (about a minute)
make dashboard   # open http://localhost:8501
```

Ask for a price range on the command line:

```console
$ .venv/bin/brent range --days 20 --price 88.09
From 88.09, 90% range after 20 trading day(s): 70.74 to 115.27 US dollars a barrel (model of 2026-12-29)
```

To run only the dashboard, with Docker:

```bash
docker build -t brent .
docker run -p 8501:8501 brent
```

`make refresh` downloads current prices. Run `make pipeline` afterwards. The findings above describe the committed data, so they will not update by themselves.

## Tests

```bash
make test        # all tests, with coverage
make test-fast   # without the model-fitting tests
make lint        # ruff and mypy
```

The tests check behaviour that could make results wrong:

- The break search matches trying every possible split.
- A planted break is found, and random data does not produce one.
- Forecasts and risk limits do not change when later prices change.
- The volatility and ARIMA calculations match the `arch` and `statsmodels` packages.
- The pipeline runs from raw files to report, and the dashboard responds to its controls.

GitHub Actions runs linting, tests, the pipeline and the Docker image on every pull request.

## Project structure

```
app/dashboard.py       Streamlit dashboard
configs/events.csv     Event dates, expected directions and sources
data/raw/              Input data
data/archive/          Data that the analysis does not use, and why
notebooks/archive/     First version of the project
reports/               Findings, charts and result tables
src/brent/
  data.py              Load, combine, validate and refresh
  breaks.py, bayes.py  Find and date changes
  event_study.py       Event tests
  drivers.py           Dollar and activity comparisons
  forecast.py, risk.py Backtests and the saved risk model
  pipeline.py, cli.py  Run everything
tests/
```

## Technology choices

- **PyMC** was part of the project's original plan. It is used where uncertainty matters: dating each break.
- **Numba** speeds up the break search, which has to run hundreds of times on simulated data.
- **arch** provides GARCH, a standard family of models for market volatility.
- **Streamlit** is enough for a small analytical dashboard. A separate API would add nothing here, because the command line and dashboard share the same saved model.

## Limits

- **The volatility periods may be temporary bursts.** A model with ordinary volatility clustering and no lasting change gives 10 or more breaks in 11% of simulations. One of the 10 breaks, around 1996, was not confirmed by the Bayesian model.
- **Periods last at least 26 weeks by design,** so the shorter 2008 and 2020 crises may have been briefer than shown.
- **The events were not chosen at random.** Famous events are often famous because prices moved, so the group averages overstate a typical event.
- **Nothing here proves cause.** Other news arrives on the same days, and markets often move before an announcement. The dollar and economic activity move with oil, but influence can run both ways.
- **Risk ranges are not worst cases.** Moves beyond them can be much larger, as on 21 April 2020, when Brent fell 47% in a day.

Useful next steps would be a wider event list chosen by a fixed rule, futures and options data to measure what markets already expected, and daily refreshes for the dashboard.

## Author

Abigiya Ayele
