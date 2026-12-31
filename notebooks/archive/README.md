# Archived notebooks

These are the first version of the project, kept as a record. Their data paths have moved, so they do not run.
Three of their results should not be reused:

- **`EDA.ipynb`, forecast error:** forecasts for the 30 days *after* the data ends were scored against the *last* 30 days of data, which the model was trained on.
- **`EDA.ipynb`, events:** the lookup searched row numbers instead of dates, so it found neither event. The event "Brent Crude Futures Turn Negative" is also wrong: the US benchmark, WTI, went negative on 20 April 2020.
- **Correlation notebooks:** yearly values were repeated for every country on every trading day. This multiplied the rows without adding information.
