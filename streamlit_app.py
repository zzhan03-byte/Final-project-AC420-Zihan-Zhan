import json
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf


# ---------------- PAGE SETTINGS ----------------

st.set_page_config(
    page_title="Stock Trend Monitor",
    page_icon="📈",
    layout="wide"
)

ROOT = Path(__file__).resolve().parent

# Optional: enter your own links.
GITHUB_URL = ""
COLAB_URL = ""

NOTEBOOK_FILE = "Final project_Zihan Zhan.ipynb"


# ---------------- PUBLIC MARKET DATA ----------------

@st.cache_data(ttl=3600)
def prices(symbol, today):
    start = (
        pd.Timestamp(today) - pd.Timedelta(days=550)
    ).date().isoformat()

    raw = yf.Ticker(symbol).history(
        start=start,
        end=today,
        auto_adjust=False
    )

    if raw.empty:
        raise ValueError(
            "No prices returned. The ticker may have changed "
            "or Yahoo Finance may be unavailable."
        )

    raw.index = (
        pd.DatetimeIndex(raw.index)
        .tz_localize(None)
        .normalize()
    )

    data = pd.DataFrame({
        "Price": pd.to_numeric(
            raw["Close"],
            errors="coerce"
        )
    }).dropna()

    # Exclude today's possibly unfinished daily observation.
    data = data[
        (data.index < pd.Timestamp(today))
        & (data["Price"] > 0)
    ].sort_index()

    daily_return = data["Price"].pct_change(
        fill_method=None
    )

    data["20-day average"] = (
        data["Price"].rolling(20).mean()
    )

    data["return_3d"] = (
        (1 + daily_return)
        .rolling(3)
        .apply(np.prod, raw=True) - 1
    )

    data["volatility_20d"] = (
        daily_return.rolling(20).std(ddof=1)
        * np.sqrt(252)
    )

    data["price_to_ma20"] = (
        data["Price"] / data["20-day average"] - 1
    )

    return data.replace(
        [np.inf, -np.inf],
        np.nan
    )


# ---------------- MAIN DASHBOARD ----------------

def dashboard():
    model_path = ROOT / "model_bundle.json"

    if not model_path.exists():
        st.error(
            "Upload the new model_bundle.json "
            "beside streamlit_app.py."
        )
        return

    try:
        bundle = json.loads(
            model_path.read_text(encoding="utf-8")
        )
    except Exception as exc:
        st.error(f"Could not read model_bundle.json: {exc}")
        return

    if (
        bundle.get("schema") != "stock_model_v1"
        or bundle.get("horizon") != 3
    ):
        st.error(
            "This app requires the three-day model file "
            "with schema stock_model_v1. Export the updated "
            "bundle from Colab and upload it to GitHub."
        )
        return

    model = bundle.get("shared_model", {})
    stocks = bundle.get("stocks", {})

    required_settings = [
        "features",
        "training_mean",
        "training_std",
        "intercept",
        "coefficients"
    ]

    if (
        not stocks
        or not all(
            name in model
            for name in required_settings
        )
    ):
        st.error(
            "The model file is incomplete. "
            "Export it again from Colab."
        )
        return

    keys = sorted(
        stocks,
        key=lambda key: (
            stocks[key]["ticker"],
            key
        )
    )

    default_index = next(
        (
            i for i, key in enumerate(keys)
            if stocks[key]["ticker"] == "AAPL"
        ),
        0
    )

    selected_key = st.selectbox(
        "Choose a stock",
        keys,
        index=default_index,
        format_func=lambda key: (
            f"{stocks[key]['ticker']} · PERMNO {key}"
        )
    )

    stock = stocks[selected_key]
    symbol = stock["ticker"].replace(".", "-")

    if st.button("Refresh prices"):
        prices.clear()

    try:
        today = datetime.now(
            ZoneInfo("America/New_York")
        ).date().isoformat()

        with st.spinner("Loading daily stock prices…"):
            data = prices(symbol, today)

        if len(data) < 25:
            raise ValueError(
                "At least 25 daily observations are required."
            )

    except Exception as exc:
        st.error(str(exc))
        return

    latest = data.iloc[-1]
    latest_price = float(latest["Price"])
    observation_date = data.index[-1]

    st.caption(
        f"Observed closing price: {observation_date.date()}. "
        "Today's bar is excluded. This is not a live order quote."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Closing price",
        f"${latest_price:,.2f}"
    )

    col2.metric(
        "Trailing three-day return",
        f"{latest['return_3d']:.2%}"
    )

    col3.metric(
        "Annualized 20-day volatility",
        f"{latest['volatility_20d']:.1%}"
    )

    # ---------------- STOCK CHARTS ----------------

    period = st.selectbox(
        "Chart period",
        ["3 months", "6 months", "1 year"],
        index=2
    )

    period_lengths = {
        "3 months": 63,
        "6 months": 126,
        "1 year": 252
    }

    view = data.tail(period_lengths[period])

    st.subheader("Price trend")

    st.line_chart(
        view[["Price", "20-day average"]]
    )

    st.subheader("Rolling volatility (%)")

    volatility_chart = (
        view[["volatility_20d"]]
        .rename(columns={
            "volatility_20d": "Annualized volatility"
        })
        * 100
    )

    st.line_chart(volatility_chart)

    # ---------------- THREE-DAY PREDICTION ----------------

    st.subheader("Three-trading-day outlook")

    values = latest[
        model["features"]
    ].to_numpy(dtype=float)

    stale = (
        pd.Timestamp(today) - observation_date
    ).days > 5

    if stale or not np.isfinite(values).all():
        st.warning(
            "A current forecast is unavailable because "
            "the inputs are stale or incomplete."
        )

    else:
        standardized = (
            values
            - np.array(model["training_mean"])
        ) / np.array(model["training_std"])

        log_odds = (
            model["intercept"]
            + standardized
            @ np.array(model["coefficients"])
        )

        increase_probability = float(
            np.exp(-np.logaddexp(0, -log_odds))
        )

        no_increase_probability = (
            1 - increase_probability
        )

        if increase_probability >= 0.55:
            outlook = "Positive"
        elif increase_probability <= 0.45:
            outlook = "Cautious"
        else:
            outlook = "Neutral"

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Estimated increase probability",
            f"{increase_probability:.1%}"
        )

        col2.metric(
            "No-increase probability",
            f"{no_increase_probability:.1%}"
        )

        col3.metric("Outlook", outlook)

        probability_chart = pd.DataFrame(
            {
                "Probability (%)": [
                    increase_probability * 100,
                    no_increase_probability * 100
                ]
            },
            index=["Increase", "No increase"]
        )

        st.bar_chart(probability_chart)

        st.caption(
            "Forecast: observed close to the third subsequent "
            "trading session's close. No increase includes "
            "unchanged or lower prices. These probabilities "
            "are estimates, not guaranteed outcomes or "
            "trading instructions."
        )

    with st.expander("How the model works"):
        st.write(
            "One shared logistic regression model is trained "
            "across companies in Google Colab using the class "
            "statsmodels Logit method. Streamlit applies the "
            "saved coefficients and training-period scaling. "
            "No model training occurs inside this app."
        )

        st.write(
            "The model assumes the predictors have common "
            "relationships with future direction across stocks."
        )

        st.dataframe(
            latest[model["features"]]
            .rename("Current input")
            .to_frame()
        )

    # ---------------- HOLDINGS CALCULATOR ----------------

    st.subheader("Optional holdings calculator")

    if st.checkbox("Calculate my investment value"):
        col1, col2 = st.columns(2)

        shares = col1.number_input(
            "Shares owned",
            min_value=0.0,
            value=10.0,
            step=1.0
        )

        buying_price = col2.number_input(
            "Average purchase price per share ($)",
            min_value=0.01,
            value=100.0,
            step=1.0
        )

        purchase_cost = shares * buying_price
        current_value = shares * latest_price

        unrealized_gain = (
            current_value - purchase_cost
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Purchase cost",
            f"${purchase_cost:,.2f}"
        )

        col2.metric(
            "Value at observed close",
            f"${current_value:,.2f}"
        )

        col3.metric(
            "Unrealized gain/loss",
            f"${unrealized_gain:+,.2f}"
        )

        if purchase_cost > 0:
            st.metric(
                "Unrealized return",
                f"{unrealized_gain / purchase_cost:+.2%}"
            )

        holdings_chart = pd.DataFrame(
            {
                "Dollars": [
                    purchase_cost,
                    current_value
                ]
            },
            index=["Purchase cost", "Current value"]
        )

        st.bar_chart(holdings_chart)

        st.caption(
            "Excludes dividends, fees and taxes. Enter "
            "current shares and average purchase cost "
            "adjusted for any stock splits. The calculator "
            "does not recommend an exact share quantity."
        )

    # ---------------- HISTORICAL EVALUATION ----------------

    st.subheader("Historical accuracy check")

    scores = stock["test_metrics"]

    st.caption(
        f"Exploratory test period: "
        f"{stock['test_start']}–{stock['test_end']} · "
        f"{scores['rows']} overlapping three-day outcomes."
    )

    comparison = pd.DataFrame(
        {
            "Accuracy (%)": [
                scores["accuracy"] * 100,
                scores["baseline_accuracy"] * 100
            ]
        },
        index=[
            "Shared logistic model",
            "Training-majority baseline"
        ]
    )

    st.bar_chart(comparison)
    st.dataframe(comparison.round(2))

    if scores["accuracy"] <= scores["baseline_accuracy"]:
        st.warning(
            "The model did not beat this stock's simple "
            "baseline on historical test accuracy."
        )

    st.caption(
        "Classification accuracy uses a fixed 50% cutoff. "
        "The baseline always predicts the stock's "
        "training-majority direction. Accuracy gains may "
        "mainly reflect base rates. Previously inspected "
        "2025 results are exploratory; a fresh future "
        "period is needed to confirm performance."
    )


# ---------------- FOUR REQUIRED TABS ----------------

st.title("Three-Day Stock Trend and Risk Monitor")

st.write(
    "Explore stock trends, estimate three-day price direction, "
    "and calculate the value of your current holdings."
)

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Stock Dashboard",
    "2. Source Code",
    "3. Sources & AI",
    "4. Concepts & Help"
])


# ---------------- TAB 1 ----------------

with tab1:
    dashboard()


# ---------------- TAB 2 ----------------

with tab2:
    st.header("Application source code")

    if GITHUB_URL:
        st.markdown(
            f"[Open the GitHub repository]({GITHUB_URL})"
        )

    st.code(
        Path(__file__).read_text(encoding="utf-8"),
        language="python",
        line_numbers=True
    )

    st.header("Colab training code")

    if COLAB_URL:
        st.markdown(
            f"[Open the Colab notebook]({COLAB_URL})"
        )

    notebook_path = ROOT / NOTEBOOK_FILE

    if notebook_path.exists():
        notebook = json.loads(
            notebook_path.read_text(encoding="utf-8")
        )

        for number, cell in enumerate(
            notebook.get("cells", []),
            start=1
        ):
            if cell.get("cell_type") == "code":
                st.markdown(
                    f"**Notebook cell {number}**"
                )

                st.code(
                    "".join(cell.get("source", [])),
                    language="python",
                    line_numbers=True
                )

    else:
        st.info(
            f"Upload your training notebook as {NOTEBOOK_FILE} "
            "to display its code here."
        )


# ---------------- TAB 3 ----------------

with tab3:
    st.header("Sources and AI disclosure")

    st.markdown("""
**Data sources**

- [WRDS](https://wrds-www.wharton.upenn.edu/) and
  [CRSP](https://www.crsp.org/): historical daily stock data
  used for training and evaluation in Google Colab.
- [Yahoo Finance through yfinance](https://ranaroussi.github.io/yfinance/):
  public daily stock prices used for current charts,
  model inputs and the holdings calculator.

**Class foundation**

The Lecture 10 default-prediction notebook provided the
`statsmodels.Logit`, `.fit()` and `.summary2()` approach.
Financial returns and volatility also build on class concepts.

**Python libraries**

- [Streamlit](https://docs.streamlit.io/):
  app layout, widgets and charts.
- [pandas](https://pandas.pydata.org/docs/):
  data cleaning and time-series calculations.
- [NumPy](https://numpy.org/doc/):
  numerical calculations and probability conversion.
- [statsmodels](https://www.statsmodels.org/stable/):
  logistic regression training in Colab.

**Layout reference**

[Professor Wysocki's example repository](https://github.com/wysocki-bu/AC420_example)
provided a reference for the four-tab documentation structure.

**Project extensions**

One pooled company-date model, training-only standardization,
calendar splits with crossing labels removed, clustered
coefficient uncertainty, and exporting the fitted model to JSON.

**AI assistance**

OpenAI Codex helped adapt the class code, plan the project,
generate explanations, debug and test the workflow.
The student should review and understand the submitted work.
""")


# ---------------- TAB 4 ----------------

with tab4:
    st.header("Concepts and user guide")

    st.markdown("""
**How to use the app**

1. Select a stock.
2. Review its price trend and volatility.
3. Read the estimated three-day outlook.
4. Optionally enter shares owned and average purchase price.
5. Compare historical model accuracy with the baseline.

**Stock return**

The percentage change in price. The trailing three-day
return compounds the most recent three daily returns.

**Moving average**

The average of the latest 20 trading-day closing prices.
Price relative to this average is one model input.

**Volatility**

The standard deviation of the latest 20 daily returns,
multiplied by √252 to express an annualized measure.
Higher volatility means larger fluctuations, not a certain loss.

**Logistic regression**

The model converts standardized financial predictors into
a probability of a price increase. One shared model assumes
common predictor relationships across companies.

**Outlook labels**

- Positive: estimated increase probability of at least 55%.
- Cautious: estimated increase probability of 45% or less.
- Neutral: between those thresholds.

These descriptive rules differ from the fixed 50% cutoff
used to calculate historical classification accuracy.

**Holdings calculations**

Purchase cost = shares × average purchase price.

Current value = shares × observed closing price.

Unrealized gain/loss = current value − purchase cost.

**Historical evaluation**

Training uses observations through 2023. Validation uses 2024.
Previously inspected 2025 observations are an exploratory test.
Outcomes crossing period boundaries are excluded.

Three-day outcomes overlap, and companies share market shocks.
Neither high historical accuracy nor small training p-values
alone establishes profitable trading. Predictor significance
remains weak in the checked pooled fit.

**Limitations**

The company sample is fixed. Historical coverage depends on
the uploaded CRSP file. Training and current observations come
from different providers, whose adjustment conventions may differ.

This app does not provide intraday execution, tax analysis,
optimal portfolio allocation, or guaranteed accuracy or profits.
A new untouched future period is needed to confirm performance.

**Troubleshooting**

If the model format is rejected, upload the new
`model_bundle.json` exported from your revised Colab code.

If Yahoo Finance returns no data, try again later or select
another supported ticker. Use Refresh prices to clear the cache.
""")
