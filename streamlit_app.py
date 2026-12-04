import json
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

st.set_page_config(
    page_title="Stock Trend and Risk Monitor",
    page_icon="📈",
    layout="wide"
)

ROOT = Path(__file__).resolve().parent

# Optional: paste your own links inside these quotes.
GITHUB_URL = ""
COLAB_URL = ""


@st.cache_data
def load_models(content):
    bundle = json.loads(content)

    if bundle.get("schema") != "ac420_three_day_logit_v1":
        raise ValueError(
            "Use model_bundle.json exported by the new Colab notebook."
        )

    if not bundle.get("models"):
        raise ValueError("The model bundle contains no models.")

    return bundle


@st.cache_data(ttl=3600)
def get_prices(ticker, today):
    # Exclude today's bar to avoid an unfinished trading session.
    start = (
        pd.Timestamp(today) - pd.Timedelta(days=550)
    ).date().isoformat()

    raw = yf.Ticker(ticker).history(
        start=start,
        end=today,
        auto_adjust=False
    )

    if raw.empty:
        raise ValueError(
            "No Yahoo prices returned. The symbol may have changed, "
            "or Yahoo may be unavailable."
        )

    raw.index = (
        pd.DatetimeIndex(raw.index)
        .tz_localize(None)
        .normalize()
    )

    raw = raw[raw.index < pd.Timestamp(today)].sort_index()

    d = pd.DataFrame({
        "Price": pd.to_numeric(raw["Close"], errors="coerce")
    })

    d = d.dropna()
    d = d[d.Price > 0]

    r = d.Price.pct_change(fill_method=None)

    d["20-day average"] = d.Price.rolling(20).mean()

    d["return_3d"] = (
        (1 + r).rolling(3).apply(np.prod, raw=True) - 1
    )

    d["volatility_20d"] = (
        r.rolling(20).std(ddof=1) * np.sqrt(252)
    )

    d["price_to_ma20"] = (
        d.Price / d["20-day average"] - 1
    )

    return d.replace([np.inf, -np.inf], np.nan)


def predict(model, row):
    values = row[model["features"]].to_numpy(dtype=float)

    mean = np.array(model["training_mean"])
    scale = np.array(model["training_std"])

    if not np.isfinite(values).all() or (scale <= 0).any():
        raise ValueError(
            "Insufficient valid observations for the three predictors."
        )

    standardized = (values - mean) / scale

    log_odds = (
        model["intercept"]
        + standardized @ np.array(model["coefficients"])
    )

    return float(np.exp(-np.logaddexp(0, -log_odds)))


def dashboard():
    path = ROOT / "model_bundle.json"

    if not path.exists():
        st.error(
            "Upload model_bundle.json from your Colab ZIP "
            "to the same GitHub folder as this app."
        )
        return

    try:
        bundle = load_models(path.read_text(encoding="utf-8"))
    except Exception as exc:
        st.error(str(exc))
        return

    models = bundle["models"]

    keys = sorted(
        models,
        key=lambda k: (models[k]["ticker"], k)
    )

    default = next(
        (
            i for i, k in enumerate(keys)
            if models[k]["ticker"] == "AAPL"
        ),
        0
    )

    key = st.selectbox(
        "Choose a stock",
        keys,
        index=default,
        format_func=lambda k: (
            f"{models[k]['ticker']} · PERMNO {k}"
        )
    )

    model = models[key]
    ticker = model["ticker"].replace(".", "-")

    st.caption(
        f"Historical CRSP ticker: {model['ticker']} "
        f"· Yahoo symbol: {ticker}"
    )

    if st.button("Refresh prices"):
        get_prices.clear()

    try:
        today = datetime.now(
            ZoneInfo("America/New_York")
        ).date().isoformat()

        with st.spinner("Loading daily prices from Yahoo Finance…"):
            d = get_prices(ticker, today)

        if len(d) < 25:
            raise ValueError(
                "At least 25 recent daily observations are required."
            )

    except Exception as exc:
        st.error(f"Market data unavailable: {exc}")
        return

    latest = d.iloc[-1]
    price = float(latest.Price)
    last_date = d.index[-1]

    stale = (
        pd.Timestamp(today) - last_date
    ).days > 5

    st.caption(
        f"Observed close: {last_date.date()}. "
        "Today's bar is excluded to avoid using an unfinished "
        "trading session. Prices are not live order quotes."
    )

    a, b, c = st.columns(3)

    a.metric(
        "Observed closing price",
        f"${price:,.2f}"
    )

    b.metric(
        "Trailing 3-day return",
        f"{latest.return_3d:.2%}"
    )

    c.metric(
        "20-day annualized volatility",
        f"{latest.volatility_20d:.1%}"
    )

    window = st.selectbox(
        "Chart period",
        ["3 months", "6 months", "1 year"],
        index=2
    )

    observations = {
        "3 months": 63,
        "6 months": 126,
        "1 year": 252
    }

    view = d.tail(observations[window])

    st.subheader("Price trend")

    st.line_chart(
        view[["Price", "20-day average"]],
        y_label="Split-adjusted price ($)"
    )

    st.subheader("Changing risk")

    volatility_chart = (
        view[["volatility_20d"]] * 100
    ).rename(columns={
        "volatility_20d": "Annualized volatility (%)"
    })

    st.line_chart(volatility_chart)

    st.subheader("Three-day price outlook")

    if stale:
        st.warning(
            "These observations are over five calendar days old. "
            "A current forecast is withheld."
        )

    else:
        try:
            p = predict(model, latest)

            if p >= model["threshold_high"]:
                outlook = "Positive"
            elif p <= model["threshold_low"]:
                outlook = "Cautious"
            else:
                outlook = "Neutral"

            a, b, c = st.columns(3)

            a.metric(
                "Estimated increase probability",
                f"{p:.1%}"
            )

            b.metric(
                "No-increase probability",
                f"{1-p:.1%}"
            )

            c.metric("Outlook", outlook)

            probabilities = pd.DataFrame(
                {"Probability (%)": [p * 100, (1-p) * 100]},
                index=["Increase", "No increase"]
            )

            st.bar_chart(probabilities)

            st.caption(
                "Forecast: observed close to the third subsequent "
                "trading session's close. No increase includes unchanged "
                "or lower prices. Outlook rules are illustrative; "
                "probabilities do not guarantee profits."
            )

        except ValueError as exc:
            st.warning(str(exc))

    with st.expander("How the prediction is calculated"):
        st.write(
            "The app applies the Colab model's saved coefficients "
            "to the same three predictors, standardized using "
            "training-period means and standard deviations. "
            "No training occurs in Streamlit."
        )

        st.dataframe(
            latest[model["features"]]
            .rename("Current input")
            .to_frame()
        )

        st.caption(
            f"Model fitted on CRSP dates "
            f"{model['train_start']}–{model['train_end']}."
        )

    st.subheader("Optional: your holdings")

    if st.checkbox("Calculate my current investment value"):
        a, b = st.columns(2)

        shares = a.number_input(
            "Shares owned",
            min_value=0.0,
            value=10.0,
            step=1.0
        )

        cost = b.number_input(
            "Average purchase price per share ($)",
            min_value=0.0,
            value=100.0,
            step=1.0
        )

        invested = shares * cost
        value = shares * price
        gain = value - invested

        a, b, c = st.columns(3)

        a.metric("Purchase cost", f"${invested:,.2f}")
        b.metric("Value at observed close", f"${value:,.2f}")
        c.metric("Unrealized gain/loss", f"${gain:+,.2f}")

        if invested > 0:
            st.metric(
                "Unrealized return",
                f"{gain / invested:+.2%}"
            )
        else:
            st.caption(
                "Percentage return requires positive holdings "
                "and purchase cost."
            )

        holdings_chart = pd.DataFrame(
            {"Dollars": [invested, value]},
            index=["Purchase cost", "Current value"]
        )

        st.bar_chart(holdings_chart)

        st.caption(
            "Uses the dated closing price above. Excludes dividends, "
            "fees and taxes. Enter current shares and average cost "
            "adjusted for any splits. This calculator does not "
            "recommend a share quantity."
        )

    st.subheader("Historical prediction check")

    scores = model["test_metrics"]

    st.caption(
        f"Held-out CRSP period: "
        f"{model['test_start']}–{model['test_end']} "
        f"· {scores['test_rows']} overlapping three-day outcomes."
    )

    comparison = pd.DataFrame(
        {
            "Accuracy (%)": [
                scores["accuracy"] * 100,
                scores["baseline_accuracy"] * 100
            ]
        },
        index=[
            "Logistic model",
            "Training-majority baseline"
        ]
    )

    st.bar_chart(comparison)
    st.dataframe(comparison.round(2))

    if scores["accuracy"] <= scores["baseline_accuracy"]:
        st.warning(
            "This stock's model did not outperform the simple "
            "baseline on test accuracy."
        )

    st.caption(
        "Classification uses a 50% cutoff. The baseline always "
        "predicts the majority direction from training. Historical "
        "accuracy is not a success guarantee for today's prediction."
    )

    with st.expander("Training data coverage"):
        st.json(bundle["quality"])

        st.write(
            "A fixed downloaded company sample is used, not historical "
            "S&P 500 membership. Data coverage is taken from the "
            "export, not assumed to be 15 years."
        )


st.title("Stock Trend and Risk Monitor")

st.write(
    "Analyze stock trends, estimate three-day price direction, "
    "and review your investment value."
)

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Stock Dashboard",
    "2. Source Code",
    "3. Sources & AI Disclosure",
    "4. Concepts & Help"
])

with tab1:
    dashboard()

with tab2:
    st.header("Full Python source code")

    if GITHUB_URL:
        st.markdown(
            f"[Project GitHub repository]({GITHUB_URL})"
        )

    st.code(
        Path(__file__).read_text(encoding="utf-8"),
        language="python",
        line_numbers=True
    )

    st.subheader("Colab training code")

    if COLAB_URL:
        st.markdown(
            f"[Open the training notebook]({COLAB_URL})"
        )

    notebook = ROOT / "Final project_Zihan Zhan.ipynb"

    if notebook.exists():
        content = json.loads(
            notebook.read_text(encoding="utf-8")
        )

        for i, cell in enumerate(content.get("cells", []), 1):
            if cell.get("cell_type") == "code":
                st.markdown(f"**Notebook cell {i}**")

                st.code(
                    "".join(cell.get("source", [])),
                    language="python",
                    line_numbers=True
                )
    else:
        st.info(
            "Upload AC420_Colab_Training.ipynb to this repository "
            "to display all training code here."
        )

with tab3:
    st.header("Sources and AI disclosure")

    st.markdown("""
- **WRDS CRSP:** historical daily stock observations used for
  training and evaluation in Colab.
  [WRDS](https://wrds-www.wharton.upenn.edu/) ·
  [CRSP](https://www.crsp.org/)

- **Yahoo Finance via yfinance:** public daily prices used for
  charts, predictors and the holdings calculator.
  [yfinance documentation](https://ranaroussi.github.io/yfinance/)

- **AC420 Lecture 10 default-prediction notebook:**
  `statsmodels.Logit`, `.fit()` and `.summary2()` provide the
  class training foundation. The outcome and predictors were
  adapted to stocks.

- **Professor Wysocki's example:** reference for the four-tab
  documentation structure and displaying the running source file.
  [Example repository](https://github.com/wysocki-bu/AC420_example)

- **Libraries:**
  [Streamlit](https://docs.streamlit.io/),
  [pandas](https://pandas.pydata.org/docs/),
  [NumPy](https://numpy.org/doc/), and
  [statsmodels](https://www.statsmodels.org/stable/)
  for Colab training.

- **AI assistance:** OpenAI Codex assisted with project planning,
  adapting class methods, generating code and explanations,
  debugging and testing. The student should review and understand
  the submitted code.

**Project extensions:** three-day stock outcomes, moving-average
inputs, training-only standardization, chronological testing with
overlapping labels removed across boundaries, and coefficient
export from Colab to Streamlit.
""")

with tab4:
    st.header("Concepts and user guide")

    st.markdown("""
**How to use:** select a stock, inspect the price and volatility
charts, read the outlook, and optionally enter shares and average
buying price. Compare historical model accuracy with the baseline.

**Return:** percentage price change. The trailing three-day return
compounds the most recent three daily returns.

**Moving average:** mean of the latest 20 trading-day closing
prices. Price divided by this average minus one measures relative
trend.

**Volatility:** standard deviation of 20 daily returns, multiplied
by √252. Higher volatility means larger fluctuations, not a
certain decline.

**Logistic regression:** converts a weighted combination of
standardized inputs into a probability between zero and one.
It is fitted in Colab using the Lecture 10 statsmodels method.

**Outlook:** positive at 55% or higher; cautious at 45% or lower;
otherwise neutral. These fixed rules are not optimized trading
instructions.

**Holdings:** purchase cost = shares × average buying price;
current value = shares × observed closing price;
unrealized gain/loss = current value − cost.

**Historical evaluation:** earlier dates train, middle dates
validate, and later dates test. Outcomes that cross split boundaries
are excluded. Three-day labels overlap, so test observations are
not independent.

**Limitations:** current inputs and historical training use
different data providers. Tickers and adjustment conventions can
change. We use daily data strictly before today, so this is not a
live quote or execution system. No trading profit, exact share
recommendation, tax analysis or optimal allocation is promised.
Some models perform worse than a baseline.

**Troubleshooting:** if model files are missing, upload the
extracted Colab files beside this app. If Yahoo is unavailable,
refresh later. Stocks without enough CRSP training history do not
appear in the selection list.
""")
