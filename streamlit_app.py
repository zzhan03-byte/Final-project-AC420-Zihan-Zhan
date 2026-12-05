import json
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf


st.set_page_config(
    page_title="Stock Trend Monitor",
    page_icon="📈",
    layout="wide",
)

ROOT = Path(__file__).resolve().parent

APP_URL = "https://final-project-ac420-zihan-zhan.streamlit.app/"
GITHUB_URL = ""  # Paste your repository link here if desired.
COLAB_URL = ""   # Paste your Colab notebook link here if desired.
NOTEBOOK_FILE = "Final project_Zihan Zhan.ipynb"


# --------------------------------------------------
# Updated daily prices and model inputs
# --------------------------------------------------

@st.cache_data(ttl=3600)
def get_prices(symbol, today):
    start = (
        pd.Timestamp(today) - pd.Timedelta(days=550)
    ).date().isoformat()

    raw = yf.Ticker(symbol).history(
        start=start,
        end=today,
        auto_adjust=False,
    )

    if raw.empty:
        raise ValueError(
            "No prices returned. Try again later or check "
            "whether the ticker changed."
        )

    raw.index = (
        pd.DatetimeIndex(raw.index)
        .tz_localize(None)
        .normalize()
    )

    data = pd.DataFrame({
        "Price": pd.to_numeric(raw["Close"], errors="coerce")
    }).dropna()

    data = data[
        (data.index < pd.Timestamp(today))
        & (data["Price"] > 0)
    ].sort_index()

    daily_return = data["Price"].pct_change(fill_method=None)

    data["20-day average"] = data["Price"].rolling(20).mean()

    data["return_3d"] = (
        (1 + daily_return)
        .rolling(3)
        .apply(np.prod, raw=True)
        - 1
    )

    data["volatility_20d"] = (
        daily_return.rolling(20).std(ddof=1)
        * np.sqrt(252)
    )

    data["price_to_ma20"] = (
        data["Price"] / data["20-day average"] - 1
    )

    return data.replace([np.inf, -np.inf], np.nan)


# --------------------------------------------------
# Charts
# --------------------------------------------------

def bar_chart(labels, values, value_title, maximum=None):
    """
    Preserve existing chart calls while choosing a suitable
    visual: donut, connected dots, or scenario line.
    """
    data = pd.DataFrame({
        "Category": labels,
        "Value": values,
    })

    spec = {
        "height": 280,
        "config": {
            "view": {"stroke": None},
            "axis": {
                "labelFontSize": 12,
                "titleFontSize": 12,
                "labelAngle": 0,
                "gridOpacity": 0.12,
            },
            "legend": {
                "labelFontSize": 12,
                "title": None,
            },
        },
    }

    if maximum == 100:
        # Donut chart for the two complementary probabilities.
        color = {
            "field": "Category",
            "type": "nominal",
            "scale": {
                "domain": labels,
                "range": ["#2dd4bf", "#94a3b8"],
            },
            "legend": {
                "orient": "bottom",
                "direction": "horizontal",
            },
        }

        spec["layer"] = [
            {
                "mark": {
                    "type": "arc",
                    "innerRadius": 76,
                    "outerRadius": 108,
                },
                "encoding": {
                    "theta": {
                        "field": "Value",
                        "type": "quantitative",
                        "stack": True,
                    },
                    "color": color,
                    "order": {
                        "field": "Category",
                        "type": "nominal",
                        "sort": "ascending",
                    },
                    "tooltip": [
                        {
                            "field": "Category",
                            "type": "nominal",
                        },
                        {
                            "field": "Value",
                            "type": "quantitative",
                            "title": "Probability (%)",
                            "format": ".1f",
                        },
                    ],
                },
            },
            {
                "data": {"values": [{}]},
                "mark": {
                    "type": "text",
                    "fontSize": 32,
                    "fontWeight": "bold",
                    "dy": -7,
                },
                "encoding": {
                    "text": {"value": f"{values[0]:.1f}%"}
                },
            },
            {
                "data": {"values": [{}]},
                "mark": {
                    "type": "text",
                    "fontSize": 12,
                    "dy": 23,
                },
                "encoding": {
                    "text": {"value": "Chance of increase"}
                },
            },
        ]

    elif labels == ["Purchase cost", "Current value"]:
        # Connected dots compare cost and value on one dollar scale.
        current_color = (
            "#2dd4bf"
            if values[1] >= values[0]
            else "#fb7185"
        )

        spec["height"] = 170

        spec["encoding"] = {
            "x": {
                "field": "Value",
                "type": "quantitative",
                "scale": {
                    "domain": [
                        0,
                        max(max(values) * 1.25, 1),
                    ]
                },
                "axis": {
                    "title": value_title,
                    "format": "$,.0f",
                },
            },
            "y": {
                "field": "Category",
                "type": "nominal",
                "sort": labels,
                "axis": {
                    "title": None,
                    "labelLimit": 180,
                    "ticks": False,
                    "domain": False,
                },
            },
            "tooltip": [
                {
                    "field": "Category",
                    "type": "nominal",
                },
                {
                    "field": "Value",
                    "type": "quantitative",
                    "format": "$,.2f",
                },
            ],
        }

        spec["layer"] = [
            {
                "mark": {
                    "type": "line",
                    "color": "#94a3b8",
                    "strokeWidth": 2,
                }
            },
            {
                "mark": {
                    "type": "point",
                    "filled": True,
                    "size": 180,
                },
                "encoding": {
                    "color": {
                        "field": "Category",
                        "type": "nominal",
                        "scale": {
                            "domain": labels,
                            "range": [
                                "#60a5fa",
                                current_color,
                            ],
                        },
                        "legend": None,
                    }
                },
            },
        ]

    else:
        # Line chart for hypothetical price changes and total P/L.
        data["Change"] = [
            float(
                str(label)
                .replace("−", "-")
                .replace("%", "")
            )
            for label in labels
        ]

        data = data.sort_values("Change")

        spec["encoding"] = {
            "x": {
                "field": "Change",
                "type": "quantitative",
                "axis": {
                    "title": "Hypothetical stock-price change (%)",
                    "values": data["Change"].tolist(),
                    "labelAngle": 0,
                },
            },
            "y": {
                "field": "Value",
                "type": "quantitative",
                "scale": {"zero": True},
                "axis": {
                    "title": value_title,
                    "format": "$,.0f",
                },
            },
            "tooltip": [
                {
                    "field": "Change",
                    "type": "quantitative",
                    "title": "Hypothetical change (%)",
                    "format": "+.1f",
                },
                {
                    "field": "Value",
                    "type": "quantitative",
                    "title": "Total gain/loss",
                    "format": "$,.2f",
                },
            ],
        }

        spec["layer"] = [
            {
                "mark": {
                    "type": "line",
                    "color": "#60a5fa",
                    "strokeWidth": 3,
                }
            },
            {
                "mark": {
                    "type": "point",
                    "filled": True,
                    "size": 100,
                },
                "encoding": {
                    "color": {
                        "condition": {
                            "test": "datum.Value >= 0",
                            "value": "#2dd4bf",
                        },
                        "value": "#fb7185",
                    }
                },
            },
            {
                "mark": {
                    "type": "rule",
                    "color": "#94a3b8",
                    "strokeDash": [5, 5],
                },
                "encoding": {
                    "x": {"value": 0},
                    "x2": {"value": "width"},
                    "y": {"datum": 0},
                    "tooltip": {
                        "value": "Break-even: $0 total gain/loss"
                    },
                },
            },
        ]

    st.vega_lite_chart(data, spec, width="stretch")


# --------------------------------------------------
# Holdings calculator
# --------------------------------------------------

def holdings_analysis(price, probability):
    st.subheader("My Holdings")

    a, b = st.columns(2)

    shares = a.number_input(
        "Shares owned",
        min_value=0.0,
        value=10.0,
        step=1.0,
    )

    buying = b.number_input(
        "Average purchase price per share ($)",
        min_value=0.01,
        value=100.0,
        step=1.0,
    )

    cost = shares * buying
    value = shares * price
    gain = value - cost

    a, b, c = st.columns(3)
    a.metric("Purchase cost", f"${cost:,.2f}")
    b.metric("Value at observed close", f"${value:,.2f}")
    c.metric("Unrealized gain/loss", f"${gain:+,.2f}")

    bar_chart(
        ["Purchase cost", "Current value"],
        [cost, value],
        "Value ($)",
    )

    if shares == 0:
        st.info(
            "Enter the shares you own to analyze your position. "
            "The stock-price outlook remains available above."
        )
        return

    move_to_even = buying / price - 1

    if np.isclose(gain, 0, atol=0.005, rtol=0):
        status = "At break-even"
    elif gain > 0:
        status = "Currently profitable"
    else:
        status = "Currently at a loss"

    a, b, c = st.columns(3)
    a.metric("Unrealized return", f"{gain / cost:+.2%}")
    b.metric("Break-even share price", f"${buying:,.2f}")
    c.metric("Price move to break even", f"{move_to_even:+.2%}")

    st.write(f"**Position status: {status}.**")

    st.caption(
        "A positive move to break even is the gain needed to "
        "recover purchase cost; a negative move is the fall "
        "that would bring the position back to cost. The "
        "percentage is independent of the number of shares."
    )

    st.metric(
        "Dollar impact of a 1% price move",
        f"${value * 0.01:,.2f}",
    )

    st.markdown(
        "**What the three-day outlook means for your holdings**"
    )

    if probability is None:
        st.write(
            "A current model outlook is unavailable. Holdings "
            "values use the dated closing price shown above."
        )
    else:
        if probability >= 0.55:
            direction = "leans toward an increase"
        elif probability <= 0.45:
            direction = "leans toward no increase"
        else:
            direction = "has no strong directional signal"

        st.write(
            f"The stock model {direction} over the next three "
            f"trading days, with an estimated "
            f"**{probability:.1%} probability of a price increase**."
        )

        if gain < -0.005:
            st.write(
                f"Your position needs a "
                f"**{move_to_even:.2%} price increase** to recover "
                f"its purchase cost. An increase smaller than "
                f"this would leave an unrealized loss."
            )
        elif gain > 0.005:
            st.write(
                f"Your current unrealized gain is "
                f"**${gain:,.2f}**. A price decline of approximately "
                f"**{-move_to_even:.2%}** would bring the position "
                f"back to purchase cost."
            )
        else:
            st.write(
                "Your position is approximately at purchase cost. "
                "A price move will change it to a gain or loss "
                "before fees and taxes."
            )

        st.caption(
            "The displayed probability estimates any price "
            "increase, not the probability of recovering your "
            "purchase cost or earning a particular dollar profit. "
            "Purchase price and share count do not change the "
            "stock-direction probability."
        )

    st.markdown("**Three-day what-if calculator**")

    scenario = st.slider(
        "Hypothetical price change over three trading days (%)",
        -20.0,
        20.0,
        0.0,
        0.5,
    )

    ending_price = price * (1 + scenario / 100)

    a, b, c = st.columns(3)

    a.metric(
        "Hypothetical ending price",
        f"${ending_price:,.2f}",
    )
    b.metric(
        "Hypothetical total gain/loss vs. cost",
        f"${shares * (ending_price - buying):+,.2f}",
    )
    c.metric(
        "Additional gain/loss from observed price",
        f"${shares * (ending_price - price):+,.2f}",
    )

    changes = [-0.10, -0.05, 0.0, 0.05, 0.10]

    scenario_pl = [
        shares * (price * (1 + change) - buying)
        for change in changes
    ]

    bar_chart(
        ["−10%", "−5%", "0%", "+5%", "+10%"],
        scenario_pl,
        "Total gain/loss relative to purchase cost ($)",
    )

    st.caption(
        "These are user-selected what-if changes and fixed "
        "scenarios, not model return forecasts, probability "
        "intervals or maximum-loss limits. Total gain/loss "
        "includes gains or losses already accumulated. All "
        "calculations exclude dividends, fees and taxes; "
        "use split-adjusted holdings and average cost."
    )


# --------------------------------------------------
# Main dashboard
# --------------------------------------------------

def dashboard():
    path = ROOT / "model_bundle.json"

    try:
        bundle = json.loads(path.read_text(encoding="utf-8"))

        if (
            bundle.get("schema") != "stock_model_v1"
            or bundle.get("horizon") != 3
        ):
            raise ValueError(
                "Use the three-day Colab export with "
                "schema stock_model_v1."
            )

        model = bundle["shared_model"]
        stocks = bundle["stocks"]
        features = model["features"]

        mean = np.array(model["training_mean"], dtype=float)
        std = np.array(model["training_std"], dtype=float)
        coefficients = np.array(
            model["coefficients"],
            dtype=float,
        )

        if not stocks or any(
            len(array) != len(features)
            for array in [mean, std, coefficients]
        ):
            raise ValueError("The exported model is incomplete.")

        settings = np.r_[
            mean,
            std,
            coefficients,
            model["intercept"],
        ]

        if (
            not np.isfinite(settings).all()
            or (std <= 0).any()
        ):
            raise ValueError(
                "Invalid model settings. Export the model "
                "again from Colab."
            )

    except Exception as exc:
        st.error(f"Could not load the model: {exc}")
        st.info(
            "Put the latest model_bundle.json in the same "
            "GitHub folder as streamlit_app.py."
        )
        return

    keys = sorted(
        stocks,
        key=lambda key: (stocks[key]["ticker"], key),
    )

    default = next(
        (
            index
            for index, key in enumerate(keys)
            if stocks[key]["ticker"] == "AAPL"
        ),
        0,
    )

    key = st.selectbox(
        "Choose a stock",
        keys,
        index=default,
        format_func=lambda item: (
            f"{stocks[item]['ticker']} · PERMNO {item}"
        ),
    )

    symbol = stocks[key]["ticker"].replace(".", "-")

    if st.button("Refresh prices"):
        get_prices.clear()

    try:
        today = (
            datetime.now(ZoneInfo("America/New_York"))
            .date()
            .isoformat()
        )

        with st.spinner("Loading stock prices…"):
            data = get_prices(symbol, today)

        if len(data) < 25:
            raise ValueError(
                "At least 25 daily observations are needed."
            )

    except Exception as exc:
        st.error(f"Market data unavailable: {exc}")
        return

    last = data.iloc[-1]
    price = float(last["Price"])
    observed = data.index[-1]

    st.caption(
        f"Price observed on {observed.date()}. Today's bar "
        f"is excluded so an unfinished session is not used."
    )

    a, b, c = st.columns(3)
    a.metric("Closing price", f"${price:,.2f}")
    b.metric(
        "Trailing three-day return",
        f"{last['return_3d']:.2%}",
    )
    c.metric(
        "Annualized volatility",
        f"{last['volatility_20d']:.1%}",
    )

    period = st.selectbox(
        "Chart period",
        ["3 months", "6 months", "1 year"],
        index=2,
    )

    periods = {
        "3 months": 63,
        "6 months": 126,
        "1 year": 252,
    }

    view = data.tail(periods[period])

    st.subheader("Price trend")
    st.line_chart(view[["Price", "20-day average"]])

    st.subheader("Rolling 20-day volatility (%)")
    st.line_chart(
        (view[["volatility_20d"]] * 100).rename(
            columns={
                "volatility_20d": "Annualized volatility"
            }
        )
    )

    # Use the existing saved logistic regression.
    values = last[features].to_numpy(dtype=float)
    stale = (pd.Timestamp(today) - observed).days > 5
    probability = None

    if not stale and np.isfinite(values).all():
        standardized = (values - mean) / std
        z = (
            model["intercept"]
            + standardized @ coefficients
        )
        probability = float(
            np.exp(-np.logaddexp(0, -z))
        )

    # Outlook is above My Holdings.
    st.divider()
    st.subheader("Three-trading-day stock-price outlook")

    if probability is None:
        st.warning(
            "The forecast is unavailable because the "
            "observations are stale or incomplete."
        )
    else:
        if probability >= 0.55:
            outlook = "Positive"
        elif probability <= 0.45:
            outlook = "Cautious"
        else:
            outlook = "Neutral"

        a, b, c = st.columns(3)

        a.metric(
            "Estimated increase probability",
            f"{probability:.1%}",
        )
        b.metric(
            "No-increase probability",
            f"{1 - probability:.1%}",
        )
        c.metric("Outlook", outlook)

        bar_chart(
            ["Increase", "No increase"],
            [
                probability * 100,
                (1 - probability) * 100,
            ],
            "Probability (%)",
            maximum=100,
        )

        st.caption(
            "This forecast uses only the stock model inputs. "
            "It estimates price direction from the observed "
            "close to the third subsequent trading close. "
            "No increase includes unchanged prices; the "
            "estimate is not a guaranteed investment outcome."
        )

    st.divider()
    holdings_analysis(price, probability)


# --------------------------------------------------
# Display the uploaded training notebook
# --------------------------------------------------

def show_notebook():
    preferred = ROOT / NOTEBOOK_FILE

    candidates = sorted(
        path
        for path in ROOT.rglob("*.ipynb")
        if ".ipynb_checkpoints" not in path.parts
    )

    if preferred in candidates:
        candidates.remove(preferred)
        candidates.insert(0, preferred)

    if not candidates:
        st.info(
            "No notebook found. Commit your .ipynb file "
            "to the same deployed GitHub branch."
        )
        return

    if len(candidates) == 1:
        path = candidates[0]
    else:
        path = st.selectbox(
            "Training notebook",
            candidates,
            format_func=lambda item: str(
                item.relative_to(ROOT)
            ),
        )

    try:
        notebook = json.loads(
            path.read_text(encoding="utf-8")
        )

        code_cells = []

        for cell in notebook.get("cells", []):
            source = cell.get("source", [])
            source = (
                source
                if isinstance(source, str)
                else "".join(source)
            )

            if (
                cell.get("cell_type") == "code"
                and source.strip()
            ):
                code_cells.append(source)

        if not code_cells:
            st.info(
                "This notebook contains no nonempty code cells."
            )

        for number, source in enumerate(code_cells, 1):
            st.markdown(f"**Code cell {number}**")
            st.code(
                source,
                language="python",
                line_numbers=True,
            )

    except Exception as exc:
        st.error(f"Could not read the notebook: {exc}")


# --------------------------------------------------
# App tabs
# --------------------------------------------------

st.title("Three-Day Stock Trend and Risk Monitor")

st.write(
    "Explore stock trends, estimate three-day price "
    "direction, and review your holdings."
)

t1, t2, t3, t4 = st.tabs([
    "1. Stock Dashboard",
    "2. Source Code",
    "3. Sources & AI",
    "4. Concepts & Help",
])


with t1:
    dashboard()


with t2:
    st.header("Application source code")

    st.markdown(f"[Open the app]({APP_URL})")

    if GITHUB_URL:
        st.markdown(
            f"[GitHub repository]({GITHUB_URL})"
        )

    st.code(
        Path(__file__).read_text(encoding="utf-8"),
        language="python",
        line_numbers=True,
    )

    st.header("Colab training code")

    if COLAB_URL:
        st.markdown(f"[Colab notebook]({COLAB_URL})")

    show_notebook()


with t3:
    st.header("Sources and AI disclosure")

    st.markdown("""
- **Historical data:** [WRDS](https://wrds-www.wharton.upenn.edu/)
  and [CRSP](https://www.crsp.org/). The user-selected
  common-stock sample is used for Colab training and evaluation.

- **Updated daily prices:**
  [Yahoo Finance through yfinance](https://ranaroussi.github.io/yfinance/).
  The app excludes today's observation to avoid an unfinished daily bar.

- **Class foundation:** The Lecture 10 default-prediction notebook
  supplied the `statsmodels.Logit`, `.fit()` and `.summary2()` method.
  Returns and volatility build on class finance concepts.

- **Libraries:** [Streamlit](https://docs.streamlit.io/),
  [pandas](https://pandas.pydata.org/docs/),
  [NumPy](https://numpy.org/doc/), and
  [statsmodels](https://www.statsmodels.org/stable/)
  for Colab training.

- **Layout reference:**
  [Professor Wysocki's example](https://github.com/wysocki-bu/AC420_example),
  for the documentation-tab structure and source-code display.

- **Extensions:** Pooled company-date training, moving-average input,
  rolling risk measures, training-only standardization, purged
  calendar splits, clustered coefficient uncertainty, JSON model
  export, and interactive holdings scenarios.

- **AI assistance:** OpenAI Codex assisted with adapting class
  methods, coding, explanations, debugging and testing. The student
  should review and understand the submitted work.
""")


with t4:
    st.header("Concepts and User Guide")

    st.subheader("How to use the app")

    st.write(
        "Select a stock, review its price and risk charts and "
        "three-day stock-price outlook, then enter shares owned "
        "and average buying price in My Holdings. Review your "
        "current gain/loss, break-even requirement and what-if "
        "results. The calculator updates automatically."
    )

    st.subheader("How the model was trained")

    st.markdown("""
1. **Load historical data in Colab.** Read the daily CRSP export
   downloaded from WRDS. Actual coverage depends on that export.

2. **Clean it.** Keep common-stock observations, remove exact
   duplicates, reject conflicting security/date records, and
   handle missing or invalid inputs. Track securities by PERMNO.

3. **Calculate three trailing predictors.** Recent three-day
   return, rolling 20-day annualized volatility, and price relative
   to its 20-day moving average. Each uses information available
   by the observation close.

4. **Create the outcome.** Label an increase over the following
   three trading observations as 1; unchanged or lower as 0.
   The final three observations cannot be labeled until their
   outcomes exist.

5. **Separate dates.** Train through 2023, reserve 2024 for
   validation, and inspect 2025 as an exploratory test. Remove
   labels whose outcomes cross a period boundary. The current
   simple specification and 50% classification cutoff are fixed;
   validation results are diagnostic rather than used for a
   parameter search.

6. **Standardize using training data only.** Save the training
   means and standard deviations, then reuse them for validation,
   testing and current inputs.

7. **Fit one shared logistic regression.** Use the class
   `sm.Logit(y, X).fit()` method with an intercept. One common
   coefficient vector is estimated across companies, assuming
   common predictor relationships.

8. **Assess uncertainty and evaluation.** Compare predictions with
   a training-majority baseline in Colab. Stock/date clustered
   standard errors allow within-stock and same-date dependence,
   although they do not capture every market relationship.
   Statistical significance and predictive accuracy are
   different checks.

9. **Export and deploy.** Save coefficients and scaling settings
   to `model_bundle.json`. Streamlit calculates matching inputs
   from yfinance and applies the saved formula; it does not
   retrain the model.
""")

    st.subheader("Daily return — class finance concept")

    st.latex(
        r"r_t = \frac{P_t-P_{t-1}}{P_{t-1}}"
    )

    st.write(
        "Pₜ is the split-adjusted closing price at time t. "
        "This measures the percentage price change from the "
        "previous trading day. A move from $100 to $102 is a "
        "2% price return; dividend income is separate."
    )

    st.subheader("Three-day return — project application")

    st.latex(
        r"R_{3,t} = \prod_{j=0}^{2}(1+r_{t-j})-1"
    )

    st.write(
        "Multiply the last three daily growth factors to capture "
        "compounding. This trailing return is a predictor. The "
        "outcome uses the following three returns instead; those "
        "future values are never model inputs."
    )

    st.latex(
        r"Y_t = \mathbf{1}\!\left["
        r"\prod_{j=1}^{3}(1+r_{t+j})-1 > 0"
        r"\right]"
    )

    st.write(
        "The indicator equals 1 when the future three-day price "
        "return is positive, and 0 otherwise. A missing future "
        "outcome remains missing, not zero."
    )

    st.subheader("Moving average — project extension")

    st.latex(
        r"MA_{20,t}=\frac{1}{20}\sum_{j=0}^{19}P_{t-j}"
    )

    st.latex(
        r"X_{\mathrm{trend},t}=\frac{P_t}{MA_{20,t}}-1"
    )

    st.write(
        "The moving average smooths 20 trading-day prices. "
        "The ratio compares today with that recent average: "
        "$105 versus a $100 average gives +5%. The price chart "
        "shows both series; their relationship does not "
        "guarantee a future increase."
    )

    st.subheader(
        "Volatility — class concept, rolling application"
    )

    st.latex(
        r"\bar r_{20,t}="
        r"\frac{1}{20}\sum_{j=0}^{19}r_{t-j}"
    )

    st.latex(
        r"\sigma_{20,t}=\sqrt{252}"
        r"\sqrt{\frac{1}{19}\sum_{j=0}^{19}"
        r"(r_{t-j}-\bar r_{20,t})^2}"
    )

    st.write(
        "First measure how far the latest 20 daily returns "
        "vary around their mean. Then multiply the daily "
        "standard deviation by √252 to annualize using "
        "approximately 252 trading days per year. Higher "
        "volatility means larger fluctuations, not a predicted "
        "loss. Annualization is a convention, not a "
        "maximum-loss bound."
    )

    st.subheader("Standardization — project extension")

    st.latex(
        r"Z_i=\frac{X_i-\mu_{i,\mathrm{train}}}"
        r"{s_{i,\mathrm{train}}}"
    )

    st.write(
        "Xᵢ is an input, μ is its training mean and s is its "
        "training standard deviation. A standardized value of "
        "1 is one training standard deviation above average. "
        "The code uses population standard deviation "
        "(ddof=0) for scaling and never recalculates these "
        "settings using test or current data."
    )

    st.subheader("Logistic regression — Lecture 10 method")

    st.latex(
        r"z=\beta_0+\beta_1Z_1+\beta_2Z_2+\beta_3Z_3"
    )

    st.latex(
        r"p=\frac{1}{1+e^{-z}}"
    )

    st.write(
        "β₀ is the intercept. β₁, β₂ and β₃ are fitted weights "
        "for standardized three-day return, volatility and "
        "relative price. The logistic function turns their "
        "weighted sum into an increase probability between "
        "0 and 1. A positive coefficient raises the fitted "
        "probability while other inputs are held fixed; "
        "this is an association, not a causal effect."
    )

    st.write(
        "The no-increase probability is 1−p and includes "
        "unchanged prices. Positive outlook means p≥55%; "
        "cautious means p≤45%; otherwise neutral. These are "
        "descriptive rules, separate from the 50% cutoff used "
        "for historical classification. Neither a label nor "
        "a probability guarantees a profitable trade."
    )

    st.subheader("My Holdings — financial calculations")

    st.latex(
        r"\mathrm{Purchase\ cost}=Q\times P_{\mathrm{buy}}"
    )

    st.latex(
        r"\mathrm{Current\ value}=Q\times P_{\mathrm{observed}}"
    )

    st.latex(
        r"\mathrm{Unrealized\ gain/loss}="
        r"Q(P_{\mathrm{observed}}-P_{\mathrm{buy}})"
    )

    st.latex(
        r"\mathrm{Unrealized\ return}="
        r"\frac{\mathrm{Current\ value}-\mathrm{Purchase\ cost}}"
        r"{\mathrm{Purchase\ cost}}\times100\%"
    )

    st.write(
        "Q is shares owned; Pbuy is your average purchase "
        "price; Pobserved is the dated closing price shown "
        "in the app. For 10 shares bought at $100 and now "
        "valued at $110, cost is $1,000, value is $1,100 "
        "and unrealized gain is $100 or 10%. Percentage "
        "return requires positive purchase cost. Dividends, "
        "fees and taxes are excluded; inputs should account "
        "for stock splits."
    )

    st.subheader(
        "Holdings outlook and what-if analysis — project application"
    )

    st.latex(
        r"\mathrm{Move\ to\ break\ even}="
        r"\frac{P_{\mathrm{buy}}}{P_{\mathrm{observed}}}-1"
    )

    st.latex(
        r"P_{\mathrm{scenario}}=P_{\mathrm{observed}}(1+g)"
    )

    st.latex(
        r"\mathrm{Scenario\ total\ gain/loss}="
        r"Q[P_{\mathrm{observed}}(1+g)-P_{\mathrm{buy}}]"
    )

    st.latex(
        r"\mathrm{Additional\ gain/loss}="
        r"QP_{\mathrm{observed}}g"
    )

    st.write(
        "g is the hypothetical three-day percentage change "
        "expressed as a decimal. If 10 shares were bought "
        "at $100 and the observed price is $90, recovering "
        "cost requires 100/90−1 = 11.11%, not 10%. A "
        "hypothetical 5% gain takes the price to $94.50, "
        "leaving a total unrealized loss of $55 while "
        "adding $45 from the observed value."
    )

    st.write(
        "The stock model estimates price direction only. "
        "It does not estimate return magnitude or the "
        "probability that the future price exceeds your "
        "own purchase price. The holdings explanation "
        "connects that outlook with your current gain/loss "
        "and break-even requirement. Scenario values are "
        "hypothetical rather than model forecasts. Share "
        "quantity scales dollar gains/losses, and buying "
        "price sets the cost basis."
    )

    st.subheader("How to read the charts")

    st.markdown("""
- **Price trend:** Compare the stock price with its 20-day
  moving average to understand recent direction.

- **Volatility:** Higher values indicate greater recent
  price fluctuations.

- **Probability donut:** The teal portion is the estimated
  probability of an increase over the next three trading days.
  The gray portion represents no increase.

- **Holdings comparison:** The connected dots compare purchase
  cost with current investment value on the same dollar scale.

- **What-if line:** Each point shows total gain/loss at a
  hypothetical stock-price change. Teal points indicate gains;
  pink points indicate losses. The dashed zero line marks
  break-even.
""")

    st.subheader("Limitations and troubleshooting")

    st.write(
        "This is a fixed selected stock sample, not "
        "reconstructed historical S&P 500 membership. Nearby "
        "three-day outcomes overlap and stocks share shocks. "
        "Previously inspected test dates provide exploratory "
        "evidence; new future data is needed for confirmation. "
        "P-values do not measure the chance that a forecast "
        "is correct, and no accuracy target or profitable "
        "trading edge is guaranteed."
    )

    st.write(
        "Historical CRSP and current Yahoo inputs must use "
        "compatible definitions; symbol changes or corporate "
        "actions can cause differences. Data are daily "
        "observations, not executable quotes. The holdings "
        "calculator values your position and does not "
        "optimize share quantities."
    )

    st.write(
        "If a model-file error appears, upload the current "
        "three-day stock_model_v1 export beside this app. "
        "If prices fail, refresh later or try another supported "
        "ticker. Commit your .ipynb notebook to the deployed "
        "GitHub branch; empty code cells are skipped "
        "automatically."
    )
