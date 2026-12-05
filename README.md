# Three-Day Stock Trend and Risk Monitor

**AC420 Final Project — Zihan Zhan**

## Project Overview

This interactive Streamlit app helps users explore stock price trends, recent volatility, and estimate the probability of price increase for the next three trading days. Users can also enter their shares owned and average purchase price to review their investment’s current value, unrealized gain,  loss, and break-even price.

## Data Sources

- **Historical training data:** Daily stock data downloaded from WRDS CRSP for a selected sample of U.S. stocks (S&P 500).
- **Live market data:** Daily prices obtained from Yahoo Finance through the `yfinance` library.

## Model and Training

The model uses **logistic regression**, building on the `statsmodels.Logit` method covered in class.

Its three predictors are:

1. **Trailing three-day return:** Recent stock price performance.
2. **Rolling 20-day annualized volatility:** The magnitude of recent price fluctuations.
3. **Price relative to the 20-day moving average:** The stock’s position compared with its recent average price.

## App Features

### Stock Dashboard

- Select or search a stock (S&P 500, available options is under) and chart period.
- View closing price, recent return, and annualized volatility.
- Compare the stock price with its 20-day moving average.
- Explore changes in rolling volatility.
- View the three-day probabilities in the donut chart.
- Review a Positive, Neutral, or Cautious outlook of outcome of your selection.

### My Holdings

Enter shares owned and average purchase price to calculate:

- Original purchase cost.
- Current investment value.
- Unrealized dollar and percentage of gain/loss.
- Break-even share price and the price change needed to reach it.
- Dollar impact of a 1% stock-price move.

A connected-dot chart compares purchase cost with current value. A what-if calculator also shows how a manually selected price change would affect the position.

## Disclaimer
This app is intended to use for AC420 project, not for any forms of advices or implications on investment. 
