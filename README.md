# Can machine learning time a European real-estate allocation better than buy-and-hold?

**AI for Finance — Final Capstone Project (Type A: Free Application)**
Author: Anne-Sophie · MIF 2026, IE Business School · Prof. Josep Gisbert

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/annesonaz-creator/re-timing-ml-capstone/blob/main/RE_timing_capstone_v4.ipynb)

## Question

At each month-end, an investor holds either a European listed real-estate ETF (iShares European Property Yield UCITS ETF, `IPRP.AS`) or cash (3-month Euribor). Can a machine-learning model that forecasts next-month excess returns from price and macro signals beat (i) buy-and-hold and (ii) a 10-month moving-average rule, **after transaction costs**?

## Main result (out-of-sample, Jan 2012 – Oct 2026, 10 bps per switch)

| Strategy | Ann. return | Sharpe | Max drawdown |
|---|---|---|---|
| Buy & Hold | 4.1% | 0.28 | −47% |
| MA(10) trend rule | 0.4% | 0.05 | −34% |
| **OLS (linear model)** | **5.3%** | **0.39** | **−22%** |
| Random Forest | −1.8% | −0.07 | −54% |
| XGBoost | −2.2% | −0.13 | −66% |

The simple linear model improves risk-adjusted returns and halves the maximum drawdown, mainly by moving to cash during the 2022 rate-hike sell-off. The tree-based models underperform, which is consistent with a short training sample and their inability to extrapolate to the 2022 inflation regime.

## Repository contents

| File | Description |
|---|---|
| `RE_timing_capstone_v4.ipynb` | Full pipeline: data, features, models, backtest, robustness, figures |
| `data_snapshot.csv` | Frozen monthly dataset (Jan 2008 – Nov 2026) used for all reported results |

## How to reproduce

1. Click **Open in Colab** above (or upload the notebook to Google Colab).
2. Run `Runtime → Run all` (about 3–5 minutes).

The notebook reads the frozen `data_snapshot.csv` through `SNAPSHOT_URL`, so it reproduces every table and figure in the manuscript exactly. To rebuild the dataset from live sources instead, set `SNAPSHOT_URL = ""` and delete any local `data_snapshot.csv`; note that live data may differ because of revisions and new observations.

**Dependencies:** Python 3, pandas, numpy, scikit-learn, xgboost, matplotlib, yfinance (installed by the first cell in Colab). Random seed fixed at 42.

## Data sources

| Variable | Source | Series |
|---|---|---|
| ETF total-return price | Yahoo Finance | `IPRP.AS` (adjusted close) |
| 3-month Euribor (cash rate) | ECB Data Portal | `FM.M.U2.EUR.RT.MM.EURIBOR3MD_.HSTA` |
| Euro-area 10-year government yield | ECB Data Portal | `IRS.M.U2.L.L40.CI.0000.EUR.N.Z` |
| Euro-area HICP inflation (y/y) | ECB Data Portal | `HICP.M.U2.N.000000.4D0.ANR` |
| Credit spread (Baa − 10y Treasury, proxy) | FRED | `BAA10Y` |
| VIX | FRED | `VIXCLS` |

Macro series are lagged by their publication delay to avoid look-ahead bias.

## Method in brief

- **Features (13):** 1/3/6/12-month momentum, 6-month volatility, distance to 10-month moving average, 10-year yield and its 3-month change, term spread, inflation, credit spread and its 3-month change, VIX.
- **Target:** next-month ETF return minus the cash rate.
- **Models:** OLS (simple benchmark), Random Forest, XGBoost.
- **Validation:** expanding-window walk-forward. Each month the model is refit only on data available at that date; hyper-parameters are re-tuned every 12 months with time-series cross-validation inside the training window.
- **Strategy:** invest when the forecast is positive, otherwise hold cash; 10 bps cost per switch.
- **Evaluation:** annualised return, volatility, Sharpe ratio, maximum drawdown, turnover, sub-periods (pre-COVID, COVID, 2022 onward) and transaction-cost sensitivity (0–50 bps).

## Use of generative AI

Claude (Anthropic) was used to help structure the code pipeline and debug data sources. All modelling choices, results and interpretation were reviewed and are the author's responsibility.
