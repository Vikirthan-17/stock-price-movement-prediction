# Stock Price Movement Prediction and Backtesting Using Machine Learning

## Project Overview

This project develops an end-to-end machine learning pipeline to predict the next-day price movement of Apple Inc. (AAPL) stock using historical market data and technical indicators.

The project covers the complete data science workflow, including:

- Historical stock data collection
- Exploratory data analysis (EDA)
- Feature engineering
- Machine learning model training
- Model evaluation and comparison
- Trading signal generation
- Historical strategy backtesting
- Risk and return analysis

Three machine learning classification models are evaluated:

- Logistic Regression
- Random Forest
- Gradient Boosting

The best-performing model is then used to generate trading signals, which are evaluated against a Buy-and-Hold benchmark through historical backtesting.

> **Note:** This project is developed for educational and research purposes only and does not constitute financial advice.

## Objective

The main objective of this project is to investigate whether machine learning models can predict the next-day direction of AAPL stock and whether those predictions can be converted into a practical trading strategy.

The project also compares the machine learning strategy with a traditional Buy-and-Hold approach to evaluate both return and risk.

## Dataset

Historical daily stock market data for Apple Inc. (AAPL) was collected using the `yfinance` Python library.

- **Ticker:** AAPL
- **Period:** January 2015 – December 2025
- **Initial observations:** 2,766 trading days
- **Raw features:** Open, High, Low, Close, Volume
- **Data frequency:** Daily

The collected dataset is stored in:

`data/aapl_stock_data.csv`

After feature engineering, the processed dataset is stored in:

`data/aapl_features.csv`

## Project Workflow

The project is organized into seven Jupyter notebooks representing the complete machine learning and trading analysis pipeline:

1. `01_data_collection.ipynb` – Download and inspect historical AAPL stock data.
2. `02_exploratory_data_analysis.ipynb` – Analyze price trends, returns, trading volume, volatility, and correlations.
3. `03_feature_engineering.ipynb` – Create predictive features and the next-day movement target.
4. `04_model_training.ipynb` – Train Logistic Regression, Random Forest, and Gradient Boosting models.
5. `05_model_evaluation.ipynb` – Evaluate and compare model performance.
6. `06_trading_signals.ipynb` – Generate trading signals using the selected Gradient Boosting model.
7. `07_backtesting.ipynb` – Backtest the ML strategy and compare it with Buy-and-Hold.

## Feature Engineering

Several technical and historical features were generated from the original stock market data to capture price momentum, trend, volatility, and volume behavior.

Key engineered features include:

- Daily Return
- 5-Day Return
- 10-Day Return
- Lagged prices (`Lag_1`, `Lag_2`, `Lag_3`)
- 20-Day Moving Average (`MA_20`)
- 50-Day Moving Average (`MA_50`)
- 12-Day Exponential Moving Average (`EMA_12`)
- 26-Day Exponential Moving Average (`EMA_26`)
- MACD
- 14-Day Relative Strength Index (`RSI_14`)
- 20-Day Rolling Volatility (`Volatility_20`)
- 20-Day Volume Moving Average (`Volume_MA_20`)
- Volume Change

The target variable represents the next trading day's price direction:

- **1** – Next-day closing price increases
- **0** – Next-day closing price does not increase

A chronological train-test split was used instead of a random split to preserve the temporal structure of the stock market data and reduce the risk of data leakage.

## Machine Learning Models

Three supervised machine learning classification algorithms were trained to predict the next-day direction of AAPL stock:

### 1. Logistic Regression
Used as a baseline classification model to determine whether a linear relationship between the engineered features and stock direction could provide useful predictive performance.

### 2. Random Forest
An ensemble tree-based model capable of capturing nonlinear relationships and interactions between technical indicators.

### 3. Gradient Boosting
A sequential ensemble model that combines multiple weak decision trees to improve predictive performance.

The models were trained using a chronological training set and evaluated on unseen future observations.

## Model Evaluation

Model performance was evaluated using multiple classification metrics, including:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- ROC Curve
- ROC-AUC

Rather than relying only on accuracy, multiple evaluation metrics were considered when comparing the models.

Gradient Boosting was selected as the final model for trading signal generation and historical backtesting.

## Feature Importance

Feature importance analysis was performed using the selected Gradient Boosting model.

The most influential feature was **Daily Return**, followed by short-term momentum and market activity indicators such as:

- Return_5D
- Return_10D
- Volume_MA_20
- Volume_Change
- Volatility_20
- MACD
- RSI_14
- EMA_26
- Volume

This analysis provides insight into which engineered variables contributed most strongly to the model's predictions.

![Model Performance Comparison](outputs/figures/model_performance_comparison.png)

![ROC Curve Comparison](outputs/figures/roc_curve_comparison.png)

![Gradient Boosting Feature Importance](outputs/figures/gradient_boosting_feature_importance.png)


## Trading Signal Generation

The selected Gradient Boosting model was used to generate trading signals for the unseen test period.

The signals were interpreted as:

- **1 – Invest / Hold:** The model predicts that the next trading day's closing price will increase.
- **0 – Stay Out:** The model predicts that the next trading day's closing price will not increase.

These predictions were converted into a simple long-only trading strategy and evaluated using historical backtesting.

## Backtesting Strategy

The backtesting period covered approximately October 2023 to December 2025.

For each trading day:

1. The Gradient Boosting model generates a prediction.
2. If the signal is `1`, the strategy is exposed to the next-day market return.
3. If the signal is `0`, the strategy remains in cash and receives a return of zero.
4. Daily strategy returns are compounded to calculate cumulative performance.

The machine learning strategy was compared against a Buy-and-Hold benchmark.

## Backtesting Results

| Metric | Buy-and-Hold | Gradient Boosting Strategy |
|---|---:|---:|
| Total Return | 62.09% | 36.96% |
| Annualized Return | 25.13% | 15.72% |
| Annualized Volatility | 27.23% | 17.68% |
| Sharpe Ratio | 0.958 | 0.915 |
| Maximum Drawdown | -33.36% | -24.09% |

## Results Interpretation

The Buy-and-Hold strategy generated a substantially higher total and annualized return during the backtesting period.

However, the machine learning strategy experienced lower annualized volatility and a smaller maximum drawdown.

This demonstrates an important result: the machine learning strategy did **not** outperform Buy-and-Hold in terms of absolute return, but it reduced exposure to market risk and limited downside losses.

The Sharpe ratios were relatively close, with Buy-and-Hold achieving 0.958 compared with 0.915 for the Gradient Boosting strategy. Therefore, the reduced risk of the ML strategy was accompanied by lower returns rather than a clear improvement in overall risk-adjusted performance.

![Cumulative Returns](outputs/figures/cumulative_returns.png)

![Drawdown Comparison](outputs/figures/drawdown_comparison.png)


## Project Structure

```text
stock-price-movement-prediction/
│
├── data/
│   ├── aapl_stock_data.csv
│   └── aapl_features.csv
│
├── models/
│   ├── logistic_regression.pkl
│   ├── random_forest.pkl
│   ├── gradient_boosting.pkl
│   └── scaler.pkl
│
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_exploratory_data_analysis.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_model_training.ipynb
│   ├── 05_model_evaluation.ipynb
│   ├── 06_trading_signals.ipynb
│   └── 07_backtesting.ipynb
│
├── outputs/
│   ├── figures/
│   └── results/
│
├── src/
├── .gitignore
├── README.md
└── requirements.txt
```

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- yfinance
- Joblib
- Jupyter Notebook

## Installation

Clone the repository:

```bash
git clone <repository-url>
cd stock-price-movement-prediction
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the virtual environment.

### macOS / Linux

```bash
source .venv/bin/activate
```

### Windows

```bash
.venv\Scripts\activate
```

Install the required Python packages:

```bash
pip install -r requirements.txt
```

## How to Run the Project

Run the notebooks sequentially:

```text
01_data_collection.ipynb
        ↓
02_exploratory_data_analysis.ipynb
        ↓
03_feature_engineering.ipynb
        ↓
04_model_training.ipynb
        ↓
05_model_evaluation.ipynb
        ↓
06_trading_signals.ipynb
        ↓
07_backtesting.ipynb
```

Running the notebooks in this order ensures that the required datasets, engineered features, trained models, trading signals, and backtesting results are generated correctly.


## Limitations

Although the project provides an end-to-end machine learning and backtesting pipeline, several limitations should be considered:

- Stock prices are highly noisy and difficult to predict using historical market data alone.
- The models rely primarily on price, volume, and technical indicators.
- Macroeconomic variables, company fundamentals, financial news, and market sentiment were not included.
- The backtesting strategy does not account for transaction costs, slippage, taxes, or other trading expenses.
- Only Apple Inc. (AAPL) was analyzed.
- The current strategy uses binary trading signals rather than probability-based position sizing.
- Historical performance does not guarantee future trading performance.

## Future Improvements

The project could be extended through:

- Hyperparameter optimization for machine learning models
- Walk-forward validation for more realistic time-series evaluation
- Probability-based trading thresholds
- Transaction costs and slippage modeling
- Additional technical indicators
- Market index and macroeconomic features
- News and sentiment analysis
- Testing the strategy across multiple stocks
- Comparison with additional models such as XGBoost or LightGBM
- More advanced portfolio and risk-management techniques

## Conclusion

This project developed an end-to-end machine learning pipeline for predicting next-day AAPL stock price movement and evaluating the predictions through historical backtesting.

Among the evaluated machine learning models, Gradient Boosting provided the strongest overall predictive performance and was selected for trading signal generation.

During the backtesting period, the Gradient Boosting strategy generated a positive return but did not outperform the Buy-and-Hold benchmark in absolute or risk-adjusted return. However, the machine learning strategy produced lower volatility and a smaller maximum drawdown.

The results demonstrate that machine learning predictions do not automatically translate into superior trading performance. Evaluating both predictive accuracy and realistic trading outcomes is therefore essential when developing data-driven financial strategies.

## Disclaimer

This project is intended for educational and research purposes only. It does not constitute financial or investment advice.