# 📉 Time-Series ML: Demand Forecasting Without Deep Learning

This repository focuses on a practical and efficient approach to **Time-Series Forecasting** using classic Machine Learning algorithms. While Deep Learning is popular, this project demonstrates that traditional ML models like **XGBoost, LightGBM, and Random Forest** can often achieve superior results with less computational overhead and better interpretability.

## 🎯 Project Objective
The goal is to predict future product demand (sales) across multiple stores using historical data. This is a classic supply chain optimization problem where accurate forecasting helps in inventory management and reducing operational costs.

### Key Highlights:
* **Focus:** Classic ML vs. Deep Learning for Time-Series.
* **Task:** Multi-store, multi-item demand forecasting.
* **Techniques:** Advanced Feature Engineering (Lags, Rolling Windows, Date Features).
* **Efficiency:** High-performance modeling without the need for expensive GPU resources.

---

## 📁 Repository Structure

| File Name | Description |
| :--- | :--- |
| `time-series-ml-without-deep-learning.ipynb` | Main notebook featuring data engineering and the ML pipeline. |
| `train.csv` | Historical sales data used for model training. |
| `test.csv` | Dataset for generating future demand forecasts. |
| `sample_submission.csv` | Standard format for final prediction output. |
| `image_5beafb.jpg` | Visual representation of sales trends or model forecasts. |

---

## 🛠️ Technical Workflow

### 1. Advanced Feature Engineering
Since classic ML models don't "remember" time naturally like LSTMs, we transform the time-series into a supervised learning problem via:
* **Lag Features:** Using sales from previous days (t-1, t-7, t-30) to capture immediate trends.
* **Rolling Window Statistics:** Calculating moving averages and standard deviations to capture local volatility.
* **Date Embeddings:** Extracting Year, Month, Day of week, and Is_Weekend to capture seasonality.

### 2. Model Selection
We implement top-tier Gradient Boosting frameworks known for their speed and accuracy:
* **XGBoost / LightGBM:** Optimized for tabular data and handling large-scale time-series datasets.
* **Random Forest:** For capturing non-linear relationships without overfitting.

### 3. Evaluation
The models are evaluated using **SMAPE (Symmetric Mean Absolute Percentage Error)** or **RMSE**, ensuring the predictions stay within a commercially viable accuracy range.

---

## 🚀 How to Use

### Prerequisites
Install the required stack:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost lightgbm
