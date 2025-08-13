# Cisco Sales-Forecasting

This repository contains a collection of Python scripts that use various machine learning and statistical techniques to forecast sales for Cisco products. The primary goal is to predict future sales based on historical data.

-----

## 📝 Description

The scripts in this project analyze historical sales data from the "Cisco Forecast League Data Pack 3.xlsx" file. They employ different forecasting models to predict future sales. Each script represents a unique approach to the forecasting problem, allowing for a comparison of different techniques.

-----

## 🚀 Getting Started

### Prerequisites

Before you begin, ensure you have the following libraries installed:

  * pandas
  * numpy
  * scikit-learn
  * matplotlib
  * pmdarima
  * statsmodels

You can install these dependencies using pip:

```bash
pip install pandas numpy scikit-learn matplotlib pmdarima statsmodels
```

### Installation

1.  Clone the repository:
    ```bash
    git clone https://github.com/TSMayur/CiscoForecastLeague.git
    ```
2.  Navigate to the project directory:
    ```bash
    cd Cisco_Forecast_Analysis
    ```
3.  Place the "Cisco Forecast League Data Pack 3.xlsx" file in the same directory.

-----

## 💻 Usage

Each Python script can be run independently to see the results of the corresponding forecasting model.

### `forecast_analysis.py`

This script uses **Bayesian Ridge Regression** to forecast sales. It includes steps for data cleaning, feature engineering (lags, moving averages, growth rate, and seasonal features), and model training. The final output includes predicted sales for the next fiscal quarter and plots showing historical vs. predicted sales for each product.

### `new.py`

This script implements a **Random Forest Regressor** model. It shares a similar data preprocessing and feature engineering pipeline with `forecast_analysis.py` but uses a different ensemble learning method for prediction.

### `new1.py`

This script employs a **Gradient Boosting Regressor**. It introduces more advanced feature engineering, including outlier handling (using IQR), interpolation of missing values, and encoding of the product life cycle. It also includes logic to handle products with limited historical data and allows for the incorporation of expert forecasts.

### `new2.py`

This script combines **ARIMA (AutoRegressive Integrated Moving Average)** and **Gradient Boosting** for a hybrid forecasting approach. It first uses `auto_arima` to find the optimal parameters and generate a baseline forecast, which is then refined using a Gradient Boosting model. This script also includes adjustments for declining products and caps predictions to a historical range.

-----

## 🤝 Contributing

If you would like to contribute to the project, please follow these steps:

1.  Fork the Project
2.  Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3.  Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4.  Push to the Branch (`git push origin feature/AmazingFeature`)
5.  Open a Pull Request
