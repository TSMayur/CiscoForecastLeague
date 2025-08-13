import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from pmdarima.arima import auto_arima
from statsmodels.tsa.stattools import adfuller
import matplotlib.pyplot as plt

# Step 1: Load the Excel file
file_path = "Cisco Forecast League Data Pack 3.xlsx"
data = pd.read_excel(file_path, sheet_name="Data Pack")

# Step 2: Clean Column Names
data.columns = data.columns.str.strip()  # Remove leading/trailing spaces

# Print column names to verify
print("Cleaned Column Names:")
print(data.columns)

# Step 3: Dynamically Identify Fiscal Quarter Columns
fiscal_quarters = [col for col in data.columns if col.startswith("FY") and "Q" in col]

# Print fiscal quarters to verify
print("\nFiscal Quarters Identified:")
print(fiscal_quarters)

# Step 4: Reshape the Data into Long Format
long_data = pd.melt(
    data,
    id_vars=["Cost Rank", "Product Name", "Product Life Cycle"],
    value_vars=fiscal_quarters,
    var_name="Quarter",
    value_name="Sales"
)

# Convert Quarter to Numerical Time Index
long_data["Time"] = long_data["Quarter"].apply(lambda x: int(x[-1]) + (int(x[2:4]) - 22) * 4)

# Drop Rows with Missing Sales Values
long_data = long_data.dropna(subset=["Sales"])

# Fill missing quarters with zeros
long_data = long_data.set_index(["Cost Rank", "Product Name", "Quarter"]).unstack(fill_value=0).stack().reset_index()

# Display the Reshaped Data
print("\nReshaped Data:")
print(long_data.head())

# Step 5: Feature Engineering
def create_features(group):
    group = group.sort_values("Time")  # Ensure chronological order

    # Detect and handle outliers using IQR
    Q1 = group["Sales"].quantile(0.25)
    Q3 = group["Sales"].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    group["Sales"] = group["Sales"].clip(lower=lower_bound, upper=upper_bound)

    # Interpolate Missing Values
    group["Sales"] = group["Sales"].replace(0, np.nan).interpolate(method="linear", limit_direction="both").fillna(0)

    # Lag Features
    group["Lag1"] = group["Sales"].shift(1)
    group["Lag2"] = group["Sales"].shift(2)

    # Rolling Mean, Exponential Moving Average, and Rolling Variance
    group["MA"] = group["Sales"].rolling(window=3).mean()
    group["EMA"] = group["Sales"].ewm(span=3, adjust=False).mean()
    group["RollingVar"] = group["Sales"].rolling(window=3).var().fillna(0)

    # Growth Rate and Second-Order Differences
    group["Growth"] = group["Sales"].pct_change()
    group["Growth"] = group["Growth"].fillna(0)
    group["GrowthRateOfGrowth"] = group["Growth"].pct_change().fillna(0)

    # Trend Feature
    group["Trend"] = range(len(group))

    # Seasonal Features
    group["SinQuarter"] = np.sin(2 * np.pi * group["Time"] / 4)
    group["CosQuarter"] = np.cos(2 * np.pi * group["Time"] / 4)

    # Encode Product Life Cycle as Numerical Values
    plc_mapping = {"Sustaining": 1, "NPI": 2, "Decline": -1}  # Assign numerical values
    group["PLC_Encoded"] = group["Product Life Cycle"].map(plc_mapping)

    return group

# Reset index to avoid ambiguity
long_data = long_data.reset_index(drop=True)

# Apply Feature Engineering to Each Product
long_data = long_data.groupby(["Cost Rank", "Product Name"], group_keys=False).apply(create_features)

# Replace infinite values with NaN
long_data.replace([np.inf, -np.inf], np.nan, inplace=True)

# Drop Rows with NaN Values Caused by Lagging/Rolling
long_data = long_data.dropna()

# Display the Updated Dataset with Features
print("\nData After Feature Engineering:")
print(long_data.head())

# Step 6: Train Model and Forecast
predictions = []

for (cost_rank, product), group in long_data.groupby(["Cost Rank", "Product Name"]):
    # Ensure at least 4 quarters of data for training (allowing for limited data)
    if len(group) < 4:
        print(f"Skipping product {product} due to insufficient data ({len(group)} quarters available)")
        continue

    # Split into Training (Quarters 1-8) and Testing (Quarter 9)
    train = group[group["Time"] < 9]
    test = group[group["Time"] == 9]

    # Baseline Forecast with ARIMA
    try:
        # Ensure numeric index for ARIMA
        train_numeric = train.set_index("Time")["Sales"]

        # Check for stationarity using Augmented Dickey-Fuller Test
        adf_result = adfuller(train_numeric)
        if adf_result[1] > 0.05:  # p-value > 0.05 indicates non-stationarity
            train_numeric = train_numeric.diff().dropna()  # Apply first-order differencing

        # Use auto_arima to find optimal parameters
        arima_model = auto_arima(train_numeric, seasonal=False, suppress_warnings=True)
        arima_forecast = arima_model.predict(n_periods=1)[0]  # Predict next quarter
    except Exception as e:
        print(f"ARIMA failed for {product}: {e}")
        arima_forecast = train["Sales"].iloc[-1]  # Fallback to last observed value

    # Refine Forecast with Gradient Boosting
    X_train = train[[
        "Lag1", "Lag2", "MA", "EMA", "RollingVar", "Growth", "GrowthRateOfGrowth",
        "Trend", "SinQuarter", "CosQuarter", "PLC_Encoded"
    ]]
    y_train = train["Sales"]
    X_test = test[[
        "Lag1", "Lag2", "MA", "EMA", "RollingVar", "Growth", "GrowthRateOfGrowth",
        "Trend", "SinQuarter", "CosQuarter", "PLC_Encoded"
    ]]

    try:
        gb_model = GradientBoostingRegressor(n_estimators=100, random_state=42)
        gb_model.fit(X_train, y_train)
        gb_forecast = gb_model.predict(X_test)[0]
    except Exception as e:
        print(f"Gradient Boosting failed for {product}: {e}")
        gb_forecast = arima_forecast  # Fallback to ARIMA forecast

    # Combine ARIMA and Gradient Boosting Forecasts
    y_pred = (arima_forecast + gb_forecast) / 2  # Simple average of both models

    # Apply Decline Adjustment Factor for Declining Products
    if group["Product Life Cycle"].iloc[0] == "Decline":
        y_pred = y_pred * 0.7  # Reduce predicted sales by 30% for declining products

    # Cap Predictions to Historical Range
    historical_max = train["Sales"].max()
    historical_min = train["Sales"].min()
    y_pred = np.clip(y_pred, historical_min * 0.5, historical_max * 1.5)  # Limit to ±50% of historical range

    predictions.append({"Cost Rank": cost_rank, "Product Name": product, "Predicted Sales": y_pred})

# Convert Predictions to DataFrame
predictions_df = pd.DataFrame(predictions)

# Display Predictions
print("\nPredicted Sales for FY25 Q2:")
print(predictions_df)

# Step 7: Add Predicted Values to Original Data
# Merge predictions back into the original dataset
long_data_with_predictions = long_data.merge(predictions_df, on=["Cost Rank", "Product Name"], how="left")

# Step 8: Plot Historical Sales and Predicted Value
for (cost_rank, product), group in long_data_with_predictions.groupby(["Cost Rank", "Product Name"]):
    # Extract historical sales and predicted value
    historical_sales = group.set_index("Quarter")["Sales"]
    predicted_sales = group["Predicted Sales"].iloc[0]  # Get the single predicted value

    # Ensure Quarter is a string and Sales is numeric
    group["Quarter"] = group["Quarter"].astype(str)
    group["Sales"] = pd.to_numeric(group["Sales"], errors="coerce")  # Convert invalid values to NaN
    group = group.dropna(subset=["Sales"])  # Drop rows with missing Sales

    # Skip plotting if predicted sales is invalid
    if not np.isfinite(predicted_sales):
        print(f"Skipping plot for {product} due to invalid predicted sales value: {predicted_sales}")
        continue

    # Plot historical sales and predicted value
    plt.figure(figsize=(10, 6))
    plt.plot(historical_sales.index, historical_sales.values, label="Historical Sales", marker="o")
    plt.axvline(x="FY25 Q2", color="red", linestyle="--", label="FY25 Q2 Prediction")
    plt.scatter(["FY25 Q2"], [predicted_sales], color="red", label=f"Predicted Sales: {predicted_sales:.2f}", zorder=5)
    plt.title(f"Historical Sales and Prediction for {product}")
    plt.xlabel("Quarter")
    plt.ylabel("Sales")
    plt.legend()
    plt.grid(axis="y")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()